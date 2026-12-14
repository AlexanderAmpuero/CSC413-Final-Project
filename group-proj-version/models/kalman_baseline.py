"""
# Kalman Filter Implementation

Kalman filter baseline (based on proposal Section 4.1.2).

## What it does
    Predicts the positions of joints 1-4, 100 ms ahead, while sensor readings are missing.
    No neural network: a classical filter that the learned models must beat.

## How it works (Sinopoli et al., 2004, Kalman filtering with intermittent observations)
    Each frame of the 2-second input window:
        reading arrived -> PREDICT, then UPDATE (blend the reading with the prediction)
        reading lost -> PREDICT only (uncertainty grows)
    After the last frame, PREDICT 6 more frames to reach the target time.

## Motion model, per joint
    State x = [q, v]: position and change in position per frame.
        v[k+1] = phi * v[k] + kappa * (c[k - d] - offset - q[k])
        q[k+1] = q[k] + v[k+1]
    c: command, d: command delay in frames, phi: momentum, kappa: how strongly the joint follows the command,
    offset: command minus position at the last reading (e.g. sag under gravity).

## Fitted on training data only
    d, phi, kappa, and the noise covariances Q and R.
"""
from dataclasses import dataclass

import numpy as np

from data.dataset import HISTORY, HORIZON
from data.recordings import Recording
from models.base import Model
from models.baselines import MAX_LAG

MIN_VARIANCE = 1e-8
EM_ITERATIONS = 5


@dataclass(frozen=True)
class JointParameters:
    """Fitted parameters for one joint, in radians and per-frame units."""

    delay: int
    phi: float
    kappa: float
    offset: float
    process_covariance: np.ndarray
    observation_variance: float
    initial_state_covariance: np.ndarray


class KalmanBaseline(Model):
    def __init__(self, params: list[JointParameters] | None = None) -> None:
        super().__init__()
        self.params = params

    def fit(self, train: list[Recording]) -> None:
        """Fit each joint's motion and noise parameters using training recordings only."""
        from pykalman import KalmanFilter

        if not train:
            raise ValueError("Cannot fit Kalman parameters: training recordings are empty")
        for rec in train:
            if (
                rec.pos.ndim != 2
                or rec.pos.shape[1] != 4
                or rec.cmd.ndim != 2
                or rec.cmd.shape[1] < 4
                or len(rec.pos) != len(rec.cmd)
            ):
                raise ValueError(f"Recording {rec.task!r} must have aligned four-joint positions and commands")

        fitted_params = []
        for joint in range(4):
            delay, phi, kappa, offset, residual_variance = _fit_joint_dynamics(train, joint)
            transition = _transition_matrix(phi, kappa)
            process_covariances = []
            observation_variances = []
            covariance_weights = []

            velocity_variance = np.var(
                np.concatenate([np.diff(rec.pos[:, joint]) for rec in train if len(rec.pos) > 1])
            )
            initial_variance = max(float(velocity_variance), residual_variance, MIN_VARIANCE)
            initial_covariance = np.diag([max(residual_variance, MIN_VARIANCE), initial_variance])
            initial_process_covariance = np.diag(
                [max(residual_variance * 0.1, MIN_VARIANCE), max(residual_variance, MIN_VARIANCE)]
            )
            initial_observation_covariance = np.array(
                [[max(residual_variance * 0.1, MIN_VARIANCE)]]
            )

            for rec in train:
                if len(rec.pos) < 3:
                    continue
                source_frames = np.arange(len(rec.pos) - 1)
                command_frames = np.maximum(source_frames - delay, 0)
                control = kappa * (rec.cmd[command_frames, joint] - offset)
                transition_offsets = np.column_stack((control, control))
                observations = rec.pos[:, joint, None]

                kalman = KalmanFilter(
                    transition_matrices=transition,
                    transition_offsets=transition_offsets,
                    observation_matrices=np.array([[1.0, 0.0]]),
                    transition_covariance=initial_process_covariance,
                    observation_covariance=initial_observation_covariance,
                    initial_state_mean=np.array([rec.pos[0, joint], 0.0]),
                    initial_state_covariance=initial_covariance,
                )
                fitted_kalman = kalman.em(
                    observations,
                    n_iter=EM_ITERATIONS,
                    em_vars=["transition_covariance", "observation_covariance"],
                )
                process_covariances.append(np.asarray(fitted_kalman.transition_covariance))
                observation_variances.append(
                    float(np.asarray(fitted_kalman.observation_covariance)[0, 0])
                )
                covariance_weights.append(len(rec.pos) - 1)

            if not covariance_weights:
                raise ValueError("Training recordings must contain at least three frames")

            process_covariance = np.average(
                process_covariances, axis=0, weights=covariance_weights
            )
            observation_variance = max(
                float(np.average(observation_variances, weights=covariance_weights)),
                MIN_VARIANCE,
            )
            fitted_params.append(
                JointParameters(
                    delay=delay,
                    phi=phi,
                    kappa=kappa,
                    offset=offset,
                    process_covariance=process_covariance,
                    observation_variance=observation_variance,
                    initial_state_covariance=initial_covariance,
                )
            )

        self.params = fitted_params

    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("Call fit() or provide fitted parameters before predict()")
        return kalman_filter(rec, t, gap, self.params)


def kalman_filter(
    rec: Recording,
    t: np.ndarray,
    gap: int,
    params: list[JointParameters],
) -> np.ndarray:
    """Predict positions at t + HORIZON, using no sensor readings after t-gap.

    Commands are used through frame t only. If a forecast transition needs a
    later command, the last command available at t is held constant.
    """
    from pykalman import KalmanFilter

    frames = np.asarray(t)
    if frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError("t must be a one-dimensional array of integer frame indices")
    if gap < 0:
        raise ValueError("gap must be non-negative")
    if gap >= HISTORY:
        raise ValueError(f"gap must be shorter than the {HISTORY}-frame history window")
    if len(params) != 4:
        raise ValueError("Expected one parameter set for each of the four joints")
    if rec.pos.ndim != 2 or rec.pos.shape[1] != 4 or rec.cmd.ndim != 2 or rec.cmd.shape[1] < 4:
        raise ValueError("Recording must contain four joint positions and commands")
    if len(rec.cmd) != len(rec.pos):
        raise ValueError("Position and command recordings must have the same number of frames")
    if np.any(frames < gap) or np.any(frames + HORIZON >= len(rec.pos)):
        raise ValueError("Requested frames do not have valid observations and targets")

    predictions = np.empty((len(frames), 4), dtype=float)
    for row, frame in enumerate(frames):
        last_observed = int(frame - gap)
        first_frame = max(0, int(frame) - HISTORY + 1)
        forecast_end = int(frame + HORIZON)

        for joint, fitted in enumerate(params):
            if fitted.delay < 0:
                raise ValueError("Command delays must be non-negative")

            process_covariance = np.asarray(fitted.process_covariance, dtype=float)
            initial_covariance = np.asarray(fitted.initial_state_covariance, dtype=float)
            if process_covariance.shape != (2, 2) or initial_covariance.shape != (2, 2):
                raise ValueError("Process and initial-state covariances must be 2-by-2")
            if fitted.observation_variance <= 0:
                raise ValueError("Observation variance must be positive")

            transition = _transition_matrix(fitted.phi, fitted.kappa)
            source_frames = np.arange(first_frame, forecast_end)
            command_frames = np.minimum(
                int(frame),
                np.maximum(source_frames - fitted.delay, 0),
            )
            control = fitted.kappa * (
                rec.cmd[command_frames, joint] - fitted.offset
            )

            observations = np.ma.masked_all((forecast_end - first_frame + 1, 1))
            observed_count = last_observed - first_frame + 1
            observations[:observed_count, 0] = rec.pos[
                first_frame : last_observed + 1, joint
            ]
            transition_offsets = np.column_stack((control, control))

            kalman = KalmanFilter(
                transition_matrices=transition,
                transition_offsets=transition_offsets,
                observation_matrices=np.array([[1.0, 0.0]]),
                transition_covariance=process_covariance,
                observation_covariance=np.array([[fitted.observation_variance]]),
                initial_state_mean=np.array([rec.pos[first_frame, joint], 0.0]),
                initial_state_covariance=initial_covariance,
            )
            state_means, _ = kalman.filter(observations)
            predictions[row, joint] = state_means[-1, 0]

    return predictions


def _fit_joint_dynamics(
    train: list[Recording], joint: int
) -> tuple[int, float, float, float, float]:
    """Choose delay and regression coefficients by pooled training SSE."""
    best = None
    for delay in range(MAX_LAG + 1):
        predictors = []
        targets = []
        for rec in train:
            if len(rec.pos) < 3:
                continue
            position = rec.pos[:, joint]
            velocity = np.diff(position)
            source_frames = np.arange(1, len(position) - 1)
            command_frames = np.maximum(source_frames - delay, 0)
            predictors.append(
                np.column_stack(
                    (
                        velocity[source_frames - 1],
                        rec.cmd[command_frames, joint] - position[source_frames],
                        np.ones(len(source_frames)),
                    )
                )
            )
            targets.append(velocity[source_frames])

        if not predictors:
            raise ValueError("Training recordings must contain at least three frames")
        x = np.concatenate(predictors)
        y = np.concatenate(targets)
        phi, kappa, intercept = np.linalg.lstsq(x, y, rcond=None)[0]
        offset = -intercept / kappa if abs(kappa) > MIN_VARIANCE else 0.0
        prediction = phi * x[:, 0] + kappa * (x[:, 1] - offset)
        residual = y - prediction
        score = float(residual @ residual)

        if best is None or score < best[0]:
            best = (score, delay, float(phi), float(kappa), float(offset), float(np.mean(residual**2)))

    _, delay, phi, kappa, offset, residual_variance = best
    return delay, phi, kappa, offset, max(residual_variance, MIN_VARIANCE)


def _transition_matrix(phi: float, kappa: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - kappa, phi],
            [-kappa, phi],
        ]
    )
