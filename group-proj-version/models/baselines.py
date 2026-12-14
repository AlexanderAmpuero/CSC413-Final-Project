"""Classical predictors with no trainable parameters."""
from dataclasses import dataclass

import numpy as np
import torch

from data.dataset import HISTORY, HORIZON, Recording
from models.base import Model

MAX_LAG = HORIZON + 12
#LAG_FIT_GAPS = (0, 12, 24)

#Helpers
def lagged_command(rec: Recording, lag: list[int]) -> np.ndarray:
    """c_j(tau - lag_j) for every frame tau, (frames, joints); the first command is held before frame 0."""
    tau = np.arange(len(rec.cmd))
    return np.stack([rec.cmd[np.maximum(tau - k, 0), j] for j, k in enumerate(lag)], axis=1)


def lookup_joint_reading(x: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
    return np.take_along_axis(x, last_seen, axis=0)


#Baseline models
class Hold(Model):
    """q(last_seen)"""

    def fit(self, train: list[Recording]) -> None:
        pass

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        return lookup_joint_reading(rec.pos, last_seen)


class DeadReckoning(Hold):
    """q(last_seen) + c(t) - c(last_seen); the dead_reckoning of data/dataset.py"""

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        return lookup_joint_reading(rec.pos, last_seen) + rec.cmd[t] - lookup_joint_reading(rec.cmd, last_seen)


class Smith(Model):
    """q(last_seen) + c(t + H - lag) - c(last_seen - lag), with lag >= H fitted per joint"""

    def __init__(self, joints: int = 4) -> None:
        super().__init__()
        self.register_buffer("lag", torch.full((joints,), HORIZON))

    def fit(self, train: list[Recording]) -> None:
        sse = np.full((MAX_LAG + 1, len(self.lag)), np.inf)
        for k in range(HORIZON, MAX_LAG + 1):
            self.lag.fill_(k)
            sse[k] = 0
            for rec in train:
                t = np.arange(len(rec.pos) - HORIZON)
                last_seen = np.repeat(t[:, None], len(self.lag), axis=1)
                sse[k] += ((self.predict(rec, t, last_seen) - rec.pos[t + HORIZON]) ** 2).sum(0)
        self.lag.copy_(torch.from_numpy(sse.argmin(0)))

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        c = lagged_command(rec, self.lag.tolist())
        return lookup_joint_reading(rec.pos, last_seen) + c[t + HORIZON] - lookup_joint_reading(c, last_seen)


#Kalman baseline
MIN_VARIANCE = 1e-8
EM_ITERATIONS = 5
PHI = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
KAPPA = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
FIT_AGES = (0, 6, 24, 72, 150) # 150 is about the longest test delay
FIT_EVERY = 8


@dataclass(frozen=True)
class JointParameters:
    """Fitted parameters for one joint, in radians and per-frame units."""

    delay: int
    phi: float
    kappa: float
    offset: float | None # None: command minus position at the newest reading
    process_covariance: np.ndarray
    observation_variance: float
    initial_state_covariance: np.ndarray


class KalmanBaseline(Model):
    """Kalman filter baseline.

    What it does
        Predicts the joint positions 100 ms ahead while sensor readings are missing.
        No neural network: a classical filter that the learned models must beat.

    How it works (Sinopoli et al., "Kalman filtering with intermittent observations" (2004) https://doi.org/10.1109/TAC.2004.834121)
        Each frame of the 4-second input window:
            reading arrived -> PREDICT, then UPDATE (blend the reading with the prediction)
            reading lost -> PREDICT only (uncertainty grows)
        After the last frame, PREDICT 6 more frames to reach the target time.

    Motion model, per joint
        State x = [q, v]: position and change in position per frame.
            v[k+1] = phi * v[k] + kappa * (c[k - d] - offset - q[k])
            q[k+1] = q[k] + v[k+1]
        c: command, d: command delay in frames, phi: momentum, kappa: how strongly the joint follows the command,
        offset: command minus position at the last reading (e.g. sag under gravity).

    Fitted on training data only
        d, phi and kappa on the error of multi-step forecasts, then the noise covariances Q and R with EM.
    """

    def __init__(self, params: list[JointParameters] | None = None) -> None:
        super().__init__()
        self.params = params

    def fit(self, train: list[Recording]) -> None:
        """Fit each joint's motion and noise parameters using training recordings only."""
        from pykalman import KalmanFilter

        if not train:
            raise ValueError("Cannot fit Kalman parameters: training recordings are empty")
        joints = train[0].pos.shape[1]
        for rec in train:
            if rec.pos.ndim != 2 or rec.pos.shape[1] != joints or rec.cmd.shape[1] < joints or len(rec.pos) != len(rec.cmd):
                raise ValueError(f"Recording {rec.task!r} must have aligned positions and commands for {joints} joints")

        fitted_params = []
        for joint in range(joints):
            delay, phi, kappa = _fit_joint_dynamics(train, joint)
            residual_variance = _one_step_variance(train, joint, delay, phi, kappa)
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
                # one steady error per recording here, the forecast takes it at the newest reading
                offset = float(np.mean(rec.cmd[np.maximum(source_frames - 1 - delay, 0), joint] - rec.pos[source_frames, joint]))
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
                    offset=None,
                    process_covariance=process_covariance,
                    observation_variance=observation_variance,
                    initial_state_covariance=initial_covariance,
                )
            )

        self.params = fitted_params

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("Call fit() or provide fitted parameters before predict()")
        return kalman_filter(rec, t, last_seen, self.params)


def kalman_filter(
    rec: Recording,
    t: np.ndarray,
    last_seen: np.ndarray,
    params: list[JointParameters],
) -> np.ndarray:
    """Predict positions at t + HORIZON, using no reading of a joint after its last_seen frame.

    Commands are used through frame t only. If a forecast transition needs a
    later command, the last command available at t is held constant.
    Each window starts HISTORY - 1 frames before t, or at the newest reading if that is older,
    and all windows are filtered together (the same steps as pykalman's KalmanFilter.filter).
    """
    frames = np.asarray(t)
    joints = len(params)
    if frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer):
        raise ValueError("t must be a one-dimensional array of integer frame indices")
    last_seen = np.asarray(last_seen)
    if last_seen.shape != (len(frames), joints):
        raise ValueError("last_seen must hold one frame per joint for every t")
    if np.any(last_seen > frames[:, None]):
        raise ValueError("last_seen must not be after t")
    if rec.pos.ndim != 2 or rec.pos.shape[1] != joints or rec.cmd.ndim != 2 or rec.cmd.shape[1] < joints:
        raise ValueError(f"Recording must contain {joints} joint positions and commands")
    if len(rec.cmd) != len(rec.pos):
        raise ValueError("Position and command recordings must have the same number of frames")
    if np.any(last_seen < 0) or np.any(frames + HORIZON >= len(rec.pos)):
        raise ValueError("Requested frames do not have valid observations and targets")

    predictions = np.empty((len(frames), joints), dtype=float)
    for joint, fitted in enumerate(params):
        if fitted.delay < 0:
            raise ValueError("Command delays must be non-negative")

        process_covariance = np.asarray(fitted.process_covariance, dtype=float)
        initial_covariance = np.asarray(fitted.initial_state_covariance, dtype=float)
        if process_covariance.shape != (2, 2) or initial_covariance.shape != (2, 2):
            raise ValueError("Process and initial-state covariances must be 2-by-2")
        if fitted.observation_variance <= 0:
            raise ValueError("Observation variance must be positive")

        q = rec.pos[:, joint]
        c = rec.cmd[:, joint]
        last = last_seen[:, joint]
        transition = _transition_matrix(fitted.phi, fitted.kappa)
        if fitted.offset is None:
            offset = c[np.maximum(last - 1 - fitted.delay, 0)] - q[last]
        else:
            offset = np.full(len(frames), fitted.offset)

        # every window as one row, step k is frame start + k of that window
        start = np.maximum(np.minimum(frames - HISTORY + 1, last), 0)
        steps = frames + HORIZON - start
        mean = np.column_stack((q[start], np.zeros(len(frames))))
        cov = np.repeat(initial_covariance[None], len(frames), axis=0)
        out = np.empty(len(frames))

        for k in range(int(steps.max()) + 1):
            frame = np.minimum(start + k, len(q) - 1)
            if k > 0:
                # PREDICT, the step into this frame uses the command from the frame before it
                command_frames = np.minimum(frames, np.maximum(frame - 1 - fitted.delay, 0))
                control = fitted.kappa * (c[command_frames] - offset)
                mean = mean @ transition.T + control[:, None]
                cov = transition @ cov @ transition.T + process_covariance

            # UPDATE with the reading, if it is one the model has
            seen = (start + k <= last)
            if seen.any():
                s = cov[seen, 0, 0] + fitted.observation_variance
                gain = cov[seen, :, 0] / s[:, None]
                innovation = q[frame[seen]] - mean[seen, 0]
                mean[seen] = mean[seen] + gain * innovation[:, None]
                cov[seen] = cov[seen] - gain[:, :, None] * cov[seen, 0][:, None, :]

            done = steps == k
            out[done] = mean[done, 0]

        predictions[:, joint] = out

    return predictions


def _servo_run(c, pos, r, t, delay, phi, kappa, first=0):
    # forecast from the reading at r to t + H with the offset at that reading, commands after t are held
    # phi and kappa can be (grid, 1) columns, so one call tries the whole grid
    q = pos[r]
    v = q - pos[np.maximum(r - 1, first)]
    offset = c[np.maximum(r - 1 - delay, first)] - q

    steps = t + HORIZON - r
    for k in range(int(steps.max())):
        running = k < steps
        command = c[np.clip(r + k - delay, first, t)]
        new_v = phi * v + kappa * (command - offset - q)
        v = np.where(running, new_v, v)
        q = np.where(running, q + v, q)
    return q


def _fit_joint_dynamics(train: list[Recording], joint: int) -> tuple[int, float, float]:
    """Choose delay, phi and kappa by the error of forecasts from readings 0 to 150 frames old.

    One-frame changes are mostly encoder steps (0.0015 rad, ~60% of frames have none),
    so a one-step fit gives a negative kappa that pushes the joint away from its command.
    """
    # all training recordings end to end, first = where each fit frame's recording starts
    cmd = np.concatenate([r.cmd[:, joint] for r in train])
    pos = np.concatenate([r.pos[:, joint] for r in train])
    starts = np.cumsum([0] + [len(r.pos) for r in train])
    t = []
    for a, b in zip(starts[:-1], starts[1:]):
        t.append(a + np.arange(HISTORY - 1, b - a - HORIZON, FIT_EVERY))
    t = np.concatenate(t)
    first = starts[np.searchsorted(starts, t, "right") - 1]

    phi_grid, kappa_grid = np.meshgrid(PHI, KAPPA, indexing="ij")
    phi = phi_grid.reshape(-1, 1)
    kappa = kappa_grid.reshape(-1, 1)
    delays = range(MAX_LAG + 1)
    err = np.zeros((len(delays), len(phi)))

    for age in FIT_AGES:
        r = np.maximum(t - age, first)
        target = pos[t + HORIZON]
        hold = ((pos[r] - target) ** 2).sum()  # each age counts relative to just holding the reading
        for i, d in enumerate(delays):
            q = _servo_run(cmd, pos, r, t, d, phi, kappa, first)
            err[i] += ((q - target) ** 2).sum(1) / hold

    best_delay, best_pair = np.unravel_index(err.argmin(), err.shape)
    return delays[best_delay], float(phi[best_pair, 0]), float(kappa[best_pair, 0])


def _one_step_variance(train: list[Recording], joint: int, delay: int, phi: float, kappa: float) -> float:
    """Variance of the one-frame change the motion model does not explain, to start EM from."""
    residuals = []
    for rec in train:
        q = rec.pos[:, joint]
        c = rec.cmd[:, joint]
        if len(q) < 3:
            continue
        v = np.diff(q)
        s = np.arange(1, len(q) - 1)
        offset = c[np.maximum(s - 1 - delay, 0)] - q[s]
        predicted = phi * v[s - 1] + kappa * (c[np.maximum(s - delay, 0)] - offset - q[s])
        residuals.append(v[s] - predicted)
    return max(float(np.mean(np.concatenate(residuals) ** 2)), MIN_VARIANCE)


def _transition_matrix(phi: float, kappa: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - kappa, phi],
            [-kappa, phi],
        ]
    )
