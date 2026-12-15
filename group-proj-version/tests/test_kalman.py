import numpy as np
import pytest

from data.dataset import HISTORY, HORIZON, Recording
from models.baselines import JointParameters, KalmanBaseline, kalman_filter


def test_kalman_predicts_without_using_future_readings_or_commands() -> None:
    pytest.importorskip("pykalman")

    positions = np.full((HORIZON + 1, 4), 10.0)
    positions[0] = 0.0
    commands = np.full((HORIZON + 1, 4), 9.0)
    commands[0] = 0.5
    rec = Recording("synthetic", "test", positions, commands, commands)
    params = [
        JointParameters(
            delay=0,
            phi=0.0,
            kappa=1.0,
            offset=0.0,
            process_covariance=np.zeros((2, 2)),
            observation_variance=0.1,
            initial_state_covariance=np.eye(2) * 0.1,
        )
        for _ in range(4)
    ]

    prediction = kalman_filter(rec, np.array([0]), last_seen=np.zeros((1, 4), dtype=int), params=params)

    assert prediction.shape == (1, 4)
    np.testing.assert_allclose(prediction[0], np.full(4, 0.5))


def test_fit_sets_parameters_for_each_joint() -> None:
    pytest.importorskip("pykalman")

    rng = np.random.default_rng(4)
    commands = rng.normal(0.0, 0.2, (400, 4))  # the fit needs at least one full window
    positions = np.zeros_like(commands)
    velocity = np.zeros_like(commands)
    for frame in range(len(positions) - 1):
        delayed = commands[max(frame - 2, 0)]
        velocity[frame + 1] = (
            0.7 * velocity[frame] + 0.25 * (delayed - 0.05 - positions[frame])
        )
        positions[frame + 1] = positions[frame] + velocity[frame + 1]

    rec = Recording("synthetic", "train", positions, commands, commands)
    model = KalmanBaseline()

    model.fit([rec])

    assert model.params is not None
    assert len(model.params) == 4
    for params in model.params:
        assert params.delay >= 0
        assert params.process_covariance.shape == (2, 2)
        assert params.observation_variance > 0


def test_filter_matches_pykalman_frame_by_frame() -> None:
    pykalman = pytest.importorskip("pykalman")
    from models.baselines import _transition_matrix

    rng = np.random.default_rng(1)
    positions = np.cumsum(rng.normal(0, 0.01, (600, 4)), axis=0)
    commands = positions + rng.normal(0, 0.02, (600, 4))
    rec = Recording("synthetic", "test", positions, commands, commands)
    t = np.array([5, 250, 300, 590])
    last_seen = t[:, None] - np.array([[0, 3, 5, 1], [0, 30, 245, 249], [12, 0, 299, 7], [0, 1, 2, 300]])
    params = [
        JointParameters(delay=d, phi=0.8, kappa=0.1, offset=None, process_covariance=np.diag([1e-6, 1e-5]),
                        observation_variance=1e-4, initial_state_covariance=np.eye(2) * 1e-3)
        for d in (0, 3, 7, 18)
    ]

    expected = np.empty((len(t), 4))
    for row, frame in enumerate(t):
        for j, p in enumerate(params):
            last = last_seen[row, j]
            first = max(min(frame - HISTORY + 1, last), 0)
            offset = commands[max(last - 1 - p.delay, 0), j] - positions[last, j]
            source = np.arange(first, frame + HORIZON)
            control = p.kappa * (commands[np.minimum(frame, np.maximum(source - p.delay, 0)), j] - offset)
            observations = np.ma.masked_all((frame + HORIZON - first + 1, 1))
            observations[: last - first + 1, 0] = positions[first : last + 1, j]
            kalman = pykalman.KalmanFilter(
                transition_matrices=_transition_matrix(p.phi, p.kappa), transition_offsets=np.column_stack((control, control)),
                observation_matrices=np.array([[1.0, 0.0]]), transition_covariance=p.process_covariance,
                observation_covariance=np.array([[p.observation_variance]]), initial_state_mean=np.array([positions[first, j], 0.0]),
                initial_state_covariance=p.initial_state_covariance,
            )
            expected[row, j] = kalman.filter(observations)[0][-1, 0]

    np.testing.assert_allclose(kalman_filter(rec, t, last_seen, params), expected, atol=1e-12)


def test_no_reading_after_last_seen_or_command_after_t() -> None:
    rng = np.random.default_rng(2)
    positions = np.cumsum(rng.normal(0, 0.01, (600, 4)), axis=0)
    commands = positions + rng.normal(0, 0.02, (600, 4))
    rec = Recording("synthetic", "test", positions, commands, commands)
    params = [
        JointParameters(delay=5, phi=0.9, kappa=0.05, offset=None, process_covariance=np.diag([1e-6, 1e-5]),
                        observation_variance=1e-4, initial_state_covariance=np.eye(2) * 1e-3)
        for _ in range(4)
    ]
    t = np.array([300])
    last_seen = t[:, None] - np.array([[0, 24, 72, 260]])
    before = kalman_filter(rec, t, last_seen, params)

    later = Recording("synthetic", "test", positions.copy(), commands.copy(), commands)
    for j in range(4):
        later.pos[last_seen[0, j] + 1 :, j] += 1.0
    later.cmd[t[0] + 1 :] += 1.0
    np.testing.assert_allclose(kalman_filter(later, t, last_seen, params), before)
