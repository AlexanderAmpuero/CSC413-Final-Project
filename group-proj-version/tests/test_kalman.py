import numpy as np
import pytest

from data.dataset import HORIZON
from data.recordings import Recording
from models.kalman_baseline import KalmanBaseline, JointParameters, kalman_filter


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

    prediction = kalman_filter(rec, np.array([0]), gap=0, params=params)

    assert prediction.shape == (1, 4)
    np.testing.assert_allclose(prediction[0], np.full(4, 0.5))


def test_fit_sets_parameters_for_each_joint() -> None:
    pytest.importorskip("pykalman")

    rng = np.random.default_rng(4)
    commands = rng.normal(0.0, 0.2, (40, 4))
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
