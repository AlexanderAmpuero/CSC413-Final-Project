"""Classical predictors with no trainable parameters."""
import numpy as np
import torch

from data.dataset import HORIZON
from data.recordings import Recording
from models.base import Model

MAX_LAG = HORIZON + 12
LAG_FIT_GAPS = (0, 12, 24)


def lagged_command(rec: Recording, lag: list[int]) -> np.ndarray:
    """c_j(tau - lag_j) for every frame tau, (frames, joints); the first command is held before frame 0."""
    tau = np.arange(len(rec.cmd))
    return np.stack([rec.cmd[np.maximum(tau - k, 0), j] for j, k in enumerate(lag)], axis=1)


def lookup_joint_reading(x: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
    return np.take_along_axis(x, last_seen, axis=0)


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
                t = np.arange(max(LAG_FIT_GAPS), len(rec.pos) - HORIZON)
                for gap in LAG_FIT_GAPS:
                    last_seen = np.repeat((t - gap)[:, None], len(self.lag), axis=1)
                    sse[k] += ((self.predict(rec, t, last_seen) - rec.pos[t + HORIZON]) ** 2).sum(0)
        self.lag.copy_(torch.from_numpy(sse.argmin(0)))

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        c = lagged_command(rec, self.lag.tolist())
        return lookup_joint_reading(rec.pos, last_seen) + c[t + HORIZON] - lookup_joint_reading(c, last_seen)
