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


class Hold(Model):
    """q(t - gap)"""

    def fit(self, train: list[Recording]) -> None:
        pass

    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        return rec.pos[t - gap]


class DeadReckoning(Hold):
    """q(t - gap) + c(t) - c(t - gap); the dead_reckoning of data/dataset.py"""

    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        return rec.pos[t - gap] + rec.cmd[t] - rec.cmd[t - gap]


class Smith(Model):
    """q(t - gap) + c(t + H - lag) - c(t - gap - lag), with lag >= H fitted per joint"""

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
                    sse[k] += ((self.predict(rec, t, gap) - rec.pos[t + HORIZON]) ** 2).sum(0)
        self.lag.copy_(torch.from_numpy(sse.argmin(0)))

    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        c = lagged_command(rec, self.lag.tolist())
        return rec.pos[t - gap] + c[t + HORIZON] - c[t - gap]
