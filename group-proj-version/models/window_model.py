"""A model that predicts from one (HISTORY, columns) window, at any prior level of models/priors.py.

WindowModel does the parts every such model shares: normalization, building windows, the loss and predict.
A model only builds its network with self.inputs and self.joints, and writes forward. CfcModel on WindowModel:

    class CfcModel(WindowModel):
        def __init__(self, prior="P1", hidden_size=32, hparams=None):
            super().__init__(prior)
            self.cfc = Cfc(self.inputs, hidden_size, self.joints, hparams)

        def forward(self, x):
            return self.cfc(x)

    model = CfcModel(prior="P2")

Windows, training frames and gaps are the same as CfcModel (models/cfc.py) and data/dataset.py Windows.
"""
from abc import abstractmethod

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from data.dataset import COLUMNS, HISTORY, HORIZON, MAX_TRAIN_GAP, TEST_GAPS, Recording, make_window, normalization, scale
from models.base import Model
from models.priors import PRIORS


class WindowModel(Model):
    def __init__(self, prior: str = "P1", joints: int = 4) -> None:
        super().__init__()
        self.prior = PRIORS[prior]
        self.inputs = self.prior.inputs # width of the windows forward receives
        self.joints = joints
        self.register_buffer("feature_mean", torch.zeros(len(COLUMNS)))
        self.register_buffer("feature_std", torch.ones(len(COLUMNS)))

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """(batch, HISTORY, inputs) -> (batch, joints): the prediction minus the prior's anchor, in radians"""

    def fit(self, train: list[Recording]) -> None:
        """Mean and std of every channel over the training recordings."""
        mean, std = normalization([rec.raw for rec in train])
        self.feature_mean.copy_(torch.as_tensor(mean))
        self.feature_std.copy_(torch.as_tensor(std))

    def windows(self, rec: Recording, t: np.ndarray, gap: np.ndarray) -> Tensor:
        """(len(t), HISTORY, inputs) windows ending at frames t, the last gap[i] frames of window i without readings."""
        scaled = scale(rec.raw, self.feature_mean.cpu().numpy(), self.feature_std.cpu().numpy())
        windows = [make_window(scaled, frame, int(g))[:, : self.inputs] for frame, g in zip(t, gap)]
        return torch.as_tensor(np.stack(windows), device=self.feature_mean.device)

    def loss(self, batch: list[Recording]) -> Tensor:
        """MSE of target - anchor at one frame and gap per recording.

        Training: a random frame and a random gap up to MAX_TRAIN_GAP.
        Evaluation: the middle frame, with gaps spread over 0..MAX_TRAIN_GAP so the loss is the same every time.
        """
        windows = []
        targets = []
        for index, rec in enumerate(batch):
            first_t = max(TEST_GAPS)
            stop_t = len(rec.pos) - HORIZON
            if self.training:
                t = int(torch.randint(first_t, stop_t, ()))
                gap = int(torch.randint(MAX_TRAIN_GAP + 1, ()))
            else:
                t = first_t + (stop_t - first_t - 1) // 2
                gap = round(index * MAX_TRAIN_GAP / max(len(batch) - 1, 1))

            frame = np.array([t])
            last_seen = np.full((1, self.joints), t - gap)
            windows.append(self.windows(rec, frame, [gap]))
            targets.append(rec.pos[t + HORIZON] - self.prior.anchor.predict(rec, frame, last_seen)[0])

        x = torch.cat(windows)
        target = torch.as_tensor(np.stack(targets), dtype=torch.float32, device=x.device)
        return F.mse_loss(self(x), target)

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        """Positions at t + HORIZON: the prior's anchor plus the network's correction."""
        # one window per frame, so every joint uses the oldest joint's reading (at most a window back)
        gap = np.minimum(t - last_seen.min(axis=1), HISTORY - 1)
        oldest = np.repeat((t - gap)[:, None], self.joints, axis=1)

        self.eval()
        with torch.no_grad():
            correction = self(self.windows(rec, t, gap)).cpu().numpy()
        return self.prior.anchor.predict(rec, t, oldest) + correction
