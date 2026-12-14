"""Stale-innovation predictor.

q_hat(t + H) = m(t + H) + g(age) * (q(last_seen) - m(last_seen)),   age = t + H - last_seen
m(tau)       = c(tau - lag) + e_hat(tau)            anchor: lagged command plus a GRU's estimate, from
                                                    commands up to tau - H, of e(tau) = q(tau) - c(tau - lag)
g(k)         = least-squares coefficient of q(tau) - m(tau) on its value k frames earlier, clipped to [0, 1]

g = 1 is a Smith predictor with a learned anchor; g = 0 is open loop.
Padding of variable-length recordings follows collate_batch in CSC413 Lab 10 (torch.nn.utils.rnn.pad_sequence).
"""
from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from data.dataset import HORIZON
from data.recordings import Recording
from models.base import Model
from models.baselines import Smith, lagged_command, lookup_joint_reading

WARMUP = 20  # first frames of a recording excluded from the loss
STEP_SCALE = 0.01  # radians


class StaleInnovation(Model):
    def __init__(self, joints: int = 4, servos: int = 5, hidden: int = 96, max_age: int = 160) -> None:
        super().__init__()
        self.gru = nn.GRU(2 * servos, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hidden, joints)
        self.register_buffer("lag", torch.full((joints,), HORIZON))
        self.register_buffer("cmd_mean", torch.zeros(servos))
        self.register_buffer("cmd_std", torch.ones(servos))
        self.register_buffer("error_std", torch.ones(joints))
        self.register_buffer("gain", torch.ones(max_age + 1, joints))

    def fit(self, train: list[Recording]) -> None:
        """Sets lag, cmd_mean, cmd_std and error_std."""
        smith = Smith(len(self.lag))
        smith.fit(train)
        cmds = np.concatenate([r.cmd_all for r in train])
        errors = np.concatenate([self.tracking_error(r, smith.lag.tolist()) for r in train])
        self.lag.copy_(smith.lag)
        self.cmd_mean.copy_(torch.from_numpy(cmds.mean(0)))
        self.cmd_std.copy_(torch.from_numpy(cmds.std(0) + 1e-6))
        self.error_std.copy_(torch.from_numpy(errors.std(0)))

    @staticmethod
    def tracking_error(rec: Recording, lag: list[int]) -> np.ndarray:
        """e(tau) = q(tau) - c(tau - lag), (frames, joints)"""
        return rec.pos - lagged_command(rec, lag)

    def features(self, rec: Recording) -> Tensor:
        """(frames, 2 * servos): standardised commands and their one-frame change"""
        cmd = torch.from_numpy(rec.cmd_all).float().to(self.cmd_mean.device)
        step = torch.diff(cmd, dim=0, prepend=cmd[:1])
        return torch.cat([(cmd - self.cmd_mean) / self.cmd_std, step / STEP_SCALE], dim=1)

    def forward(self, u: Tensor) -> Tensor:
        """(batch, frames, 2 * servos) -> (batch, frames, joints): scaled e(t + H) at each frame t"""
        return self.out(self.gru(u)[0])

    def loss(self, batch: list[Recording]) -> Tensor:
        """Mean squared error of the scaled tracking error over frames WARMUP .. end - H."""
        device, lag = self.error_std.device, self.lag.tolist()
        targets, masks = [], []
        for rec in batch:
            e = torch.from_numpy(self.tracking_error(rec, lag)).float().to(device) / self.error_std
            targets.append(torch.cat([e[HORIZON:], e.new_zeros(HORIZON, e.shape[1])]))
            mask = e.new_ones(len(e))
            mask[:WARMUP] = 0
            mask[len(e) - HORIZON :] = 0
            masks.append(mask)
        u = pad_sequence([self.features(r) for r in batch], batch_first=True)
        y = pad_sequence(targets, batch_first=True)
        mask = pad_sequence(masks, batch_first=True)
        return (((self(u) - y) ** 2).mean(-1) * mask).sum() / mask.sum()

    @torch.no_grad()
    def anchor(self, rec: Recording) -> np.ndarray:
        """m(tau) for every frame, (frames, joints). e_hat of the first H frames repeats the first output."""
        scaled = self(self.features(rec)[None])[0]
        e_hat = torch.cat([scaled[:1].expand(HORIZON, -1), scaled[:-HORIZON]]) * self.error_std
        return lagged_command(rec, self.lag.tolist()) + e_hat.double().cpu().numpy()

    def fit_gain(self, recordings: list[Recording], anchors: list[np.ndarray]) -> np.ndarray:
        """Sets gain from anchors of models not trained on these recordings' motions. Returns the unclipped gain."""
        num, den = np.zeros(self.gain.shape), np.zeros(self.gain.shape)
        for rec, m in zip(recordings, anchors):
            eta = rec.pos - m
            for k in range(min(len(num), len(eta))):
                num[k] += (eta[k:] * eta[: len(eta) - k]).sum(0)
                den[k] += (eta[: len(eta) - k] ** 2).sum(0)
        raw = num / den
        self.gain.copy_(torch.from_numpy(raw.clip(0, 1)))
        return raw

    def with_gain(self, value: float) -> "StaleInnovation":
        """A copy with constant gain: 1.0 is the neural Smith predictor, 0.0 is open loop."""
        model = deepcopy(self)
        model.gain.fill_(value)
        return model

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        m = self.anchor(rec)
        age = t[:, None] + HORIZON - last_seen
        g = np.take_along_axis(self.gain.double().cpu().numpy(), age, axis=0)
        return m[t + HORIZON] + g * (lookup_joint_reading(rec.pos, last_seen) - lookup_joint_reading(m, last_seen))
