"""Stale-innovation predictor:  q_hat(t + H) = m(t + H) + g(age) * (q(r) - m(r))
m only sees commands (lagged command, linear fit or the GRU), r is the frame of the newest reading
"""
from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from data.dataset import HORIZON, Recording
from models.base import Model
from models.baselines import Smith, lagged_command, lookup_joint_reading

WARMUP = 20  # first frames of a recording excluded from the loss
STEP_SCALE = 0.01  # radians
MAX_AGE = 400 # older readings reuse the gain at 400 frames (~6.8 s)


class CommandAnchor(Model):
    """m(tau) = c(tau - lag). With gain 1 this is the Smith predictor"""

    def __init__(self, joints: int = 4, max_age: int = MAX_AGE) -> None:
        super().__init__()
        self.register_buffer("lag", torch.full((joints,), HORIZON))
        self.register_buffer("gain", torch.ones(max_age + 1, joints))

    def fit(self, train: list[Recording]) -> None:
        # same lag as the Smith predictor
        smith = Smith(len(self.lag))
        smith.fit(train)
        self.lag.copy_(smith.lag)

    @staticmethod
    def tracking_error(rec: Recording, lag: list[int]) -> np.ndarray:
        """e(tau) = q(tau) - c(tau - lag), (frames, joints)"""
        return rec.pos - lagged_command(rec, lag)

    def anchor(self, rec: Recording) -> np.ndarray:
        return lagged_command(rec, self.lag.tolist())

    def fit_gain(self, recordings: list[Recording], anchors: list[np.ndarray]) -> np.ndarray:
        """Sets gain from anchors of models not trained on these recordings' motions. Returns the unclipped gain."""
        num = np.zeros(self.gain.shape)
        den = np.zeros(self.gain.shape)

        for rec, m in zip(recordings, anchors):
            eta = rec.pos - m  # how wrong the anchor is on this recording
            n = len(eta)

            # regression slope of eta(tau) on eta(tau - k), for every age k
            for k in range(min(len(num), n)):
                now = eta[k:]
                before = eta[: n - k]
                num[k] += (now * before).sum(0)
                den[k] += (before ** 2).sum(0)

        raw = num / den
        self.gain.copy_(torch.from_numpy(raw.clip(0, 1)))
        return raw

    def with_gain(self, value: float):
        """A copy with constant gain: 1.0 is the neural Smith predictor, 0.0 is open loop."""
        model = deepcopy(self)
        model.gain.fill_(value)
        return model

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        m = self.anchor(rec)

        age = t[:, None] + HORIZON - last_seen
        age = np.clip(age, 0, len(self.gain) - 1)
        gain = self.gain.double().cpu().numpy()
        g = np.take_along_axis(gain, age, axis=0)

        # the anchor's error at the time of the reading
        residual = lookup_joint_reading(rec.pos, last_seen) - lookup_joint_reading(m, last_seen)

        return m[t + HORIZON] + g * residual


class LinearAnchor(CommandAnchor):
    """lagged command + ridge regression of the tracking error on c(tau - H) and its change since each of LAGS"""
    LAGS = (1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70) # roughly log spaced out to ~1.2 s
    SKIP = 80  # longest lag + H, so no feature reaches back past the start

    def __init__(self, joints: int = 4, max_age: int = MAX_AGE, ridge: float = 1e-3) -> None:
        super().__init__(joints, max_age)
        self.ridge = ridge  # per training frame, on standardised features

        width = joints * (1 + len(self.LAGS))
        self.register_buffer("feature_mean", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("feature_std", torch.ones(width, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(width + 1, joints, dtype=torch.float64))

    def features(self, rec: Recording) -> np.ndarray:
        x = np.maximum(np.arange(len(rec.cmd)) - HORIZON, 0)  # frame tau - H, held at 0

        cols = []
        for j in range(rec.cmd.shape[1]):
            c = rec.cmd[:, j]
            cols.append(c[x])

            for k in self.LAGS:
                earlier = c[np.maximum(x - k, 0)]
                cols.append(earlier - c[x])

        return np.stack(cols, axis=1)

    def design(self, rec: Recording) -> np.ndarray:
        z = self.features(rec) - self.feature_mean.numpy()
        z = z / self.feature_std.numpy()
        intercept = np.ones((len(z), 1))
        return np.concatenate([z, intercept], axis=1)

    def fit(self, train: list[Recording]) -> None:
        super().fit(train)
        lag = self.lag.tolist()

        # standardise the features
        raw = []
        for r in train:
            raw.append(self.features(r)[self.SKIP:])
        raw = np.concatenate(raw)
        self.feature_mean.copy_(torch.from_numpy(raw.mean(0)))
        self.feature_std.copy_(torch.from_numpy(raw.std(0) + 1e-9))

        # ridge regression of the tracking error on those features
        z = []
        e = []
        for r in train:
            z.append(self.design(r)[self.SKIP:])
            e.append(self.tracking_error(r, lag)[self.SKIP:])
        z = np.concatenate(z)
        e = np.concatenate(e)

        penalty = self.ridge * len(z) * np.eye(z.shape[1])
        penalty[-1, -1] = 0  # don't shrink the intercept
        w = np.linalg.solve(z.T @ z + penalty, z.T @ e)
        self.weights.copy_(torch.from_numpy(w))

    def anchor(self, rec: Recording) -> np.ndarray:
        lagged = super().anchor(rec)
        error = self.design(rec) @ self.weights.numpy()
        return lagged + error


class StaleInnovation(CommandAnchor):
    # A GRU over the commands predicts the tracking error, readings only come in through the gain
    def __init__(self, joints: int = 4, servos: int = 5, hidden: int = 96, max_age: int = MAX_AGE) -> None:
        super().__init__(joints, max_age)
        self.gru = nn.GRU(2 * servos, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hidden, joints)

        self.register_buffer("cmd_mean", torch.zeros(servos))
        self.register_buffer("cmd_std", torch.ones(servos))
        self.register_buffer("error_std", torch.ones(joints))

    def fit(self, train: list[Recording]) -> None:
        """Sets lag, cmd_mean, cmd_std and error_std."""
        super().fit(train)
        lag = self.lag.tolist()

        cmds = np.concatenate([r.cmd_all for r in train])
        errors = np.concatenate([self.tracking_error(r, lag) for r in train])

        self.cmd_mean.copy_(torch.from_numpy(cmds.mean(0)))
        self.cmd_std.copy_(torch.from_numpy(cmds.std(0) + 1e-6))
        self.error_std.copy_(torch.from_numpy(errors.std(0)))

    def features(self, rec: Recording) -> Tensor:
        """(frames, 2 * servos): standardised commands and their one-frame change"""
        cmd = torch.from_numpy(rec.cmd_all).float().to(self.cmd_mean.device)
        step = torch.diff(cmd, dim=0, prepend=cmd[:1])

        standardised = (cmd - self.cmd_mean) / self.cmd_std
        return torch.cat([standardised, step / STEP_SCALE], dim=1)

    def forward(self, u: Tensor) -> Tensor:
        """(batch, frames, 2 * servos) -> (batch, frames, joints): scaled e(t + H) at each frame t"""
        hidden = self.gru(u)[0]
        return self.out(hidden)

    def loss(self, batch: list[Recording]) -> Tensor:
        """Mean squared error of the scaled tracking error over frames WARMUP .. end - H."""
        device = self.error_std.device
        lag = self.lag.tolist()

        inputs = []
        targets = []
        masks = []
        for rec in batch:
            e = torch.from_numpy(self.tracking_error(rec, lag)).float().to(device)
            e = e / self.error_std

            # the output at frame t is e(t + H): shift the target by H, the padded end is masked out
            target = torch.cat([e[HORIZON:], e.new_zeros(HORIZON, e.shape[1])])

            mask = e.new_ones(len(e))
            mask[:WARMUP] = 0
            mask[len(e) - HORIZON:] = 0

            inputs.append(self.features(rec))
            targets.append(target)
            masks.append(mask)

        u = pad_sequence(inputs, batch_first=True)
        y = pad_sequence(targets, batch_first=True)
        mask = pad_sequence(masks, batch_first=True)

        squared = ((self(u) - y) ** 2).mean(-1)
        return (squared * mask).sum() / mask.sum()

    @torch.no_grad()
    def anchor(self, rec: Recording) -> np.ndarray:
        """m(tau) for every frame, (frames, joints). e_hat of the first H frames repeats the first output."""
        # dropout off, otherwise every call gives a slightly different answer. put the mode back after
        was_training = self.training
        self.eval()

        u = self.features(rec)[None]  # batch of one
        scaled = self(u)[0]
        self.train(was_training)

        # row t holds e(t + H), move it H rows down so row tau holds e(tau)
        start = scaled[:1].expand(HORIZON, -1)
        e_hat = torch.cat([start, scaled[:-HORIZON]]) * self.error_std

        return lagged_command(rec, self.lag.tolist()) + e_hat.double().cpu().numpy()
