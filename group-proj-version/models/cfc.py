"""
Source:  https://github.com/raminmh/CfC/blob/main/torch_cfc.py
"""

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from data.dataset import (
    CMD,
    COLUMNS,
    FRAME_SECONDS,
    HISTORY,
    HORIZON,
    MAX_TRAIN_GAP,
    MIN_STD,
    SENSORS,
    TEST_GAPS,
)
from data.recordings import Recording
from models.base import Model


INPUT_SIZE = 26
OUTPUT_SIZE = 4

class CfcCell(nn.Module):
    def __init__(self, input_size, hidden_size, hparams):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.hparams = hparams
        self._no_gate = hparams.get("no_gate", False)
        self._minimal = hparams.get("minimal", False)

        activations = {
            "silu": nn.SiLU,
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
        }
        activation_name = hparams["backbone_activation"]
        if activation_name not in activations:
            raise ValueError(f"Unknown activation: {activation_name}")
        backbone_activation = activations[activation_name]

        units = hparams["backbone_units"]
        layer_list = [
            nn.Linear(input_size + hidden_size, units),
            backbone_activation(),
        ]

        for _ in range(1, hparams["backbone_layers"]):
            layer_list.extend(
                (
                    nn.Linear(units, units),
                    backbone_activation(),
                )
            )
            if "backbone_dr" in hparams:
                layer_list.append(nn.Dropout(hparams["backbone_dr"]))

        self.backbone = nn.Sequential(*layer_list)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.ff1 = nn.Linear(units, hidden_size)

        if self._minimal:
            self.w_tau = nn.Parameter(torch.zeros(1, hidden_size))
            self.A = nn.Parameter(torch.ones(1, hidden_size))
        else:
            self.ff2 = nn.Linear(units, hidden_size)
            self.time_a = nn.Linear(units, hidden_size)
            self.time_b = nn.Linear(units, hidden_size)

        self.init_weights()

    def init_weights(self):
        init_gain = self.hparams.get("init")
        if init_gain is not None:
            for parameter in self.parameters():
                if parameter.dim() == 2:
                    nn.init.xavier_uniform_(parameter, gain=init_gain)

    def forward(self, input, hx, ts):
        batch_size = input.size(0)
        ts = ts.reshape(batch_size, 1)
        features = self.backbone(torch.cat([input, hx], dim=1))

        if self._minimal:
            ff1 = self.ff1(features)
            return (
                -self.A
                * torch.exp(-ts * (torch.abs(self.w_tau) + torch.abs(ff1)))
                * ff1
                + self.A
            )

        ff1 = self.tanh(self.ff1(features))
        ff2 = self.tanh(self.ff2(features))
        t_a = self.time_a(features)
        t_b = self.time_b(features)
        t_interp = self.sigmoid(t_a * ts + t_b)

        if self._no_gate:
            return ff1 + t_interp * ff2
        return ff1 * (1.0 - t_interp) + t_interp * ff2


class Cfc(nn.Module):
    def __init__(
        self,
        in_features=26,
        hidden_size=32,
        out_feature=4,
        hparams=None,
        return_sequences=False,
    ):
        super().__init__()

        if in_features != 26 or out_feature != 4:
            raise ValueError("This configuration expects 26 inputs and 4 outputs.")

        if hparams is None:
            hparams = {
                "backbone_activation": "silu",
                "backbone_units": 32,
                "backbone_layers": 2,
                "backbone_dr": 0.1,
                "init": 1.0,
            }

        self.in_features = in_features
        self.hidden_size = hidden_size
        self.out_feature = out_feature
        self.return_sequences = return_sequences

        self.rnn_cell = CfcCell(in_features, hidden_size, hparams)
        self.fc = nn.Linear(hidden_size, out_feature)

    def forward(self, x, timespans=None):
        batch_size = x.size(0)
        seq_len = x.size(1)

        if x.ndim != 3 or x.size(2) != self.in_features:
            raise ValueError(
                f"Expected x shaped (batch, sequence, {self.in_features}), "
                f"got {tuple(x.shape)}."
            )

        if timespans is None:
            timespans = x.new_full((batch_size, seq_len), FRAME_SECONDS)
        elif timespans.ndim == 3 and timespans.size(-1) == 1:
            timespans = timespans.squeeze(-1)

        if timespans.shape != (batch_size, seq_len):
            raise ValueError(
                f"Expected timespans shaped {(batch_size, seq_len)}, "
                f"got {tuple(timespans.shape)}."
            )

        h_state = x.new_zeros((batch_size, self.hidden_size))
        output_sequence = []

        for t in range(seq_len):
            inputs = x[:, t]
            ts = timespans[:, t]
            h_state = self.rnn_cell(inputs, h_state, ts)

            if self.return_sequences:
                output_sequence.append(self.fc(h_state))

        if self.return_sequences:
            return torch.stack(output_sequence, dim=1)

        return self.fc(h_state)



"""
CfC Model 
"""
class CfcModel(Model):
    """Trainable CfC model implementing the project Model interface."""

    def __init__(self, hidden_size: int = 32, hparams: dict | None = None) -> None:
        super().__init__()
        if hparams is None:
            hparams = {
                "backbone_activation": "silu",
                "backbone_units": 32,
                "backbone_layers": 2,
                "backbone_dr": 0.1,
                "init": 1.0,
            }

        self.cfc = Cfc(
            in_features=INPUT_SIZE,
            hidden_size=hidden_size,
            out_feature=OUTPUT_SIZE,
            hparams=hparams,
        )
        self.register_buffer("feature_mean", torch.zeros(len(COLUMNS)))
        self.register_buffer("feature_std", torch.ones(len(COLUMNS)))
        self.register_buffer("stats_ready", torch.tensor(False))

    def fit(self, train: list[Recording]) -> None:
        """Fit normalization statistics from training recordings."""
        if not train:
            raise ValueError("Cannot fit on an empty training set.")

        frames = np.concatenate([self._raw(rec) for rec in train], axis=0)
        mean = frames.mean(axis=0).astype(np.float32)
        std = np.maximum(frames.std(axis=0), MIN_STD).astype(np.float32)

        self.feature_mean.copy_(
            torch.as_tensor(mean, device=self.feature_mean.device)
        )
        self.feature_std.copy_(
            torch.as_tensor(std, device=self.feature_std.device)
        )
        self.stats_ready.fill_(True)

    def forward(self, windows: Tensor) -> Tensor:
        timespans = windows.new_full(
            (windows.shape[0], HISTORY),
            FRAME_SECONDS,
        )
        return self.cfc(windows, timespans)

    def loss(self, batch: list[Recording]) -> Tensor:
        """P1 loss: predicted change versus target minus last observed position."""
        if not batch:
            raise ValueError("Cannot calculate loss for an empty batch.")

        mean, std = self._normalization()
        windows = []
        targets = []

        for index, rec in enumerate(batch):
            raw = self._raw(rec)
            first_t = max(TEST_GAPS)
            stop_t = len(rec.pos) - HORIZON
            if stop_t <= first_t:
                raise ValueError(f"{rec.task}: recording is too short.")

            if self.training:
                t = int(torch.randint(first_t, stop_t, ()).item())
                gap = int(torch.randint(MAX_TRAIN_GAP + 1, ()).item())
            else:
                t = first_t + (stop_t - first_t - 1) // 2
                gap = round(index * MAX_TRAIN_GAP / max(len(batch) - 1, 1))

            windows.append(self._make_window(raw, t, gap, mean, std))
            targets.append(rec.pos[t + HORIZON] - rec.pos[t - gap])

        device = self.feature_mean.device
        x = torch.as_tensor(np.stack(windows), dtype=torch.float32, device=device)
        target = torch.as_tensor(np.stack(targets), dtype=torch.float32, device=device)
        return F.mse_loss(self(x), target)

    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        """Predict positions at t + HORIZON from readings up to t - gap."""
        raw = self._raw(rec)
        t = np.asarray(t, dtype=np.int64).reshape(-1)

        if gap < 0 or np.any(t < gap) or np.any(t + HORIZON >= len(rec.pos)):
            raise ValueError("Requested frames or dropout gap are out of range.")
        if t.size == 0:
            return np.empty((0, OUTPUT_SIZE), dtype=np.float32)

        mean, std = self._normalization()
        windows = np.stack(
            [self._make_window(raw, int(frame), gap, mean, std) for frame in t]
        )
        device = self.feature_mean.device
        x = torch.as_tensor(windows, dtype=torch.float32, device=device)
        last_pos = torch.as_tensor(
            rec.pos[t - gap], dtype=torch.float32, device=device
        )

        was_training = self.training
        try:
            self.eval()
            with torch.no_grad():
                return (last_pos + self(x)).cpu().numpy()
        finally:
            self.train(was_training)

    def _normalization(self) -> tuple[np.ndarray, np.ndarray]:
        if not bool(self.stats_ready.item()):
            raise RuntimeError("Call model.fit(train_recordings) first.")
        return (
            self.feature_mean.detach().cpu().numpy(),
            self.feature_std.detach().cpu().numpy(),
        )

    @staticmethod
    def _raw(rec: Recording) -> np.ndarray:
        if rec.raw is None:
            raise ValueError(
                f"{rec.task}: raw channels are missing; use load_omx_full()."
            )
        if rec.raw.ndim != 2 or rec.raw.shape[1] != len(COLUMNS):
            raise ValueError(f"{rec.task}: unexpected raw channel shape {rec.raw.shape}.")
        return rec.raw

    @staticmethod
    def _make_window(
        raw: np.ndarray,
        t: int,
        gap: int,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> np.ndarray:
        """Build a window in the same feature layout as data.dataset.Windows."""
        if not 0 <= gap < HISTORY:
            raise ValueError(f"gap must be between 0 and {HISTORY - 1}.")

        window = np.zeros((HISTORY, INPUT_SIZE), dtype=np.float32)

        first_frame = t - HISTORY + 1
        source_start = max(first_frame, 0)
        destination_start = source_start - first_frame
        available = raw[source_start : t + 1]
        scaled = np.clip((available - mean) / std, -10, 10)
        window[
            destination_start : destination_start + len(available), : len(COLUMNS)
        ] = scaled

        last_reading = HISTORY - 1 - gap
        window[last_reading + 1 :, SENSORS] = window[last_reading, SENSORS]
        window[last_reading + 1 :, 20] = (
            np.arange(1, gap + 1, dtype=np.float32) * FRAME_SECONDS
        )

        first_valid_row = max(0, HISTORY - 1 - t)
        window[first_valid_row : last_reading + 1, 21] = 1.0
        window[last_reading + 1 :, 22:] = (
            window[last_reading + 1 :, CMD] - window[last_reading, CMD]
        )
        return window