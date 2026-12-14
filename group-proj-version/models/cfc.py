"""
Source:  https://github.com/raminmh/CfC/blob/main/torch_cfc.py
"""

import torch
from torch import Tensor, nn

from data.dataset import FRAME_SECONDS
from models.window_model import WindowModel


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


class CfcModel(WindowModel):
    """The CfC network at any prior level; windows, loss and predict come from WindowModel."""

    def __init__(self, prior: str = "P1", hidden_size: int = 32, hparams: dict | None = None) -> None:
        super().__init__(prior)
        self.cfc = Cfc(self.inputs, hidden_size, self.joints, hparams)

    def forward(self, x: Tensor) -> Tensor:
        return self.cfc(x)
