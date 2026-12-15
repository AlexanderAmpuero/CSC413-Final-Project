"""GRU at any prior level, the discrete-time cell to compare against CfC.

Hidden size 37 and 1 layer, so it has about as many parameters as our CfC (about 7.3k).
Everything else comes from WindowModel, so only the cell differs.
"""
from torch import Tensor, nn

from models.window_model import WindowModel


class GruModel(WindowModel):
    def __init__(self, prior: str = "P1", hidden_size: int = 37, layers: int = 1) -> None:
        super().__init__(prior)
        self.gru = nn.GRU(self.inputs, hidden_size, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden_size, self.joints)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.gru(x)[0][:, -1]) # hidden state after the last frame of the window
