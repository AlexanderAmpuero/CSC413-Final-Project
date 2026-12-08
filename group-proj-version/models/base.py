"""Interface every predictor implements."""
from abc import ABC, abstractmethod

import numpy as np
from torch import Tensor, nn

from data.recordings import Recording


class Model(nn.Module, ABC):
    @abstractmethod
    def fit(self, train: list[Recording]) -> None:
        """Set whatever is computed from the training recordings without gradient descent."""

    @abstractmethod
    def predict(self, rec: Recording, t: np.ndarray, gap: int) -> np.ndarray:
        """Positions at frames t + HORIZON, (len(t), joints), from readings up to t - gap and commands up to t."""

    def loss(self, batch: list[Recording]) -> Tensor:
        """Training loss on a batch. Models with trainable parameters override this."""
        raise NotImplementedError(f"{type(self).__name__} has no trainable parameters")
