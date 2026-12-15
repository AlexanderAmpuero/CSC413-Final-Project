"""Interface every predictor implements."""
from abc import ABC, abstractmethod

import numpy as np
from torch import Tensor, nn

from data.dataset import Recording # Attribute only


class Model(nn.Module, ABC):
    @abstractmethod
    def fit(self, train: list[Recording]) -> None:
        """Set whatever is computed from the training recordings without gradient descent."""

    @abstractmethod
    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        """Positions at frames t + HORIZON, (len(t), joints). last_seen[:, j] is the frame of joint j's newest reading."""

    def loss(self, batch: list[Recording]) -> Tensor:
        """Training loss on a batch. Models with trainable parameters override this."""
        raise NotImplementedError(f"{type(self).__name__} has no trainable parameters")
