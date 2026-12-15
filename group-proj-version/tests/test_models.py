"""Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest
import torch
from torch import Tensor, nn

from data.dataset import HORIZON, Recording
from models.base import Model
from models.baselines import DeadReckoning, Hold, Smith, lagged_command
from evaluation.evaluate import eval_frames, evaluate, rmse
from models.train import train_model


def fake_recording(seed: int, frames: int = 400, joints: int = 4, lag: int = 7) -> Recording:
    """Each joint trails a random-walk command by `lag` frames, plus a slowly drifting error."""
    rng = np.random.default_rng(seed)
    cmd = np.cumsum(rng.normal(0, 0.01, (frames, joints)), axis=0)
    drift = np.zeros((frames, joints))
    for k in range(1, frames):
        drift[k] = 0.98 * drift[k - 1] + rng.normal(0, 0.002, joints)
    return Recording(f"fake{seed % 2}", "train", cmd[np.maximum(np.arange(frames) - lag, 0)] + drift, cmd, cmd)


@pytest.fixture(scope="module")
def recs() -> list[Recording]:
    return [fake_recording(s) for s in range(6)]


class Offset(Model):
    """Hold plus one learned offset per joint."""

    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(4))

    def fit(self, train: list[Recording]) -> None:
        pass

    def loss(self, batch: list[Recording]) -> Tensor:
        target = torch.cat([torch.from_numpy(r.pos[HORIZON:] - r.pos[:-HORIZON]) for r in batch])
        return ((self.offset - target.to(self.offset.device)) ** 2).mean()

    def predict(self, rec: Recording, t: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
        return rec.pos[last_seen[:, 0]] + self.offset.detach().cpu().numpy()


def test_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        Model()
    with pytest.raises(NotImplementedError):
        Hold().loss([])


def last_seen_with_gap(t: np.ndarray, frames: int, joints: int = 4) -> np.ndarray:
    return np.repeat((t - frames)[:, None], joints, axis=1)


def test_smith_recovers_the_lag(recs: list[Recording]) -> None:
    smith = Smith()
    smith.fit(recs)
    assert smith.lag.tolist() == [7, 7, 7, 7]
    t = eval_frames(recs[0])
    c = lagged_command(recs[0], [7] * 4)
    assert np.allclose(smith.predict(recs[0], t, last_seen_with_gap(t, 0)), recs[0].pos[t] + c[t + HORIZON] - c[t])
    assert np.allclose(DeadReckoning().predict(recs[0], t, last_seen_with_gap(t, 0)), recs[0].pos[t])
    assert np.allclose(Hold().predict(recs[0], t, last_seen_with_gap(t, 24)), recs[0].pos[t - 24])


def test_baselines_read_each_joint_at_its_own_frame(recs: list[Recording]) -> None:
    rec, t = recs[0], eval_frames(recs[0])
    last_seen = last_seen_with_gap(t, 0) - np.array([0, 3, 10, 50])
    smith = Smith()
    smith.fit(recs)
    for model in (Hold(), DeadReckoning(), smith):
        p = model.predict(rec, t, last_seen)
        for j in range(4):
            assert np.allclose(p[:, j], model.predict(rec, t, last_seen_with_gap(t, t[0] - last_seen[0, j]))[:, j])


def test_evaluate(recs: list[Recording]) -> None:
    scores = evaluate(Hold(), recs, ["full", "gap24", "gap72"])
    assert set(scores["full"]) == {"fake0", "fake1"}
    assert sum(t["n"] for t in scores["gap72"].values()) == 6 * len(eval_frames(recs[0])) * 4
    assert rmse(scores, "full") < rmse(scores, "gap24") < rmse(scores, "gap72")
    # no gap ends with every reading on time; a fixed 24-frame lag ends a gap at every frame
    assert sum(t["n_end"] for t in scores["full"].values()) == 0
    assert all(t["n_end"] == t["n"] for t in scores["gap24"].values())


def test_train_model(recs: list[Recording]) -> None:
    torch.manual_seed(0)
    model = Offset()
    history = train_model(model, recs[:4], recs[4:], learning_rate=1e-3, batch_size=2, num_epochs=10, val_every=5)
    assert len(history["train_loss"]) == 10 and history["train_loss"][-1] < history["train_loss"][0]
    assert list(history["val_loss"]) == list(history["checkpoints"]) == [5, 10]
    assert torch.equal(history["checkpoints"][10]["offset"], model.offset.detach().cpu())
    assert not torch.equal(history["checkpoints"][5]["offset"], history["checkpoints"][10]["offset"])
