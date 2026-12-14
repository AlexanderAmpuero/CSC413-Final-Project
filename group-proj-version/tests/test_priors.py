"""Prior levels and WindowModel. Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest
import torch
from torch import Tensor, nn

from data.dataset import ALL_CMD, CMD, COLUMNS, HORIZON, POS, SENSORS, Recording, Windows
from evaluation.evaluate import eval_frames
from models.baselines import DeadReckoning, Hold
from models.priors import PRIORS
from models.train import train_model
from models.window_model import WindowModel
from tests.test_models import last_seen_with_gap


def fake_omx(seed: int, frames: int = 300) -> Recording:
    raw = np.cumsum(np.random.default_rng(seed).normal(0, 0.01, (frames, len(COLUMNS))), axis=0)
    return Recording(f"fake{seed}", "train", raw[:, POS], raw[:, CMD], raw[:, ALL_CMD], raw)


class Zero(WindowModel):
    """Always predicts no correction, and keeps every window it was given."""

    def __init__(self, prior: str) -> None:
        super().__init__(prior)
        self.seen = []

    def forward(self, x: Tensor) -> Tensor:
        self.seen.append(x)
        return x.new_zeros(len(x), self.joints)


class Last(WindowModel):
    """A linear layer on the last row of the window."""

    def __init__(self, prior: str) -> None:
        super().__init__(prior)
        self.out = nn.Linear(self.inputs, self.joints)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(x[:, -1])


@pytest.fixture(scope="module")
def recs() -> list[Recording]:
    return [fake_omx(s) for s in range(4)]


def test_window_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        WindowModel("P1")


@pytest.mark.parametrize("prior", PRIORS)
def test_network_sees_the_prior_columns_of_windows(prior: str, recs: list[Recording]) -> None:
    rec, gap, t = fake_omx(9), 24, 150
    model = Zero(prior)
    model.fit(recs)
    windows = Windows([rec.raw], model.feature_mean.numpy(), model.feature_std.numpy(), gap)
    x, *_ = windows[windows.index.index((0, t))]
    model.predict(rec, np.array([t]), last_seen_with_gap(np.array([t]), gap))
    seen = model.seen[0][0].numpy()
    assert seen.shape[1] == PRIORS[prior].inputs
    np.testing.assert_allclose(seen, x[:, : PRIORS[prior].inputs], atol=1e-5)


def test_p0_never_sees_the_command_change(recs: list[Recording]) -> None:
    model = Zero("P0")
    model.fit(recs)
    model.predict(fake_omx(9), np.array([150]), last_seen_with_gap(np.array([150]), 24))
    assert model.seen[0].shape[-1] == 22 # columns 22-25 hold the command change


@pytest.mark.parametrize("prior, baseline", [("P0", Hold()), ("P1", Hold()), ("P2", DeadReckoning())])
def test_zero_network_gives_the_anchor(prior: str, baseline, recs: list[Recording]) -> None:
    model = Zero(prior)
    model.fit(recs)
    rec = fake_omx(9)
    t = eval_frames(rec)
    for gap in (0, 24, 72):
        last_seen = last_seen_with_gap(t, gap)
        np.testing.assert_allclose(model.predict(rec, t, last_seen), baseline.predict(rec, t, last_seen))


@pytest.mark.parametrize("prior", PRIORS)
def test_trains_at_every_prior(prior: str, recs: list[Recording]) -> None:
    torch.manual_seed(0)
    model = Last(prior)
    model.fit(recs)
    history = train_model(model, recs, recs, batch_size=2, num_epochs=2, val_every=1, device=torch.device("cpu"))
    assert np.isfinite(history["train_loss"]).all() and np.isfinite(list(history["val_loss"].values())).all()

    rec, gap, t = fake_omx(9), 24, np.array([150])
    before = model.predict(rec, t, last_seen_with_gap(t, gap))
    rec.raw[t[0] - gap + 1 : t[0] + HORIZON + 1, SENSORS] += 5.0 # readings inside the gap must not matter
    rec.pos[t[0] - gap + 1 :] += 5.0
    np.testing.assert_allclose(model.predict(rec, t, last_seen_with_gap(t, gap)), before, atol=1e-6)