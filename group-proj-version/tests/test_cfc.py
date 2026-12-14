"""Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest
import torch

from data.dataset import CMD, COLUMNS, HORIZON, POS, SENSORS, Windows, normalization
from data.recordings import ALL_CMD, Recording
from evaluation.evaluate import eval_frames
from models.cfc import CfcModel
from models.train import train_model


def fake_omx(seed: int, frames: int = 300) -> Recording:
    raw = np.cumsum(np.random.default_rng(seed).normal(0, 0.01, (frames, len(COLUMNS))), axis=0)
    return Recording(f"fake{seed}", "train", raw[:, POS], raw[:, CMD], raw[:, ALL_CMD], raw)


@pytest.fixture(scope="module")
def model() -> CfcModel:
    torch.manual_seed(0)
    recs = [fake_omx(s) for s in range(4)]
    model = CfcModel()
    model.fit(recs)
    history = train_model(model, recs, recs, batch_size=2, num_epochs=2, val_every=1, device=torch.device("cpu"))
    assert np.isfinite(history["train_loss"]).all() and np.isfinite(list(history["val_loss"].values())).all()
    return model


def test_fit_matches_load_fold_normalization(model):
    mean, std = normalization([fake_omx(s).raw for s in range(4)])
    np.testing.assert_allclose(model.feature_mean.numpy(), mean, rtol=1e-6)
    np.testing.assert_allclose(model.feature_std.numpy(), std, rtol=1e-6)


def last_seen_with_gap(t, frames):
    return np.repeat((np.asarray(t) - frames)[:, None], 4, axis=1)


def test_predict_shape(model):
    rec = fake_omx(9)
    t = eval_frames(rec, 24)
    assert model.predict(rec, t, last_seen_with_gap(t, 24)).shape == (len(t), 4)


def test_predict_ignores_sensors_inside_gap(model):
    rec, gap, t = fake_omx(9), 24, np.array([150])
    before = model.predict(rec, t, last_seen_with_gap(t, gap))
    rec.raw[t[0] - gap + 1 : t[0] + HORIZON + 1, SENSORS] += 5.0
    np.testing.assert_allclose(model.predict(rec, t, last_seen_with_gap(t, gap)), before, atol=1e-6)


def test_window_input_matches_windows(model):
    rec, gap, t = fake_omx(9), 24, 150
    windows = Windows([rec.raw], model.feature_mean.numpy(), model.feature_std.numpy(), gap)
    x, *_ = windows[windows.index.index((0, t))]
    seen = []
    model.cfc.forward = lambda x, timespans=None: seen.append(x) or torch.zeros(len(x), 4)
    model.predict(rec, np.array([t]), last_seen_with_gap([t], gap))
    del model.cfc.forward
    np.testing.assert_allclose(seen[0][0].numpy(), x, atol=1e-5)
