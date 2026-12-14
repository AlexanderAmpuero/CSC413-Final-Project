"""Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest
import torch

from data.dataset import HORIZON, Recording
from models.baselines import Smith
from evaluation.evaluate import eval_frames
from models.stale_innovation import CommandAnchor, LinearAnchor, StaleInnovation
from models.train import train_model
from tests.test_models import fake_recording, last_seen_with_gap


@pytest.fixture(scope="module")
def recs() -> list[Recording]:
    return [fake_recording(s) for s in range(6)]


@pytest.fixture(scope="module")
def model(recs: list[Recording]) -> StaleInnovation:
    torch.manual_seed(0)
    model = StaleInnovation(joints=4, servos=4, max_age=100)
    model.fit(recs)
    return model.eval()


def test_fit(model: StaleInnovation, recs: list[Recording]) -> None:
    assert model.lag.tolist() == [7, 7, 7, 7]
    assert sum(p.numel() for p in StaleInnovation().parameters()) == 87_364
    assert set(model.state_dict()) >= {"lag", "cmd_mean", "cmd_std", "error_std", "gain"}


def test_anchor_uses_no_command_after_t(model: StaleInnovation, recs: list[Recording]) -> None:
    rec, t = recs[0], 200
    cmd = rec.cmd.copy()
    cmd[t + 1 :] += 1.0
    before, after = model.anchor(rec), model.anchor(Recording(rec.task, rec.split, rec.pos, cmd, cmd))
    assert np.allclose(before[: t + HORIZON + 1], after[: t + HORIZON + 1], atol=1e-6)
    assert not np.allclose(before[t + HORIZON + 1 :], after[t + HORIZON + 1 :], atol=1e-6)


def test_anchor_reads_no_position(model: StaleInnovation, recs: list[Recording]) -> None:
    rec = recs[0]
    moved = Recording(rec.task, rec.split, rec.pos + 1.0, rec.cmd, rec.cmd_all)
    assert np.array_equal(model.anchor(rec), model.anchor(moved))


def test_anchor_is_the_same_in_train_mode(model: StaleInnovation, recs: list[Recording]) -> None:
    # dropout would make each call different
    model.train()
    first = model.anchor(recs[0])
    assert np.array_equal(first, model.anchor(recs[0]))
    assert model.training
    model.eval()


def test_loss_ignores_padding(model: StaleInnovation, recs: list[Recording]) -> None:
    short = Recording("short", "train", recs[1].pos[:150], recs[1].cmd[:150], recs[1].cmd_all[:150])
    with torch.no_grad():
        alone, padded = model.loss([short]), model.loss([short, short, recs[0]])
        both = (model.loss([short]) * 2 * (150 - 20 - HORIZON) + model.loss([recs[0]]) * (400 - 20 - HORIZON)) / (2 * 124 + 374)
    assert torch.isclose(padded, both, rtol=1e-4) and not torch.isclose(alone, padded)


def test_gain_recovers_a_known_decay() -> None:
    rng = np.random.default_rng(0)
    eta = np.zeros((200_000, 1))
    noise = rng.normal(size=eta.shape)
    for k in range(1, len(eta)):
        eta[k] = 0.95 * eta[k - 1] + noise[k]
    model = StaleInnovation(joints=1, servos=1, max_age=30)
    raw = model.fit_gain([Recording("fake", "train", eta, 0 * eta, 0 * eta)], [0 * eta])
    assert np.allclose(model.gain[[0, 1, 10, 30], 0].numpy(), 0.95 ** np.array([0, 1, 10, 30]), atol=0.02)
    assert model.gain.min() >= 0 and model.gain.max() <= 1 and raw.shape == (31, 1)


def test_predict_special_cases(model: StaleInnovation, recs: list[Recording]) -> None:
    rec = recs[0]
    t, m = eval_frames(rec), model.anchor(rec)
    last_seen = last_seen_with_gap(t, 48)
    open_loop, unit = model.with_gain(0.0).predict(rec, t, last_seen), model.with_gain(1.0).predict(rec, t, last_seen)
    assert np.array_equal(open_loop, m[t + HORIZON])
    assert np.allclose(unit, m[t + HORIZON] + rec.pos[t - 48] - m[t - 48])
    half = model.with_gain(0.5).predict(rec, t, last_seen)
    assert np.allclose(half, (open_loop + unit) / 2)
    # with a silent network, unit gain is the classical Smith predictor
    silent = model.with_gain(1.0)
    torch.nn.init.zeros_(silent.out.weight), torch.nn.init.zeros_(silent.out.bias)
    smith = Smith()
    smith.fit(recs)
    assert np.allclose(silent.predict(rec, t, last_seen), smith.predict(rec, t, last_seen))


def test_gain_is_read_at_each_joints_age(model: StaleInnovation, recs: list[Recording]) -> None:
    rec, t = recs[0], eval_frames(recs[0])
    last_seen = last_seen_with_gap(t, 0) - np.array([0, 10, 40, 90])
    p = model.predict(rec, t, last_seen)
    for j, k in enumerate([0, 10, 40, 90]):
        assert np.allclose(p[:, j], model.predict(rec, t, last_seen_with_gap(t, k))[:, j])


def test_training_reduces_the_loss(recs: list[Recording]) -> None:
    torch.manual_seed(0)
    model = StaleInnovation(joints=4, servos=4, hidden=16)
    model.fit(recs)
    history = train_model(model, recs[:4], recs[4:], batch_size=2, num_epochs=10, val_every=5)
    assert history["train_loss"][-1] < history["train_loss"][0] and len(history["checkpoints"]) == 2


@pytest.mark.parametrize("name", ["omx", "omx_variant", "omx_repetition", "so101", "so101_payload", "so101_repetition"])
def test_every_split_groups_its_training_recordings(name: str) -> None:
    from data.dataset import DATASETS, GROUPS, family

    dataset = DATASETS[name]
    for key in dataset.splits.values():
        train, val, test = dataset.load(key)
        recs = train + val
        group = dataset.groups(recs, key)
        assert set(group) == set(range(GROUPS))
        if not name.endswith("repetition"):
            assert not {r.task for r in recs} & {r.task for r in test}
        if name == "omx":  # no motion family on both sides of the split
            assert not {family(r.task) for r in recs} & {family(r.task) for r in test}
        if name == "so101":
            assert len({r.task.rsplit("_", 1)[0] for r in test}) == 1
        if name == "omx_variant":  # every held-out variant has a sibling in training, and so does each group
            assert {family(r.task) for r in test} <= {family(r.task) for r in recs}
            for k in range(GROUPS):
                held = {r.task for r, g in zip(recs, group) if g == k}
                kept = {r.task for r, g in zip(recs, group) if g != k}
                assert {family(t) for t in held} <= {family(t) for t in kept}
        if name.endswith("repetition"):  # every task on both sides, every task in every group
            assert {r.split for r in test} == {"test"} and {r.task for r in test} == {r.task for r in recs}
            assert all({g for r, g in zip(recs, group) if r.task == t} == set(range(GROUPS)) for t in {r.task for r in recs})


@pytest.mark.parametrize("fold", range(4))
def test_variant_folds_hold_out_only_variants_with_siblings(fold: int) -> None:
    from data.dataset import family, load_omx_variants, variant_folds

    train, val, test = load_omx_variants(fold)
    folds = variant_folds()
    assert {r.task for r in test} == {t for t, k in folds.items() if k == fold}
    assert sorted(folds.values()).count(fold) >= 6 and len(folds) == 25


def test_command_anchor_with_unit_gain_is_smith(recs: list[Recording]) -> None:
    smith, command = Smith(), CommandAnchor()
    smith.fit(recs)
    command.fit(recs)
    rec, t = recs[0], eval_frames(recs[0])
    last_seen = last_seen_with_gap(t, 24) - np.array([0, 3, 10, 50])
    assert np.allclose(command.predict(rec, t, last_seen), smith.predict(rec, t, last_seen))


def test_linear_anchor_fits_the_tracking_error(recs: list[Recording]) -> None:
    command, linear = CommandAnchor(), LinearAnchor(ridge=1e-3)
    command.fit(recs)
    linear.fit(recs)
    mse = lambda m: np.mean(np.concatenate([(r.pos - m.anchor(r))[LinearAnchor.SKIP :] ** 2 for r in recs]))
    assert mse(linear) <= mse(command)
    assert np.array_equal(linear.anchor(recs[0]), linear.anchor(Recording("x", "train", recs[0].pos + 1, recs[0].cmd, recs[0].cmd)))
