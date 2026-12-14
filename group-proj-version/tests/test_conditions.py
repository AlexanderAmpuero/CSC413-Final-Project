"""Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest

from data.dataset import AGE_CONDITIONS, FPS, SERVOS, TEST_CONDITIONS, TRAIN_CAP_MS, TRAIN_CONDITIONS, draw_last_seen


@pytest.mark.parametrize("condition", TEST_CONDITIONS + TRAIN_CONDITIONS + AGE_CONDITIONS)
def test_no_reading_from_the_future(condition: str) -> None:
    last_seen = draw_last_seen(900, condition, np.random.default_rng(0))
    t = np.arange(900)[:, None]
    assert last_seen.shape == (900, SERVOS) and (last_seen <= t).all() and (last_seen >= 0).all()
    assert (np.diff(last_seen, axis=0) >= 0).all()


def test_fixed_conditions() -> None:
    t = np.arange(500)
    assert (draw_last_seen(500, "full", np.random.default_rng(0)) == t[:, None]).all()
    assert (draw_last_seen(500, "gap48", np.random.default_rng(0))[48:] == (t[48:] - 48)[:, None]).all()
    assert (draw_last_seen(500, "late50", np.random.default_rng(0))[3:] == (t[3:] - 3)[:, None]).all()


def test_training_delays_stay_under_the_cap() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        last_seen = draw_last_seen(2000, "nettrain", rng)[:, 0]
        newest_arrived = np.maximum.accumulate(last_seen)
        assert newest_arrived[-1] > 0
    delayed = draw_last_seen(2000, "net800", np.random.default_rng(1))[:, 0]
    assert np.median(np.arange(2000)[200:] - delayed[200:]) >= 800 / 1000 * FPS
    capped = draw_last_seen(4000, "nettrain", np.random.default_rng(2))[:, 0]
    jumps = np.flatnonzero(np.diff(capped) > 0) + 1  # frames where a new reading arrives
    assert (jumps - capped[jumps] <= np.ceil(TRAIN_CAP_MS / 1000 * FPS)).all()


def test_draws_repeat_with_the_seed() -> None:
    for c in ("drop50", "burst800", "perjoint50", "net2600"):
        assert np.array_equal(draw_last_seen(700, c, np.random.default_rng(7)), draw_last_seen(700, c, np.random.default_rng(7)))
    per_joint = draw_last_seen(700, "perjoint50", np.random.default_rng(7))
    assert not (per_joint == per_joint[:, :1]).all()
