"""Run from group-proj-version/: python -m pytest tests"""
import numpy as np
import pytest

from data.dataset import (CMD, FOLDS, HISTORY, HORIZON, POS, SENSORS, SO101_PAYLOADS, TEST_GAPS, family, load_fold, load_omx,
                          load_so101)


def test_counts() -> None:
    recs = sum(load_omx(0), [])
    assert len(recs) == 310 and sum(len(r.pos) for r in recs) == 268_794
    assert all(r.pos.shape == r.cmd.shape == (len(r.pos), 4) for r in recs)
    assert all(r.cmd_all.shape == (len(r.pos), 5) and np.array_equal(r.cmd_all[:, :4], r.cmd) for r in recs)


def test_a_missing_data_folder_is_named(tmp_path, monkeypatch) -> None:
    from data import dataset
    monkeypatch.setattr(dataset, "DATA", tmp_path / "open-mani-x")
    with pytest.raises(FileNotFoundError, match="open-mani-x"):
        load_omx(0)


def test_no_motion_on_both_sides_of_a_fold() -> None:
    tested = []
    for fold in range(len(FOLDS)):
        train, val, test = load_omx(fold)
        assert {family(r.task) for r in test}.isdisjoint(family(r.task) for r in train + val)
        assert {r.split for r in val} == {"validation"}
        tested += sorted({r.task for r in test})
    assert len(tested) == len(set(tested)) == 31


def test_same_files_as_window_dataset() -> None:
    for recs, windows in zip(load_omx(0), load_fold(0)):
        windows = windows[0] if isinstance(windows, dict) else windows
        assert len(recs) == len(windows.recordings)
        for rec, raw in zip(recs, windows.recordings):
            assert np.array_equal(rec.pos, raw[:, POS]) and np.array_equal(rec.cmd, raw[:, CMD])


@pytest.mark.parametrize("gap", TEST_GAPS)
def test_window_shows_no_reading_from_inside_the_gap(gap: int) -> None:
    windows = load_fold(0)[2][gap]
    n = len(windows) // 2
    i, t = windows.index[n]
    x, last_pos, dead_reckoning, target = windows[n]
    original = windows.scaled[i].copy()
    windows.scaled[i][HISTORY + t - gap :, SENSORS] += 5.0  # frame t is row HISTORY - 1 + t
    changed = windows[n][0]
    windows.scaled[i] = original
    raw = windows.recordings[i]
    assert np.array_equal(x, changed)
    assert np.allclose(last_pos, raw[t - gap, POS]) and np.allclose(target, raw[t + HORIZON, POS])
    if gap == 0:
        assert np.allclose(last_pos, dead_reckoning)


def test_so101_leaves_one_payload_out() -> None:
    for payload in SO101_PAYLOADS:
        train, val, test = load_so101(payload)
        assert len(train) + len(val) + len(test) == 100 and len(test) == 20
        assert all(r.task.endswith(payload) for r in test)
        assert not any(r.task.endswith(payload) for r in train + val)
    assert train[0].pos.shape[1] == train[0].cmd.shape[1] == 5 and train[0].cmd_all.shape[1] == 6
