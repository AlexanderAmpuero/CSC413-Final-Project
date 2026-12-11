"""Whole recordings of both arms, split by the folds of data/dataset.py."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.dataset import CMD, COLUMNS, DATA, FOLDS, POS, load_csv

ALL_CMD = slice(COLUMNS.index("goal_pos1"), len(COLUMNS))
SO101 = Path(__file__).parent / "raw_data" / "so101"
SO101_PAYLOADS = ("empty", "200g", "300g", "400g", "500g")
SO101_JOINTS = 5

Split = tuple[list["Recording"], list["Recording"], list["Recording"]]


@dataclass
class Recording:
    task: str
    split: str  # "train", "validation" or "test", as labelled in the dataset
    pos: np.ndarray  # (frames, joints) measured, gripper excluded
    cmd: np.ndarray  # (frames, joints) commanded
    cmd_all: np.ndarray  # (frames, servos) commanded, gripper included
    raw: np.ndarray | None = None  # (frames, len(COLUMNS)); original CSV channels


def family(task: str) -> str:
    """The entry of dataset.FOLDS that the task name starts with, e.g. "pick_place"."""
    for fold in FOLDS:
        for prefix in fold:
            if task.startswith(prefix):
                return prefix
    raise ValueError(task)


def _split(recordings: list[tuple[Recording, bool]]) -> Split:
    train, val, test = [], [], []
    for rec, held_out in recordings:
        (test if held_out else val if rec.split == "validation" else train).append(rec)
    return train, val, test


def load_omx(fold: int) -> Split:
    """(train, val, test) for OpenManipulator-X; the same files as dataset.load_fold(fold)."""
    out = []
    for path in sorted(DATA.glob("*/*/*/*.csv")):
        task, split = path.parts[-3:-1]
        x = load_csv(path)
        out.append((Recording(task, split, x[:, POS], x[:, CMD], x[:, ALL_CMD]), task.startswith(FOLDS[fold])))
    return _split(out)
        
def load_omx_full(fold: int) -> Split:
    """(train, val, test) for OpenManipulator-X, retaining all original CSV channels."""
    out = []
    for path in sorted(DATA.glob("*/*/*/*.csv")):
        task, split = path.parts[-3:-1]
        x = load_csv(path)
        rec = Recording(
            task,
            split,
            x[:, POS],
            x[:, CMD],
            x[:, ALL_CMD],
            raw=x,
        )
        out.append((rec, task.startswith(FOLDS[fold])))
    return _split(out)

def load_so101(held_out: str) -> Split:
    """(train, val, test) for SO-101 with one payload held out. Position units are unchecked."""
    assert held_out in SO101_PAYLOADS, held_out
    n = SO101_JOINTS
    columns = [f"pos{j}" for j in range(1, n + 1)] + [f"goal_pos{j}" for j in range(1, n + 2)]
    out = []
    for path in sorted(SO101.glob("*/*/*/*.csv")):
        motion, payload, split = path.parts[-4:-1]
        with open(path) as f:
            header = f.readline().strip().split(",")
            x = np.loadtxt(f, delimiter=",", usecols=[header.index(c) for c in columns])
        out.append((Recording(f"{motion}_{payload}", split, x[:, :n], x[:, n : 2 * n], x[:, n:]), payload == held_out))
    return _split(out)
