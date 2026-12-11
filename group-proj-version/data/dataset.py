"""
OpenManipulator-X data: predict joints 1-4 about 100 ms ahead while sensor readings are missing.

train, val, test = load_fold(0) # test[48] is the test set with 48-frame dropouts
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATA = Path(__file__).parent / "raw_data" / "open-mani-x"

HISTORY = 120 # input frames amounting to 2 seconds of history
HORIZON = 6 # predict this many frames ahead (about 100 ms)
FRAME_SECONDS = 0.017
MAX_TRAIN_GAP = 24 # longest dropout seen in training (about 400 ms)
TEST_GAPS = (0, 24, 48, 72) # 48 and 72 are longer than anything in training—may change it. 0 for sanity check

# 15 sensor channels (lost during a dropout), then 5 commands are always available
COLUMNS = [f"{name}{j}" for name in ("pos", "vel", "current", "goal_pos") for j in range(1, 6)]
SENSORS = slice(0, 15)
POS = slice(0, 4) # joints 1-4; joint 5 is the gripper
CMD = slice(15, 19)
MIN_STD = np.repeat([0.05, 0.1, 10, 0.05], 5) # from the NeuralActuator code

# NOTE: Updated from proposal—folds are grouped by MOTION, not by task name.
# Many tasks are the same motion with a different payload (e.g. pick_place_object_200g and _400g).
# If one is in training and the other in test, the test motion is not really unseen.
# So similar motions always share a fold. Each entry matches every task starting with that name.
FOLDS = [
    ("pick_place",),
    ("go_up",),
    ("force_y", "force_z", "joint_sweep_motor15"),
    ("force_x", "backward_forward"),
    ("circular", "joint_sweep_motor11", "joint_sweep_motor12", "joint_sweep_motor13", "joint_sweep_motor14"),
]


def load_csv(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
        return np.loadtxt(f, delimiter=",", usecols=[header.index(c) for c in COLUMNS])


def load_fold(fold):
    """Test on the fold's tasks. Train on the rest, keeping one recording per task for validation."""
    train, val, test = [], [], []
    for path in sorted(DATA.glob("*/*/*/*.csv")): # group/task/split/recording.csv
        task, split = path.parts[-3:-1]
        if task.startswith(FOLDS[fold]):
            test.append(load_csv(path))
        elif split == "validation":
            val.append(load_csv(path))
        else:
            train.append(load_csv(path))

    mean, std = normalization(train)
    return (
        Windows(train, mean, std, "random"),
        Windows(val, mean, std, "cycle"),
        {gap: Windows(test, mean, std, gap) for gap in TEST_GAPS},
    )


def normalization(recordings):
    """Mean and std per channel over all frames of the training recordings."""
    frames = np.concatenate(recordings)
    return frames.mean(0), np.maximum(frames.std(0), MIN_STD)


def scale(recording, mean, std):
    """Scaled channels with HISTORY - 1 zero rows in front, so the window ending at frame t starts at row t."""
    padding = np.zeros((HISTORY - 1, len(COLUMNS)))
    return np.concatenate([padding, np.clip((recording - mean) / std, -10, 10)])


def make_window(scaled, t, gap):
    """The (HISTORY, 26) input ending at frame t whose last `gap` frames have no sensor readings."""
    x = np.zeros((HISTORY, 26), dtype=np.float32)
    x[:, :20] = scaled[t : t + HISTORY] # ends at frame t because of the padding
    last = HISTORY - 1 - gap # row of the last reading received
    x[last + 1 :, SENSORS] = x[last, SENSORS] # sensors freeze, commands keep updating
    x[last + 1 :, 20] = np.arange(1, gap + 1) * FRAME_SECONDS
    x[max(0, HISTORY - 1 - t) : last + 1, 21] = 1
    x[last + 1 :, 22:] = x[last + 1 :, CMD] - x[last, CMD]
    return x


class Windows(Dataset):
    """One item per frame t. The last `gap` frames of the window, up to t, have no sensor readings.

    gap: a fixed length, "random" (0-24, new each time) or "cycle" (0-24, same every epoch).

    Each item is (x, last_pos, dead_reckoning, target). Positions are in radians.
    x has 26 columns: 20 channels, reading age, reading received (0/1), command change (4).
        P0: x[:, :22], predict target - last_pos
        P1: x,         predict target - last_pos
        P2: x,         predict target - dead_reckoning
    """

    def __init__(self, recordings, mean, std, gap):
        self.recordings = recordings
        self.gap = gap
        # Zeros in front stand in for history from before the recording started.
        self.scaled = [scale(r, mean, std) for r in recordings]
        # Start late enough for the longest dropout, so every gap length is tested on the same frames.
        self.index = [(i, t) for i, r in enumerate(recordings) for t in range(max(TEST_GAPS), len(r) - HORIZON)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        i, t = self.index[n]
        gap = self.gap
        if gap == "random":
            gap = int(torch.randint(MAX_TRAIN_GAP + 1, ()))
        elif gap == "cycle":
            gap = n % (MAX_TRAIN_GAP + 1)

        x = make_window(self.scaled[i], t, gap)
        raw = self.recordings[i]
        last_pos = raw[t - gap, POS]
        dead_reckoning = last_pos + raw[t, CMD] - raw[t - gap, CMD]
        target = raw[t + HORIZON, POS]
        return x, last_pos.astype(np.float32), dead_reckoning.astype(np.float32), target.astype(np.float32)
