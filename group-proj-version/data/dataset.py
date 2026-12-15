"""
OpenManipulator-X and SO-101 data: predict joints 1-4

train, val, test = load_fold(0) # test[48] is the test set with 48-frame dropouts
train, val, test = load_split("omx", "fold0") # whole recordings instead of windows, other splits are in DATASETS
"""
import sys
from collections import Counter, defaultdict, namedtuple
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

DATA = Path(__file__).parent / "raw_data" / "open-mani-x"

HISTORY = 240
HORIZON = 6 # predict this many frames ahead (about 100 ms)
FRAME_SECONDS = 0.017
MAX_TRAIN_GAP = 24 # longest dropout seen in training (about 400 ms)
TEST_GAPS = (0, 24, 48, 72) # 48 and 72 are longer than anything in training, 0 is a sanity check

# 15 sensor channels (lost during a dropout), then 5 commands are always available
COLUMNS = [f"{name}{j}" for name in ("pos", "vel", "current", "goal_pos") for j in range(1, 6)]
SENSORS = slice(0, 15)
POS = slice(0, 4) # joints 1-4; joint 5 is the gripper
CMD = slice(15, 19)
MIN_STD = np.repeat([0.05, 0.1, 10, 0.05], 5) # from the NeuralActuator code, https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/NeuralActuator

FOLDS = [
    ("pick_place",),
    ("go_up",),
    ("force_y", "force_z", "joint_sweep_motor15"),
    ("force_x", "backward_forward"),
    ("circular", "joint_sweep_motor11", "joint_sweep_motor12", "joint_sweep_motor13", "joint_sweep_motor14"),
]


def recording_files(folder):
    # every recording of one robot, three folders down: <group>/<task>/<split>/000.csv, or <motion>/<payload>/<split>/000.csv on the SO-101
    paths = sorted(folder.glob("*/*/*/*.csv"))
    if not paths:
        raise FileNotFoundError(f"No recordings found in {folder}. The raw CSV files belong there, "
                                "three folders down, with train, validation and test as the last folder.")
    return paths


def load_csv(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
        return np.loadtxt(f, delimiter=",", usecols=[header.index(c) for c in COLUMNS])


def load_fold(fold):
    """Test on the fold's tasks. Train on the rest, keeping one recording per task for validation."""
    train, val, test = [], [], []
    for path in recording_files(DATA): # group/task/split/recording.csv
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


# Whole recordings for the stale-innovation and CfC models, the task is the folder above train/validation/test
ALL_CMD = slice(15, 20)  # CMD plus the gripper

SO101 = Path(__file__).parent / "raw_data" / "so101"
SO101_MOTIONS = ("go_up_and_stay_still", "pick_and_place")
SO101_PAYLOADS = ("empty", "200g", "300g", "400g", "500g")  # weight in the gripper
VARIANT_FOLDS = 4
REPETITIONS = "repetitions"


@dataclass
class Recording:
    task: str
    split: Literal["train", "validation", "test"]
    pos: np.ndarray # no gripper
    cmd: np.ndarray
    cmd_all: np.ndarray  # with gripper
    raw: np.ndarray | None = None  # every channel ( omx only )


def family(task):
    # e.g. pick_place_object_200g -> pick_place
    for fold in FOLDS:
        for prefix in fold:
            if task.startswith(prefix):
                return prefix


def omx_recordings():
    recs = []
    for path in recording_files(DATA):
        task, split = path.parts[-3:-1]
        x = load_csv(path)
        recs.append(Recording(task, split, x[:, POS], x[:, CMD], x[:, ALL_CMD], x))
    return recs


def so101_recordings():
    columns = ["pos1", "pos2", "pos3", "pos4", "pos5", "goal_pos1", "goal_pos2", "goal_pos3", "goal_pos4", "goal_pos5", "goal_pos6"]
    recs = []
    for path in recording_files(SO101):
        motion, payload, split = path.parts[-4:-1]
        with open(path) as f:
            header = f.readline().strip().split(",")
            x = np.loadtxt(f, delimiter=",", usecols=[header.index(c) for c in columns])
        recs.append(Recording(f"{motion}_{payload}", split, x[:, :5], x[:, 5:10], x[:, 5:]))
    return recs


def split_up(recs, is_test):
    train, val, test = [], [], []
    for r in recs:
        if is_test(r):
            test.append(r)
        elif r.split == "validation":
            val.append(r)
        else:
            train.append(r)
    return train, val, test


def load_omx(fold):
    # same files as load_fold(fold)
    return split_up(omx_recordings(), lambda r: r.task.startswith(FOLDS[fold]))


def load_omx_variants(fold):
    held_out = [task for task, f in variant_folds().items() if f == fold]
    return split_up(omx_recordings(), lambda r: r.task in held_out)


def load_omx_repetitions(_):
    return split_up(omx_recordings(), lambda r: r.split == "test")


def load_so101(held_out):
    # held_out is a motion, a payload or REPETITIONS
    if held_out == REPETITIONS:
        return split_up(so101_recordings(), lambda r: r.split == "test")
    return split_up(so101_recordings(), lambda r: r.task.startswith(held_out) or r.task.endswith(held_out))


def variant_folds():
    # task -> fold, only for families with a few tasks so the held out one has a sibling in training
    by_family = defaultdict(list)
    for task in sorted({p.parts[-3] for p in DATA.glob("*/*/*/*.csv")}):
        by_family[family(task)].append(task)

    rng = np.random.default_rng(413)
    folds = {}
    i = 0
    for tasks in by_family.values():
        if len(tasks) > 1:
            for k in rng.permutation(len(tasks)):
                folds[tasks[k]] = i % VARIANT_FOLDS
                i += 1
    return folds


# Cross-fitting: each training recording is predicted by a model that was trained without its group not frames, Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure" (2017) https://doi.org/10.1111/ecog.02881
GROUPS = 4
GROUP_SEED = 900


def deal(keys, seed):
    # shuffle the different keys and deal them round the groups, so equal keys share a group
    units = sorted(set(keys))
    order = np.random.default_rng(seed).permutation(len(units))
    group = {units[u]: k % GROUPS for k, u in enumerate(order)}
    return np.array([group[k] for k in keys])


def deal_within(parents, children, seed):
    # like deal, but one parent's children are spread over the groups
    rng = np.random.default_rng(seed)
    group = {}
    i = 0
    for parent in sorted(set(parents)):
        kids = sorted({c for p, c in zip(parents, children) if p == parent})
        for k in rng.permutation(len(kids)):
            group[parent, kids[k]] = i % GROUPS
            i += 1
    return np.array([group[p, c] for p, c in zip(parents, children)])


def repetition(recordings):
    # 0, 1, 2, ... over each task's recordings
    count = Counter()
    reps = []
    for r in recordings:
        reps.append(count[r.task])
        count[r.task] += 1
    return reps


def motion_groups(recordings, fold):
    return deal([family(r.task) for r in recordings], GROUP_SEED + fold)


def payload_groups(recordings, _):
    return deal([r.task.split("_")[-1] for r in recordings], GROUP_SEED)


def repetition_groups(recordings, _):
    return deal_within([r.task for r in recordings], repetition(recordings), GROUP_SEED)


def variant_groups(recordings, fold):
    # by variant, families with only one training task get split by repetition
    tasks = defaultdict(set)
    for r in recordings:
        tasks[family(r.task)].add(r.task)
    parents, children = [], []
    for r, rep in zip(recordings, repetition(recordings)):
        if len(tasks[family(r.task)]) > 1:
            parents.append(family(r.task))
            children.append(r.task)
        else:
            parents.append(r.task)
            children.append(rep)
    return deal_within(parents, children, GROUP_SEED + fold)


Spec = namedtuple("Spec", "splits load groups")  # splits: name -> the argument load and groups get

DATASETS = {
    "omx": Spec({f"fold{f}": f for f in range(len(FOLDS))}, load_omx, motion_groups),
    "omx_variant": Spec({f"fold{f}": f for f in range(VARIANT_FOLDS)}, load_omx_variants, variant_groups),
    "omx_repetition": Spec({REPETITIONS: REPETITIONS}, load_omx_repetitions, repetition_groups),
    "so101": Spec({m: m for m in SO101_MOTIONS}, load_so101, payload_groups),
    "so101_payload": Spec({p: p for p in SO101_PAYLOADS}, load_so101, payload_groups),
    "so101_repetition": Spec({REPETITIONS: REPETITIONS}, load_so101, repetition_groups),
}


def load_split(dataset, split):
    spec = DATASETS[dataset]
    return spec.load(spec.splits[split])


def cross_fit_groups(dataset, split, recordings):
    spec = DATASETS[dataset]
    return spec.groups(recordings, spec.splits[split])


# Timing conditions: which sensor reading the model has at each frame, commands always arrive
SERVOS = 5
FPS = 58.8
TRAIN_CAP_MS = 400.0

TRAIN_CONDITIONS = ("drop30", "drop50", "drop70", "nettrain")
TEST_CONDITIONS = ("full", "drop50", "burst200", "burst400", "burst800", "burst1200", "rate10", "perjoint50",
                   "late50", "net200", "net800", "net1300", "net2600")
AGE_CONDITIONS = ("gap24", "gap48", "gap72", "gap100", "gap150")
LONG_CONDITIONS = ("burst800", "burst1200", "net1300", "net2600")


def draw_last_seen(n, condition, rng):
    """(n, SERVOS) frame of the newest reading available at each frame"""
    t = np.arange(n)
    if condition == "perjoint50":
        arrived = rng.random((n, SERVOS)) >= 0.5
        arrived[0] = True
        return np.maximum.accumulate(np.where(arrived, t[:, None], 0), axis=0)

    if condition == "full":
        newest = t
    elif condition.startswith("drop"):
        newest = latest(rng.random(n) >= int(condition[4:]) / 100)
    elif condition.startswith("burst"):
        newest = latest(bursts(n, int(condition[5:]) // 50 * 3, rng))  # 3 frames per 50 ms
    elif condition.startswith("rate"):
        newest = latest(t % (60 // int(condition[4:])) == 0)
    elif condition == "late50":
        newest = np.maximum(t - 3, 0)
    elif condition.startswith("gap"):
        newest = np.maximum(t - int(condition[3:]), 0)
    elif condition == "nettrain":
        newest = network(n, rng.uniform(0, TRAIN_CAP_MS), rtt_pools()["train"], rng, TRAIN_CAP_MS)
    elif condition.startswith("net"):
        newest = network(n, float(condition[3:]), rtt_pools()["test"], rng, np.inf)
    return np.tile(newest[:, None], (1, SERVOS))


def latest(arrived):
    # frame of the newest reading that arrived, frame 0 always has one
    arrived[0] = True
    return np.maximum.accumulate(np.where(arrived, np.arange(len(arrived)), 0))


def bursts(n, frames, rng):
    # outages `frames` long, about 30% of the time
    keep = np.ones(n, bool)
    t = 0
    while t < n:
        t += int(rng.exponential(frames / 0.3 * 0.7)) + 1
        keep[t:t + frames] = False
        t += frames
    return keep


def network(n, base_ms, pool, rng, cap_ms):
    trace = pool[rng.integers(len(pool))]
    if len(trace) > n:
        start = rng.integers(len(trace) - n)
        jitter = trace[start:start + n]
    else:
        jitter = np.resize(trace, n)  # trace 024 only has 1000 samples, hence it loops 
    delay = np.minimum(base_ms + jitter, cap_ms)
    arrival = np.arange(n) + np.ceil(delay / 1000 * FPS).astype(int)
    lost = ge_loss(n, rng)

    newest = np.zeros(n, int)
    for sent in range(n):
        if arrival[sent] < n and not lost[sent]:
            newest[arrival[sent]] = max(newest[arrival[sent]], sent)
    return np.maximum.accumulate(newest)


# Gilbert-Elliott loss: Gilbert, "Capacity of a burst-noise channel" (1960) https://doi.org/10.1002/j.1538-7305.1960.tb03959.x
# and Elliott, "Estimates of error rates for codes on burst-noise channels" (1963) https://doi.org/10.1002/j.1538-7305.1963.tb00955.x
GOOD_TO_BAD, BAD_TO_GOOD = 0.01, 0.3


def ge_loss(n, rng):
    lost = np.zeros(n, bool)
    bad = False
    u = rng.random(n)
    for t in range(n):
        if bad:
            bad = u[t] >= BAD_TO_GOOD
        else:
            bad = u[t] < GOOD_TO_BAD
        lost[t] = bad
    return lost


# Malaga round trip times, "Roundtrip times in networked telerobots for sensory data transmissions" (CC BY 4.0)
# https://zenodo.org/records/14967644.  Halved for one way, rebuilt by running this file
RTT_POOLS = Path(__file__).parent / "rtt_pools.npz"
RTT_IDS = {"train": ("001", "002", "035"), "test": ("003", "011", "024", "036")}


@cache
def rtt_pools(): 
    pools = np.load(RTT_POOLS)
    return {k: [pools[f"{k}{j}"] for j in range(len(ids))] for k, ids in RTT_IDS.items()}


if __name__ == "__main__":
    # python -m data.dataset DIR, where DIR has the tyrell_roundtrip*.csv files
    folder = Path(sys.argv[1])
    pools = {}
    for kind, ids in RTT_IDS.items():
        for j, i in enumerate(ids):
            pools[f"{kind}{j}"] = np.loadtxt(folder / f"tyrell_roundtrip{i}.csv", dtype=np.float32) / 2
    np.savez_compressed(RTT_POOLS, **pools)
