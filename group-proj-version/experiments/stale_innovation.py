"""Train and test StaleInnovation on one split of one dataset. From group-proj-version/:

    python -m experiments.stale_innovation --dataset omx --split fold0 --seed 0
    python -m experiments.stale_innovation --dataset so101 --split 200g --seed 0

1. Deal the training recordings into 4 groups (DATASETS[...].groups); train one model per group on the
   other 3 (train_model, with the group as validation data).
2. E* = epoch count with the lowest validation loss pooled over the 4 groups.
3. Fit the gain on the E* checkpoints' anchors, each on the group its model did not see.
4. Train the final model on all training recordings for E* epochs.
5. Score the dataset's policies (DATASETS[...].policies) on the split's test tasks.

Writes results/stale_innovation/{dataset}/{split}_seed{S}.json and .pt (state_dict).
"""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from data.dataset import FOLDS, FRAME_SECONDS, HORIZON, TEST_GAPS
from data.recordings import SO101_PAYLOADS, Recording, Split, family, load_omx, load_so101
from models.base import Model
from models.baselines import DeadReckoning, Hold, Smith
from evaluation.evaluate import evaluate, rmse
from models.stale_innovation import WARMUP, StaleInnovation
from models.train import DEVICE, train_model

RESULTS = Path(__file__).parent.parent / "results" / "stale_innovation"
GROUPS = 4


def motion_groups(recordings: list[Recording], fold: int) -> np.ndarray:
    """Group number of each recording; recordings of one motion family share a group."""
    motions = sorted({family(r.task) for r in recordings})
    order = np.random.default_rng(900 + fold).permutation(len(motions))
    group = {motions[m]: k % GROUPS for k, m in enumerate(order)}
    return np.array([group[family(r.task)] for r in recordings])


def payload_groups(recordings: list[Recording], held_out: str) -> np.ndarray:
    """Group number of each recording by its payload, the last part of the task name."""
    payloads = sorted({r.task.rsplit("_", 1)[1] for r in recordings})
    assert len(payloads) == GROUPS and held_out not in payloads, payloads
    return np.array([payloads.index(r.task.rsplit("_", 1)[1]) for r in recordings])


def fitted_smith(model: StaleInnovation, recs: list[Recording]) -> Smith:
    smith = Smith(recs[0].pos.shape[1])
    smith.fit(recs)
    return smith


POLICIES: dict[str, Callable[[StaleInnovation, list[Recording]], Model]] = {
    "hold": lambda model, recs: Hold(),
    "dead_reckoning": lambda model, recs: DeadReckoning(),
    "smith": fitted_smith,
    "open_loop": lambda model, recs: model.with_gain(0.0),
    "neural_smith": lambda model, recs: model.with_gain(1.0),
    "stale_innovation": lambda model, recs: model,
}


@dataclass(frozen=True)
class Dataset:
    splits: dict[str, object]  # split name -> argument of load and groups
    load: Callable[[object], Split]
    groups: Callable[[list[Recording], object], np.ndarray]
    policies: tuple[str, ...]


DATASETS = {
    "omx": Dataset(
        splits={f"fold{f}": f for f in range(len(FOLDS))},
        load=load_omx,
        groups=motion_groups,
        policies=("hold", "dead_reckoning", "smith", "open_loop", "neural_smith", "stale_innovation"),
    ),
    "so101": Dataset(
        splits={p: p for p in SO101_PAYLOADS},
        load=load_so101,
        groups=payload_groups,
        policies=("hold", "dead_reckoning", "smith", "open_loop", "neural_smith", "stale_innovation"),
    ),
}


def new_model(recordings: list[Recording], max_age: int, seed: int) -> StaleInnovation:
    torch.manual_seed(seed)
    model = StaleInnovation(recordings[0].pos.shape[1], recordings[0].cmd_all.shape[1], max_age=max_age)
    model.fit(recordings)
    return model.to(DEVICE)


def main(args: argparse.Namespace) -> None:
    started = time.time()
    dataset = DATASETS[args.dataset]
    key = dataset.splits[args.split]
    train, val, test = dataset.load(key)
    recs = train + val  # the validation repetitions are training tasks; model selection uses held-out groups
    group = dataset.groups(recs, key)
    max_age = max(args.gaps + args.long_gaps) + HORIZON

    histories = []
    for k in range(GROUPS):
        inside = [r for r, g in zip(recs, group) if g != k]
        outside = [r for r, g in zip(recs, group) if g == k]
        model = new_model(recs, max_age, 1000 * args.seed + k + 1)
        histories.append(train_model(model, inside, outside, num_epochs=args.epochs))
        print(f"cross-fit {k + 1}/{GROUPS}: {time.time() - started:.0f} s", flush=True)

    frames = [sum(len(r.pos) - HORIZON - WARMUP for r, g in zip(recs, group) if g == k) for k in range(GROUPS)]
    val_loss = {e: sum(h["val_loss"][e] * n for h, n in zip(histories, frames)) / sum(frames) for e in histories[0]["val_loss"]}
    best_epochs = min(val_loss, key=val_loss.get)

    anchors = [None] * len(recs)
    for k in range(GROUPS):
        model.load_state_dict(histories[k]["checkpoints"][best_epochs])
        model.eval()
        for i in np.flatnonzero(group == k):
            anchors[i] = model.anchor(recs[i])

    model = new_model(recs, max_age, 1000 * args.seed)
    final = train_model(model, recs, num_epochs=best_epochs, schedule_epochs=args.epochs)
    gain_raw = model.fit_gain(recs, anchors)
    model.eval()

    models = {name: POLICIES[name](model, recs) for name in dataset.policies}
    scores = {name: evaluate(m, test, args.gaps) for name, m in models.items()}
    scores_long = {name: evaluate(m, test, args.long_gaps) for name, m in models.items()}

    result = dict(
        dataset=args.dataset, split=args.split, seed=args.seed, device=str(DEVICE), seconds=time.time() - started,
        params=sum(p.numel() for p in model.parameters()), max_epochs=args.epochs, best_epochs=best_epochs,
        lag=model.lag.tolist(), gaps=args.gaps, long_gaps=args.long_gaps, frame_seconds=FRAME_SECONDS,
        train_recordings=len(recs), test_tasks=sorted({r.task for r in test}),
        val_loss=val_loss, cv_train_loss=[h["train_loss"] for h in histories], final_train_loss=final["train_loss"],
        gain=model.gain.tolist(), gain_raw=gain_raw.tolist(), scores=scores, scores_long=scores_long,
    )
    name = f"{args.split}_seed{args.seed}"
    stem = RESULTS / args.dataset / name
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), stem.with_suffix(".pt"))

    print(f"{name}: E* = {best_epochs}, lag = {result['lag']}, {result['params']} parameters, {result['seconds']:.0f} s on {DEVICE}")
    print("RMSE (degrees) at gap | " + " | ".join(f"{g:5d}" for g in args.gaps + args.long_gaps))
    for name in models:
        cells = [rmse(scores[name], g) for g in args.gaps] + [rmse(scores_long[name], g) for g in args.long_gaps]
        print(f"{name:>21} | " + " | ".join(f"{c:5.3f}" for c in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="omx")
    parser.add_argument("--split", default="fold0", help="a key of DATASETS[dataset].splits, e.g. fold0 or 200g")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--gaps", type=int, nargs="+", default=list(TEST_GAPS))
    parser.add_argument("--long_gaps", type=int, nargs="+", default=[100, 150])
    args = parser.parse_args()
    if args.split not in DATASETS[args.dataset].splits:
        parser.error(f"--split must be one of {list(DATASETS[args.dataset].splits)}")
    main(args)
