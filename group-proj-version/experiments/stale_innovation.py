"""Train and test StaleInnovation on one fold. From group-proj-version/:

    python -m experiments.stale_innovation --fold 0 --seed 0

1. Deal the training motions into 4 groups; train one model per group on the other 3 (train_model, with the
   group as validation data).
2. E* = epoch count with the lowest validation loss pooled over the 4 groups.
3. Fit the gain on the E* checkpoints' anchors, each on the group its model did not see.
4. Train the final model on all training recordings for E* epochs.
5. Score it and the baselines on the fold's test tasks.

Writes results/stale_innovation/fold{F}_seed{S}.json and .pt (state_dict).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset import FRAME_SECONDS, HORIZON, TEST_GAPS
from data.recordings import Recording, family, load_omx
from models.base import Model
from models.baselines import DeadReckoning, Hold, Smith
from evaluation.evaluate import evaluate, rmse
from models.stale_innovation import WARMUP, StaleInnovation
from models.train import DEVICE, train_model

OUT = Path(__file__).parent.parent / "results" / "stale_innovation"
GROUPS = 4


def motion_groups(recordings: list[Recording], fold: int) -> np.ndarray:
    """Group number of each recording; recordings of one motion family share a group."""
    motions = sorted({family(r.task) for r in recordings})
    order = np.random.default_rng(900 + fold).permutation(len(motions))
    group = {motions[m]: k % GROUPS for k, m in enumerate(order)}
    return np.array([group[family(r.task)] for r in recordings])


def new_model(recordings: list[Recording], max_age: int, seed: int) -> StaleInnovation:
    torch.manual_seed(seed)
    model = StaleInnovation(recordings[0].pos.shape[1], recordings[0].cmd_all.shape[1], max_age=max_age)
    model.fit(recordings)
    return model.to(DEVICE)


def main(args: argparse.Namespace) -> None:
    started = time.time()
    train, val, test = load_omx(args.fold)
    recs = train + val  # the validation repetitions are training tasks; model selection uses held-out motions
    group = motion_groups(recs, args.fold)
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

    smith = Smith(recs[0].pos.shape[1])
    smith.fit(recs)
    models: dict[str, Model] = {
        "hold": Hold(),
        "dead_reckoning": DeadReckoning(),
        "smith": smith,
        "open_loop": model.with_gain(0.0),
        "neural_smith": model.with_gain(1.0),
        "stale_innovation": model,
    }
    scores = {name: evaluate(m, test, args.gaps) for name, m in models.items()}
    scores_long = {name: evaluate(m, test, args.long_gaps) for name, m in models.items()}

    result = dict(
        fold=args.fold, seed=args.seed, device=str(DEVICE), seconds=time.time() - started,
        params=sum(p.numel() for p in model.parameters()), max_epochs=args.epochs, best_epochs=best_epochs,
        lag=model.lag.tolist(), gaps=args.gaps, long_gaps=args.long_gaps, frame_seconds=FRAME_SECONDS,
        train_recordings=len(recs), test_tasks=sorted({r.task for r in test}),
        val_loss=val_loss, cv_train_loss=[h["train_loss"] for h in histories], final_train_loss=final["train_loss"],
        gain=model.gain.tolist(), gain_raw=gain_raw.tolist(), scores=scores, scores_long=scores_long,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"fold{args.fold}_seed{args.seed}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), stem.with_suffix(".pt"))

    print(f"fold {args.fold} seed {args.seed}: E* = {best_epochs}, lag = {result['lag']}, {result['params']} parameters, {result['seconds']:.0f} s on {DEVICE}")
    print("RMSE (degrees) at gap | " + " | ".join(f"{g:5d}" for g in args.gaps + args.long_gaps))
    for name in models:
        cells = [rmse(scores[name], g) for g in args.gaps] + [rmse(scores_long[name], g) for g in args.long_gaps]
        print(f"{name:>21} | " + " | ".join(f"{c:5.3f}" for c in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--gaps", type=int, nargs="+", default=list(TEST_GAPS))
    parser.add_argument("--long_gaps", type=int, nargs="+", default=[100, 150])
    main(parser.parse_args())
