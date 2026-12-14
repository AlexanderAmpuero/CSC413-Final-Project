"""Train a window model at one prior level on one OpenManipulator-X fold, and score it on the fold's test tasks.

How to run (from group-proj-version/):
    python -m experiments.prior_levels --model cfc --prior P2 --fold 0 --seed 0

Every prior on every fold:
    for p in P0 P1 P2; do for f in 0 1 2 3 4; do python -m experiments.prior_levels --prior $p --fold $f; done; done

Keeps the checkpoint with the lowest validation loss, then writes
results/{model}/{prior}/omx/fold{F}_seed{S}.json (format in evaluation/results.py) and .pt (state_dict).
A new window model only needs a line in MODELS.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from data.dataset import FOLDS, HISTORY, TEST_GAPS
from data.recordings import load_omx
from evaluation.evaluate import evaluate, rmse
from models.cfc import CfcModel
from models.priors import PRIORS
from models.train import DEVICE, train_model

MODELS = {
    "cfc": CfcModel,
}
RESULTS = Path(__file__).parent.parent / "results"


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    train, val, test = load_omx(args.fold)
    model = MODELS[args.model](prior=args.prior)
    model.fit(train)

    started = time.time()
    history = train_model(model, train, val, num_epochs=args.epochs, val_every=5)
    train_seconds = time.time() - started
    best_epoch = min(history["val_loss"], key=history["val_loss"].get)
    model.load_state_dict(history["checkpoints"][best_epoch])

    started = time.time()
    scores = evaluate(model, test, args.gaps)
    eval_seconds = time.time() - started

    result = dict(
        dataset="omx", split=f"fold{args.fold}", seed=args.seed, model=args.model, prior=args.prior,
        device=str(DEVICE), params=sum(p.numel() for p in model.parameters()),
        train_seconds=train_seconds, eval_seconds=eval_seconds, epochs=args.epochs, best_epoch=best_epoch,
        windows_per_recording=model.windows_per_recording,
        gaps=args.gaps, test_tasks=sorted({r.task for r in test}),
        train_loss=history["train_loss"], val_loss=history["val_loss"], scores={args.model: scores},
    )
    stem = RESULTS / args.model / args.prior / "omx" / f"fold{args.fold}_seed{args.seed}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), stem.with_suffix(".pt"))

    print(f"{args.model} {args.prior} fold{args.fold} seed{args.seed}: best epoch {best_epoch}, "
          f"{result['params']} parameters, trained in {train_seconds:.0f} s on {DEVICE}")
    for gap in args.gaps:
        print(f"gap {gap:3d}: RMSE {rmse(scores, gap):.3f} degrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="cfc")
    parser.add_argument("--prior", choices=PRIORS, default="P1")
    parser.add_argument("--fold", type=int, choices=range(len(FOLDS)), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--gaps", type=int, nargs="+", default=list(TEST_GAPS), help=f"each below HISTORY ({HISTORY})")
    main(parser.parse_args())
