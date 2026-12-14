"""Test error of the baselines and trained models under each timing condition

python -m evaluation.evaluate --dataset omx --split fold0 --seed 0   (run experiments/train.py first)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.dataset import AGE_CONDITIONS, DATASETS, HISTORY, HORIZON, TEST_CONDITIONS, draw_last_seen, load_split
from experiments.train import DEFAULTS, build, checkpoint
from models.baselines import DeadReckoning, Hold, Smith
from models.stale_innovation import StaleInnovation
from models.train import DEVICE

SEED = 27 # reproducible
END_AGE = 12  # readings this old (~200 ms) or older count as the end of a gap
OUT = Path(__file__).parent.parent / "results" / "evaluation"


def eval_frames(rec):
    # a full window behind and a target ahead
    return np.arange(HISTORY - 1, len(rec.pos) - HORIZON)


def evaluate(model, recordings, conditions):
    """condition -> task -> squared error in degrees^2 and counts, over all frames and at the end of gaps"""
    model.eval()
    scores = {}
    for condition in conditions:
        scores[condition] = {}
        rng = np.random.default_rng(SEED)  # same draws for every model
        for rec in recordings:
            last_seen = draw_last_seen(len(rec.pos), condition, rng)[:, :rec.pos.shape[1]]
            t = eval_frames(rec)
            squared = np.degrees(model.predict(rec, t, last_seen[t]) - rec.pos[t + HORIZON]) ** 2
            end = (t[:, None] - last_seen[t] >= END_AGE) & (last_seen[t + 1] > last_seen[t])

            task = scores[condition].setdefault(rec.task, {"sse": 0.0, "n": 0, "sse_end": 0.0, "n_end": 0})
            task["sse"] += float(squared.sum())
            task["n"] += squared.size
            task["sse_end"] += float(squared[end].sum())
            task["n_end"] += int(end.sum())
    return scores


def rmse(scores, condition):
    tasks = scores[condition].values()
    return (sum(t["sse"] for t in tasks) / sum(t["n"] for t in tasks)) ** 0.5


def load_trained(name, args, recs):
    path = checkpoint(name, args.dataset, args.split, args.seed)
    if not path.with_suffix(".pt").exists():
        return None  # not trained for this split yet
    state = torch.load(path.with_suffix(".pt"), map_location="cpu")
    cfg = json.loads(path.with_suffix(".json").read_text()).get("config", DEFAULTS[name])

    if name == "cfc":
        model = build(name, recs, cfg)
    else:  # the max age comes from the saved gain
        model = StaleInnovation(recs[0].pos.shape[1], recs[0].cmd_all.shape[1], cfg["hidden"], max_age=len(state["gain"]) - 1)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def main(args):
    train, val, test = load_split(args.dataset, args.split)
    recs = train + val

    smith = Smith(recs[0].pos.shape[1])
    smith.fit(recs)
    models = {"hold": Hold(), "dead_reckoning": DeadReckoning(), "smith": smith}

    si = load_trained("stale_innovation", args, recs)
    if si is not None:
        models["stale_innovation"] = si
        models["neural_smith"] = si.with_gain(1.0)
        models["open_loop"] = si.with_gain(0.0)
    cfc = load_trained("cfc", args, recs)
    if cfc is not None:
        models["cfc"] = cfc

    scores = {name: evaluate(m, test, args.conditions) for name, m in models.items()}
    out = OUT / args.dataset / f"{args.split}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "split": args.split, "seed": args.seed,
                               "conditions": args.conditions, "test_tasks": sorted({r.task for r in test}),
                               "scores": scores}, indent=1))

    print("RMSE (deg)".rjust(17), "|", " | ".join(f"{c:>9}" for c in args.conditions))
    for name in models:
        print(f"{name:>17} |", " | ".join(f"{rmse(scores[name], c):9.3f}" for c in args.conditions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="omx", choices=DATASETS)
    parser.add_argument("--split", default="fold0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conditions", nargs="+", default=list(TEST_CONDITIONS + AGE_CONDITIONS))
    main(parser.parse_args())
