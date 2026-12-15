"""Test error of the baselines and trained models under each timing condition

python -m evaluation.evaluate --dataset omx --split fold0 --seed 0   (run experiments/train.py first)
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset import (AGE_CONDITIONS, DATASETS, GROUPS, HISTORY, HORIZON, TEST_CONDITIONS, cross_fit_groups,
                          draw_last_seen, load_split)

from evaluation import plots
from experiments.train import DEFAULTS, WINDOW_MODELS, build, checkpoint
from models.baselines import DeadReckoning, Hold, KalmanBaseline, Smith
from models.priors import PRIORS
from models.stale_innovation import CommandAnchor, LinearAnchor, StaleInnovation
from models.train import DEVICE

SEED = 27 # reproducible
END_AGE = 12  # readings this old (~200 ms) or older count as the end of a gap
OUT = Path(__file__).parent.parent / "results" / "evaluation"
RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # linear anchor penalties tried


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
            joints = rec.pos.shape[1]
            last_seen = draw_last_seen(len(rec.pos), condition, rng)[:, :joints]
            t = eval_frames(rec)

            started = time.perf_counter()
            pred = model.predict(rec, t, last_seen[t])
            seconds = time.perf_counter() - started # the model's cost, without drawing the dropouts
            squared = np.degrees(pred - rec.pos[t + HORIZON]) ** 2

            # end of a gap = the reading is old and a new one arrives on the next frame
            old = t[:, None] - last_seen[t] >= END_AGE
            arrives = last_seen[t + 1] > last_seen[t]
            end = old & arrives

            task = scores[condition].setdefault(rec.task, {"sse": 0.0, "n": 0, "sse_end": 0.0, "n_end": 0, "seconds": 0.0})
            task["seconds"] += seconds
            task["sse"] += float(squared.sum())
            task["n"] += squared.size
            task["sse_end"] += float(squared[end].sum())
            task["n_end"] += int(end.sum())

    return scores


def rmse(scores, condition):
    tasks = scores[condition].values()
    return (sum(t["sse"] for t in tasks) / sum(t["n"] for t in tasks)) ** 0.5


def out_of_group(recs, group, ridge=None):
    # each recording's anchor from a model fit without its group, like the GRU in train.py
    # ridge=None gives the plain lagged command anchor
    joints = recs[0].pos.shape[1]
    anchors = [None] * len(recs)

    for k in range(GROUPS):
        if ridge is None:
            model = CommandAnchor(joints)
        else:
            model = LinearAnchor(joints, ridge=ridge)

        rest = [r for r, g in zip(recs, group) if g != k]
        model.fit(rest)

        for i in np.flatnonzero(group == k):
            anchors[i] = model.anchor(recs[i])

    return anchors


def fit_anchors(recs, group):
    # lagged command and linear anchors with their gains. The gains and the ridge both use out-of-group anchors
    joints = recs[0].pos.shape[1]

    # pick the ridge penalty
    linear_cv = {}
    cv_loss = {}
    for ridge in RIDGES:
        anchors = out_of_group(recs, group, ridge=ridge)
        linear_cv[ridge] = anchors

        squared = []
        for r, m in zip(recs, anchors):
            squared.append((r.pos - m)[LinearAnchor.SKIP:] ** 2)
        cv_loss[ridge] = float(np.mean(np.concatenate(squared)))

    best_ridge = RIDGES[0]
    for ridge in RIDGES:
        if cv_loss[ridge] < cv_loss[best_ridge]:
            best_ridge = ridge

    # lagged command + age gain
    command = CommandAnchor(joints)
    command.fit(recs)
    command_raw = command.fit_gain(recs, out_of_group(recs, group))

    # linear anchor + age gain
    linear = LinearAnchor(joints, ridge=best_ridge)
    linear.fit(recs)
    linear_raw = linear.fit_gain(recs, linear_cv[best_ridge])

    # linear anchor + Kalman gain. If the error is AR(1), the gain at age a is just (gain at age 1) ** a
    ages = torch.arange(len(linear.gain), dtype=linear.gain.dtype)
    decay = linear.with_gain(0.0)
    decay.gain.copy_(linear.gain[1] ** ages[:, None])

    fitted = {
        "ridge": best_ridge,
        "linear_cv_loss": {str(r): loss for r, loss in cv_loss.items()},
        "lag": command.lag.tolist(),
        "gain_raw": {"command": command_raw.tolist(), "linear": linear_raw.tolist()},
    }
    models = {"smith_gain": command, "linear_gain": linear, "linear_kalman_gain": decay}
    return models, fitted


def load_trained(name, args, recs):
    path = checkpoint(name, args.dataset, args.split, args.seed)
    if not path.with_suffix(".pt").exists():
        return None  # not trained for this split yet

    state = torch.load(path.with_suffix(".pt"), map_location="cpu")
    saved = json.loads(path.with_suffix(".json").read_text())
    cfg = saved.get("config", DEFAULTS[name.split("/")[0]])

    if name.split("/")[0] in WINDOW_MODELS:
        model = build(name, recs, cfg)
    else:
        # the max age comes from the saved gain
        joints = recs[0].pos.shape[1]
        servos = recs[0].cmd_all.shape[1]
        model = StaleInnovation(joints, servos, cfg["hidden"], max_age=len(state["gain"]) - 1)

    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def main(args):
    train, val, test = load_split(args.dataset, args.split)
    recs = train + val
    joints = recs[0].pos.shape[1]

    # classical baselines
    smith = Smith(joints)
    smith.fit(recs)
    models = {"hold": Hold(), "dead_reckoning": DeadReckoning(), "smith": smith}

    group = cross_fit_groups(args.dataset, args.split, recs)
    anchors, fitted = fit_anchors(recs, group)

    # the Kalman baseline needs pykalman (pip install pykalman), so it is left out without it
    if importlib.util.find_spec("pykalman") is None:
        print("pykalman is not installed, skipping the Kalman baseline")
    else:
        kalman = KalmanBaseline()
        kalman.fit(recs)
        models["kalman"] = kalman
        fitted["kalman"] = {
            "delay": [p.delay for p in kalman.params],
            "phi": [p.phi for p in kalman.params],
            "kappa": [p.kappa for p in kalman.params],
            "observation_variance": [p.observation_variance for p in kalman.params],
            "process_covariance": [p.process_covariance.tolist() for p in kalman.params],
        }

    models.update(anchors)

    # trained models, if there is a checkpoint for this split
    si = load_trained("stale_innovation", args, recs)
    if si is not None:
        models["stale_innovation"] = si
        models["neural_smith"] = si.with_gain(1.0)
        models["open_loop"] = si.with_gain(0.0)

    for window_model in WINDOW_MODELS:
        for prior in PRIORS:
            model = load_trained(f"{window_model}/{prior}", args, recs)
            if model is not None:
                models[f"{window_model}_{prior}"] = model

    scores = {}
    cost = {}
    for name, model in models.items():
        scores[name] = evaluate(model, test, args.conditions)
        tasks = [task for by_task in scores[name].values() for task in by_task.values()]
        cost[name] = {"params": sum(p.numel() for p in model.parameters()),
                      "seconds": sum(task["seconds"] for task in tasks),
                      "predictions": sum(task["n"] for task in tasks) // joints}

    result = {
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "conditions": args.conditions,
        "test_tasks": sorted({r.task for r in test}),
        "fitted": fitted,
        "scores": scores,
        "cost": cost,
    }
    out = OUT / args.dataset / f"{args.split}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))

    print("RMSE (deg)".rjust(17), "|", " | ".join(f"{c:>9}" for c in args.conditions))
    for name in models:
        row = [f"{rmse(scores[name], c):9.3f}" for c in args.conditions]
        print(f"{name:>17} |", " | ".join(row))

    if args.dataset == "omx":
        plots.main() # figures and cost table from every saved omx evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="omx", choices=DATASETS)
    parser.add_argument("--split", default="fold0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conditions", nargs="+", default=list(TEST_CONDITIONS + AGE_CONDITIONS))
    main(parser.parse_args())
