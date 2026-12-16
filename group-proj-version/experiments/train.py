"""Train a model on one split and save it for evaluation/evaluate.py

python -m experiments.train --model stale_innovation --dataset omx --split fold0 --seed 0
python -m experiments.train --model cfc --dataset omx --split fold0 --sweep
python -m experiments.train --model cfc --prior P2 --dataset omx --split fold0  # prior levels: models/priors.py
python -m experiments.train --model gru --prior P2 --dataset omx --split fold0  # same, with a GRU cell
"""
import argparse, itertools, json, time
from pathlib import Path

import torch

from data.dataset import DATASETS, GROUPS, HORIZON, cross_fit_groups, load_split
from models.cfc import CfcModel
from models.gru import GruModel
from models.priors import PRIORS
from models.stale_innovation import WARMUP, StaleInnovation
from models.train import DEVICE, train_model

RESULTS = Path(__file__).parent.parent / "results"
EPOCHS = {"stale_innovation": 150, "cfc": 600, "gru": 600}  # upper limit epochs paired with early stopping
VAL_EVERY = {"stale_innovation": 5, "cfc": 10, "gru": 10}  # epochs between two held-out checks

DEFAULTS = {
    "stale_innovation": {"hidden": 96, "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 32},
    "cfc": {"hidden": 32, "backbone_units": 32, "dropout": 0.1, "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 32},
    "gru": {"hidden": 37, "lr": 2e-3, "weight_decay": 1e-4, "batch_size": 32},
}
WINDOW_MODELS = ("cfc", "gru") # trained at a prior level, saved as e.g. results/cfc/P2/...
# --sweep 
SWEEP = {
    "stale_innovation": {"hidden": [64, 96, 128], "lr": [1e-3, 2e-3, 4e-3], "weight_decay": [1e-4, 1e-3]},
    "cfc": {"hidden": [16, 32, 64], "backbone_units": [32, 64], "lr": [1e-3, 2e-3, 4e-3]},
    "gru": {"hidden": [16, 32, 64], "lr": [1e-3, 2e-3, 4e-3]},
}


def checkpoint(model, dataset, split, seed):
    # model is e.g. "stale_innovation", or "cfc/P2" for a window model at a prior level
    return RESULTS / model / dataset / f"{split}_seed{seed}"


def sweep_configs(model):
    grid = SWEEP[model]
    configs = []
    for values in itertools.product(*grid.values()):
        configs.append({**DEFAULTS[model], **dict(zip(grid, values))})
    return configs


def build(name, recs, cfg):
    if name.startswith("cfc"):
        backbone = {"backbone_activation": "silu", "backbone_units": cfg["backbone_units"], "backbone_layers": 2,
                    "backbone_dr": cfg["dropout"], "init": 1.0}
        return CfcModel(prior=cfg.get("prior", "P1"), hidden_size=cfg["hidden"], hparams=backbone)
    if name.startswith("gru"):
        return GruModel(prior=cfg.get("prior", "P1"), hidden_size=cfg["hidden"])
    return StaleInnovation(recs[0].pos.shape[1], recs[0].cmd_all.shape[1], cfg["hidden"])


def new_model(name, recs, cfg, seed):
    torch.manual_seed(seed)
    model = build(name, recs, cfg)
    model.fit(recs)
    return model.to(DEVICE)


def fit(model, train, val, cfg, epochs, **kw):
    return train_model(model, train, val, learning_rate=cfg["lr"], weight_decay=cfg["weight_decay"],
                       batch_size=cfg["batch_size"], num_epochs=epochs, **kw)


# cross-fitting, Chernozhukov et al., "Double/debiased machine learning for treatment and structural parameters" (2018) https://doi.org/10.1111/ectj.12097

def cross_fit_si(recs, group, seed, epochs, cfg):
    histories, frames = [], []
    for k in range(GROUPS):
        inside = [r for r, g in zip(recs, group) if g != k]
        outside = [r for r, g in zip(recs, group) if g == k]
        model = new_model("stale_innovation", recs, cfg, 1000 * seed + k + 1)
        histories.append(fit(model, inside, outside, cfg, epochs, val_every=VAL_EVERY["stale_innovation"]))
        frames.append(sum(len(r.pos) - HORIZON - WARMUP for r in outside))

    # held out loss of the 4 models pooled by frames, E* is the epoch where it's lowest
    val_loss = {}
    for e in histories[0]["val_loss"]:
        val_loss[e] = sum(h["val_loss"][e] * n for h, n in zip(histories, frames)) / sum(frames)
    best = min(val_loss, key=val_loss.get)
    return {"config": cfg, "best_epochs": best, "score": val_loss[best], "val_loss": val_loss,
            "cv_train_loss": [h["train_loss"] for h in histories],
            "checkpoints": [h["checkpoints"][best] for h in histories]}


def train_stale_innovation(recs, group, seed, epochs, configs):
    trials = []
    for cfg in configs:
        trials.append(cross_fit_si(recs, group, seed, epochs, cfg))
        print(cfg, "E* =", trials[-1]["best_epochs"], "held out loss", round(trials[-1]["score"], 5))
    best = min(trials, key=lambda t: t["score"])
    cfg = best["config"]

    # the gain is fit on anchors from the model that never saw that recording's group, same idea as stacking in Wolpert, "Stacked generalization" (1992) https://doi.org/10.1016/S0893-6080(05)80023-1
    held_out_models = []
    for state in best["checkpoints"]:
        model = build("stale_innovation", recs, cfg)
        model.load_state_dict(state)
        held_out_models.append(model.to(DEVICE).eval())
    anchors = [held_out_models[g].anchor(r) for r, g in zip(recs, group)]

    final = new_model("stale_innovation", recs, cfg, 1000 * seed)
    hist = fit(final, recs, None, cfg, best["best_epochs"], schedule_epochs=epochs)
    final.eval()
    gain_raw = final.fit_gain(recs, anchors)
    record = {"config": cfg, "best_epochs": best["best_epochs"], "val_loss": best["val_loss"],
              "cv_train_loss": best["cv_train_loss"], "final_train_loss": hist["train_loss"],
              "lag": final.lag.tolist(), "gain_raw": gain_raw.tolist(), "sweep": summary(trials)}
    return final, record


def probe_window_model(name, recs, group, seed, epochs, cfg):
    #pick epochs on group 0 then retrain on everything
    inside = [r for r, g in zip(recs, group) if g != 0]
    held = [r for r, g in zip(recs, group) if g == 0]
    model = new_model(name, inside, cfg, 1000 * seed + 700)
    h = fit(model, inside, held, cfg, epochs, val_every=VAL_EVERY[name])
    best = min(h["val_loss"], key=h["val_loss"].get)
    return {"config": cfg, "best_epochs": best, "score": h["val_loss"][best], "val_loss": h["val_loss"],
            "train_loss": h["train_loss"]}


def train_window_model(name, recs, group, seed, epochs, configs):
    trials = []
    for cfg in configs:
        trials.append(probe_window_model(name, recs, group, seed, epochs, cfg))
        print(cfg, "E* =", trials[-1]["best_epochs"], "held out loss", round(trials[-1]["score"], 5))
    best = min(trials, key=lambda t: t["score"])

    model = new_model(name, recs, best["config"], 1000 * seed + 701)
    hist = fit(model, recs, None, best["config"], best["best_epochs"], schedule_epochs=epochs)
    record = {"config": best["config"], "best_epochs": best["best_epochs"], "val_loss": best["val_loss"],
              "probe_train_loss": best["train_loss"], # same run as val_loss, for the training curve
              "final_train_loss": hist["train_loss"], "sweep": summary(trials)}
    return model.eval(), record


def summary(trials):
    return [{"config": t["config"], "best_epochs": t["best_epochs"], "val_loss": t["score"]} for t in trials]


def main(args):
    t0 = time.time()
    train, val, test = load_split(args.dataset, args.split)
    recs = train + val  # val recordings are training tasks too, selection is done on held out groups
    group = cross_fit_groups(args.dataset, args.split, recs)
    epochs = args.epochs or EPOCHS[args.model]
    configs = sweep_configs(args.model) if args.sweep else [DEFAULTS[args.model]]
    if args.model in WINDOW_MODELS:
        configs = [{**cfg, "prior": args.prior} for cfg in configs] # saved with the config, so evaluate rebuilds the same prior

    if args.model in WINDOW_MODELS:
        model, record = train_window_model(args.model, recs, group, args.seed, epochs, configs)
    else:
        model, record = train_stale_innovation(recs, group, args.seed, epochs, configs)
    record.update(model=args.model, prior=args.prior if args.model in WINDOW_MODELS else None, dataset=args.dataset, split=args.split, seed=args.seed, device=str(DEVICE),
                  seconds=time.time() - t0, params=sum(p.numel() for p in model.parameters()), max_epochs=epochs,
                  train_recordings=len(recs), test_tasks=sorted({r.task for r in test}),
                  groups=[[r.task, int(g)] for r, g in zip(recs, group)])

    out = checkpoint(f"{args.model}/{args.prior}" if args.model in WINDOW_MODELS else args.model, args.dataset, args.split, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(f"{args.model} {out.name}: {record['config']}, E*={record['best_epochs']} ({record['seconds']:.0f}s on {DEVICE})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="stale_innovation", choices=["stale_innovation", *WINDOW_MODELS])
    p.add_argument("--dataset", default="omx", choices=DATASETS)
    p.add_argument("--split", default="fold0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int)  # 150 for stale_innovation, 600 for cfc and gru if not given
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--prior", default="P1", choices=PRIORS) # window models only
    args = p.parse_args()
    if args.model in WINDOW_MODELS and args.dataset.startswith("so101"):
        p.error(f"{args.model} only runs on omx")
    if args.epochs is not None and args.epochs < VAL_EVERY[args.model]:
        # the number of epochs is picked from the held-out checks, so there has to be at least one
        p.error(f"--epochs must be at least {VAL_EVERY[args.model]} for {args.model}: "
                f"the held-out loss is only measured every {VAL_EVERY[args.model]} epochs")
    main(args)
