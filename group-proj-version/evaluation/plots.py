"""Figures and the cost table for the paper, from every saved evaluation (results/evaluation/omx/*.json).

evaluation/evaluate.py runs this after scoring; on its own: python -m evaluation.plots
Writes results/figures/{extra_error, cell_vs_prior, per_task, loss_curves}.pdf and results/figures/cost_table.tex (booktabs).

Errors are pooled over every fold and seed. Error bars are 95% intervals from resampling test tasks
(not windows, which overlap). Colour: hue is the cell (CfC blue, GRU orange), lightness the prior (P0 light, P2 dark).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data.dataset import FOLDS, MAX_TRAIN_GAP, family

RESULTS = Path(__file__).parent.parent / "results"
OUT = RESULTS / "figures"
GAPS = {"full": 0, "gap24": 24, "gap48": 48, "gap72": 72, "gap100": 100, "gap150": 150} # condition -> frames without a reading
GAP = 72 # the longest test gap in the proposal

# model name in the scores -> label, in drawing order
LABELS = {
    "hold": "hold-last", "dead_reckoning": "dead reckoning", "smith": "Smith", "kalman": "Kalman",
    "stale_innovation": "stale innovation",
    "cfc_P0": "CfC P0", "cfc_P1": "CfC P1", "cfc_P2": "CfC P2",
    "gru_P0": "GRU P0", "gru_P1": "GRU P1", "gru_P2": "GRU P2",
}
COLOURS = {
    "hold-last": "#9c9c9c", "dead reckoning": "#666666", "Smith": "#c2c2c2", "Kalman": "#6a4ce2",
    "stale innovation": "#00b894",
    "CfC P0": "#84b9f3", "CfC P1": "#257de0", "CfC P2": "#0f4a96",
    "GRU P0": "#f59b6b", "GRU P1": "#e0591a", "GRU P2": "#9e3a0b",
}
LINES = ["hold-last", "dead reckoning", "Kalman", "stale innovation"] # the models without a prior level in the figures

sns.set_theme(context="paper", style="ticks", rc={"axes.spines.top": False, "axes.spines.right": False})


def load(dataset: str = "omx") -> tuple[pd.DataFrame, list[dict]]:
    """One row per model, gap and task, summed over every split and seed; and every saved evaluation."""
    runs = [json.loads(path.read_text()) for path in sorted((RESULTS / "evaluation" / dataset).glob("*.json"))]
    rows = []
    for run in runs:
        for name, by_condition in run["scores"].items():
            for condition, by_task in by_condition.items():
                if name in LABELS and condition in GAPS:
                    for task, score in by_task.items():
                        rows.append({"label": LABELS[name], "gap": GAPS[condition], "task": task, **score})
    errors = pd.DataFrame(rows).groupby(["label", "gap", "task"], as_index=False).sum(numeric_only=True)
    return errors, runs


def rmse(df: pd.DataFrame) -> float:
    return np.sqrt(df["sse"].sum() / df["n"].sum())


def interval(tasks: pd.DataFrame, draws: int = 2000) -> np.ndarray:
    """95% interval of the RMSE, resampling tasks."""
    sse, n = tasks["sse"].to_numpy(), tasks["n"].to_numpy()
    pick = np.random.default_rng(0).integers(len(sse), size=(draws, len(sse)))
    return np.percentile(np.sqrt(sse[pick].sum(1) / n[pick].sum(1)), [2.5, 97.5])


def order(labels) -> list[str]:
    return [label for label in LABELS.values() if label in set(labels)]


def extra_error(errors: pd.DataFrame) -> None:
    """The proposal's measure: how much error each gap adds over no dropout (gap 0)."""
    shown = errors[errors["label"].isin(LINES) | errors["label"].str.contains(" P")]
    table = shown.groupby(["label", "gap"]).apply(rmse).unstack("gap")
    extra = table.sub(table[0], axis=0).reset_index().melt(id_vars="label", value_name="extra")

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    sns.lineplot(extra, x="gap", y="extra", hue="label", hue_order=order(extra["label"]), palette=COLOURS,
                 marker="o", linewidth=2, ax=ax)
    ax.axvline(MAX_TRAIN_GAP, color="#c2c2c2", linestyle=":")
    ax.text(MAX_TRAIN_GAP + 1, ax.get_ylim()[1], "longest training gap", va="top", fontsize=8, color="#666666")
    ax.set(xticks=sorted(extra["gap"].unique()), xlabel="Dropout length (frames, 17 ms each)",
           ylabel="Extra error over gap 0 (degrees)")
    sns.move_legend(ax, "upper left", title=None, frameon=False)
    fig.savefig(OUT / "extra_error.pdf", bbox_inches="tight")


def cell_vs_prior(errors: pd.DataFrame) -> None:
    """RMSE at the longest proposal gap for every cell and prior level, with the reference models as lines."""
    at_gap = errors[errors["gap"] == GAP]
    bars = [label for label in order(at_gap["label"]) if " P" in label]
    if not bars:
        return # no window model evaluated yet

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for x, label in enumerate(bars):
        tasks = at_gap[at_gap["label"] == label]
        low, high = interval(tasks)
        ax.bar(x, rmse(tasks), color=COLOURS[label], width=0.8)
        ax.errorbar(x, rmse(tasks), [[rmse(tasks) - low], [high - rmse(tasks)]], color="#191919", capsize=3)
    for label in order(at_gap["label"]):
        if label in LINES[1:]: # hold-last is off the scale
            value = rmse(at_gap[at_gap["label"] == label])
            ax.axhline(value, color=COLOURS[label], linestyle="--", linewidth=1, label=f"{label} ({value:.1f})")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_xticks(range(len(bars)), bars)
    ax.set(ylabel=f"RMSE at gap {GAP} (degrees)")
    fig.savefig(OUT / "cell_vs_prior.pdf", bbox_inches="tight")


def per_task(errors: pd.DataFrame) -> None:
    """RMSE at the longest proposal gap for every test task (grouped by fold) and model."""
    at_gap = errors[(errors["gap"] == GAP) & (errors["label"] != "hold-last")]
    table = at_gap.assign(rmse=np.sqrt(at_gap["sse"] / at_gap["n"])).pivot(index="task", columns="label", values="rmse")
    fold = {task: [family(task) in f for f in FOLDS].index(True) for task in table.index}
    table = table.loc[sorted(table.index, key=lambda task: (fold[task], task)), order(table.columns)]

    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(table.columns), 0.22 * len(table) + 1))
    sns.heatmap(table, annot=True, fmt=".1f", cmap="Blues", annot_kws={"fontsize": 7},
                cbar_kws={"label": f"RMSE at gap {GAP} (degrees)", "shrink": 0.6}, ax=ax)
    folds = [fold[task] for task in table.index]
    ax.hlines([i for i in range(1, len(folds)) if folds[i] != folds[i - 1]], *ax.get_xlim(), color="white", linewidth=3)
    ax.set(xlabel="", ylabel="")
    fig.savefig(OUT / "per_task.pdf", bbox_inches="tight")


def cost_table(errors: pd.DataFrame, runs: list[dict]) -> None:
    """Size and time per prediction of every model, measured while it was scored, next to its error at GAP."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Cost of each model: parameters, time per prediction on one CPU while scoring, and RMSE at gap {GAP}.}}",
        r"\label{tab:cost}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        rf"Model & Parameters & Time per prediction ($\mu$s) & RMSE at gap {GAP} ($^\circ$) \\",
        r"\midrule",
    ]
    for name, label in LABELS.items():
        timed = [run for run in runs if name in run.get("cost", {})]
        if not timed:
            continue
        seconds = sum(run["cost"][name]["seconds"] for run in timed)
        predictions = sum(run["cost"][name]["predictions"] for run in timed)
        error = rmse(errors[(errors["label"] == label) & (errors["gap"] == GAP)])
        lines.append(f"{label} & {timed[0]['cost'][name]['params']:,} & {1e6 * seconds / predictions:.2f} & {error:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "cost_table.tex").write_text("\n".join(lines) + "\n")


def loss_curves() -> None:
    """Training and validation loss of the window models' epoch-picking runs, mean over every fold and seed."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharex=True)
    drawn = False
    for ax, prior in zip(axes, ("P0", "P1", "P2")):
        for cell, name in (("cfc", "CfC"), ("gru", "GRU")):
            paths = sorted((RESULTS / cell / prior / "omx").glob("*.json"))
            runs = [run for run in (json.loads(path.read_text()) for path in paths) if "probe_train_loss" in run]
            if not runs:
                continue
            colour = COLOURS[f"{name} {prior}"]
            epochs = min(len(run["probe_train_loss"]) for run in runs)
            train = np.mean([run["probe_train_loss"][:epochs] for run in runs], axis=0)
            val = pd.DataFrame([run["val_loss"] for run in runs]).mean() # epoch -> mean validation loss
            ax.plot(np.arange(1, epochs + 1), train, color=colour, label=f"{name} training")
            ax.plot(val.index.astype(int), val.to_numpy(), "--", marker="o", markersize=3, color=colour, label=f"{name} validation")
            ax.axvline(np.mean([run["best_epochs"] for run in runs]), color=colour, linestyle=":", linewidth=1)
            drawn = True
        ax.set(title=prior, xlabel="Epoch", yscale="log")
    if not drawn:
        plt.close(fig)
        return # no window model trained yet
    axes[0].set_ylabel("MSE (rad$^2$)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(OUT / "loss_curves.pdf", bbox_inches="tight")


def main() -> None:
    errors, runs = load()
    OUT.mkdir(parents=True, exist_ok=True)
    extra_error(errors)
    cell_vs_prior(errors)
    per_task(errors)
    cost_table(errors, runs)
    loss_curves()
    print(f"Figures and cost table written to {OUT}")


if __name__ == "__main__":
    main()
