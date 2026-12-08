"""Tables and figures from results/stale_innovation/fold*_seed*.json. From group-proj-version/:

    python -m experiments.report

Writes REPORT.md, curves.png and gain.png next to the run files.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent.parent / "results" / "stale_innovation"
NAMES = {
    "hold": "Hold last reading",
    "dead_reckoning": "Dead reckoning",
    "smith": "Smith predictor",
    "open_loop": "Anchor only (g = 0)",
    "neural_smith": "Anchor, unit gain (g = 1)",
    "stale_innovation": "Anchor, fitted gain (ours)",
}


def pooled_rmse(runs: list[dict], name: str, gap: int, fold: int | None = None, key: str = "scores") -> tuple[float, float]:
    """Mean and standard deviation over seeds of the RMSE (degrees) pooled over test frames and joints."""
    per_seed = []
    for seed in sorted({r["seed"] for r in runs}):
        tasks = [t for r in runs if r["seed"] == seed and fold in (None, r["fold"]) for t in r[key][name][str(gap)].values()]
        per_seed.append((sum(t["sse"] for t in tasks) / sum(t["n"] for t in tasks)) ** 0.5)
    return np.mean(per_seed), np.std(per_seed)


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("fold*_seed*.json"))]
    assert runs, f"no run files in {OUT}"
    folds, seeds, gaps = sorted({r["fold"] for r in runs}), sorted({r["seed"] for r in runs}), runs[0]["gaps"]
    missing = [(f, s) for f in folds for s in seeds if not any(r["fold"] == f and r["seed"] == s for r in runs)]
    assert not missing, f"missing (fold, seed) runs: {missing}"
    ms = 1000 * runs[0]["frame_seconds"]
    trained = ("open_loop", "neural_smith", "stale_innovation")

    def table(fold: int | None = None, gaps: list[int] = gaps, key: str = "scores") -> list[str]:
        rows = ["| Predictor | " + " | ".join(f"{g} frames ({g * ms:.0f} ms)" for g in gaps) + " |", "|---|" + "---|" * len(gaps)]
        for name, label in NAMES.items():
            cells = []
            for g in gaps:
                mean, std = pooled_rmse(runs, name, g, fold, key)
                cells.append(f"{mean:.3f} ± {std:.3f}" if name in trained and len(seeds) > 1 else f"{mean:.3f}")
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
        return rows

    lines = [
        "# Stale-innovation predictor: results",
        "",
        f"Folds {folds}, seeds {seeds}. RMSE in degrees of joints 1-4, {runs[0]['frame_seconds'] * 6 * 1000:.0f} ms ahead, over every test frame.",
        "Columns are the dropout length (age of the newest reading). ± is the standard deviation over seeds.",
        "",
        "## All folds pooled",
        "",
        *table(),
        "",
        "## All folds pooled, longer dropouts",
        "",
        f"Scored from frame {max(runs[0]['long_gaps'])} of each recording, so on fewer frames than the table above. The two tables are not comparable.",
        "",
        *table(gaps=runs[0]["long_gaps"], key="scores_long"),
    ]
    for f in folds:
        tasks = next(r["test_tasks"] for r in runs if r["fold"] == f)
        lines += ["", f"## Fold {f}", "", "Test tasks: " + ", ".join(tasks), "", *table(f)]
    lines += [
        "",
        "## Training cost",
        "",
        "One run = 4 cross-fitting anchors + the final anchor, the gain fit and the test.",
        "",
        "| Fold | Parameters | Epochs chosen (max) | Seconds per run, mean over seeds | Device |",
        "|---|---|---|---|---|",
    ]
    for f in folds:
        rs = [r for r in runs if r["fold"] == f]
        lines.append(f"| {f} | {rs[0]['params']:,} | {', '.join(str(r['best_epochs']) for r in rs)} ({rs[0]['max_epochs']}) | {np.mean([r['seconds'] for r in rs]):.0f} | {rs[0]['device']} |")
    lines += ["", f"Total: {sum(r['seconds'] for r in runs) / 60:.1f} minutes for {len(runs)} runs.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(folds), figsize=(3.2 * len(folds), 3), sharey=True, squeeze=False)
    for ax, f in zip(axes[0], folds):
        r = next(r for r in runs if r["fold"] == f and r["seed"] == seeds[0])
        ax.plot(range(1, r["max_epochs"] + 1), np.mean(r["cv_train_loss"], axis=0), label="training (mean of 4 cross-fits)")
        ax.plot([int(e) for e in r["val_loss"]], list(r["val_loss"].values()), "o-", ms=3, label="held-out motions")
        ax.axvline(r["best_epochs"], color="gray", ls=":", label="chosen epoch count")
        ax.set(title=f"Fold {f}", xlabel="epoch", yscale="log")
    axes[0][0].set_ylabel("loss (scaled tracking error$^2$)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.5, 3))
    gain = np.mean([r["gain"] for r in runs], axis=0)
    age_ms = np.arange(len(gain)) * ms
    for j in range(gain.shape[1]):
        ax.plot(age_ms, gain[:, j], label=f"joint {j + 1}")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set(xlabel="age of the reading (ms)", ylabel="gain g", ylim=(0, 1.02))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "gain.png", dpi=150)


if __name__ == "__main__":
    main()
