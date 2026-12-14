"""Read every run's results into one table.

Format: each run writes one JSON file anywhere under results/, with at least
    dataset: "omx" or "so101"
    split: the held-out part, e.g. "fold0" or "200g"
    seed: the random seed
    scores: {model name: evaluate() output}, i.e. gap -> task -> {"sse", "n"}
and optionally
    prior: "P0", "P1" or "P2" (models without a prior level leave it out)
    scores_long: more scores in the same format, at longer gaps
    params, train_seconds, eval_seconds: the cost of the model
experiments/prior_levels.py and experiments/stale_innovation.py write this format.

How to run (from group-proj-version/): python -m evaluation.results
"""
import json
from pathlib import Path

RESULTS = Path(__file__).parent.parent / "results"


def load_results(folder: Path = RESULTS) -> list[dict]:
    """One row per source, model, prior, dataset, split, seed, gap and task, with that task's sse and n."""
    rows = []
    for path in sorted(folder.rglob("*.json")):
        run = json.loads(path.read_text())
        if "scores" not in run:
            continue # e.g. baselines.json, which pools every fold
        source = path.relative_to(folder).parts[0] # the experiment's folder, e.g. "stale_innovation"
        for scores in (run["scores"], run.get("scores_long", {})):
            for model, by_gap in scores.items():
                for gap, by_task in by_gap.items():
                    for task, score in by_task.items():
                        rows.append({
                            "source": source,
                            "model": model,
                            "prior": run.get("prior"),
                            "dataset": run["dataset"],
                            "split": run["split"],
                            "seed": run["seed"],
                            "gap": int(gap),
                            "task": task,
                            "sse": score["sse"],
                            "n": score["n"],
                        })
    return rows


def rmse(rows: list[dict]) -> float:
    """RMSE in degrees over every frame and joint of the rows."""
    return (sum(r["sse"] for r in rows) / sum(r["n"] for r in rows)) ** 0.5


def main() -> None:
    """Print RMSE by gap for every model, pooled over splits, seeds and tasks."""
    rows = load_results()
    groups = {}
    for r in rows:
        name = (r["dataset"], r["source"], r["model"], r["prior"] or "-")
        groups.setdefault(name, {}).setdefault(r["gap"], []).append(r)

    for dataset in sorted({name[0] for name in groups}):
        names = [name for name in sorted(groups) if name[0] == dataset]
        gaps = sorted({gap for name in names for gap in groups[name]})
        print(f"\n{dataset}: RMSE (degrees)")
        print(f"{'source':>17} {'model':>17} {'prior':>5} " + " ".join(f"{'gap ' + str(g):>8}" for g in gaps))
        for name in names:
            cells = []
            for gap in gaps:
                cells.append(f"{rmse(groups[name][gap]):8.3f}" if gap in groups[name] else f"{'':>8}")
            print(f"{name[1]:>17} {name[2]:>17} {name[3]:>5} " + " ".join(cells))


if __name__ == "__main__":
    main()
