"""The two baselines that need no training, scored as RMSE in degrees on every fold and test gap.

    hold-last: predict the last received position (what P0/P1 give when the model outputs 0)
    dead reckoning: last position + command change since that reading (what P2 gives when the model outputs 0)

The baselines themselves are the Hold and DeadReckoning models in models/baselines.py;
this script only scores them with evaluation/evaluate.py, prints the tables,
and writes the numbers to results/baselines/baselines.json for later scripts to load.

NOTE: How to run: (ensure you are in group-proj-version and in .venv)
    python -m evaluation.run_baselines | tee results/baselines/REPORT.txt

The "| tee results/baselines/REPORT.txt" part shows the tables in the terminal and also saves them to
REPORT.txt, the readable report. Leave it out to only see the tables.

Running the file directly (python evaluation/run_baselines.py, or VS Code's Run button) fails with
"No module named 'data'".
"""
import json
from pathlib import Path

from data.dataset import FOLDS, TEST_GAPS
from data.recordings import load_omx
from evaluation.evaluate import evaluate, rmse
from models.baselines import DeadReckoning, Hold

BASELINES = {
    "hold-last": Hold(),
    "dead reckoning": DeadReckoning(),
}

OUT = Path(__file__).parent.parent / "results" / "baselines"  # same layout as results/stale_innovation/


def print_table(title, values, sign=False):
    """Print a title, then one row per baseline and one column per gap.

    values: baseline name -> {gap: number in degrees}. sign=True writes a + in front of positive numbers.
    """
    number = "{:+10.3f}" if sign else "{:10.3f}"
    print(f"\n{title}")
    print(f"{'baseline':16}" + "".join(f"{'gap ' + str(gap):>10}" for gap in TEST_GAPS))
    for name, by_gap in values.items():
        print(f"{name:16}" + "".join(number.format(by_gap[gap]) for gap in TEST_GAPS))


def main():
    # Every recording is in exactly one test fold, so pooling the folds covers the whole dataset once.
    # Scores are kept per task, and each task is tested in exactly one fold, so the folds' scores can simply be merged.
    pooled = {}
    fold_rmse = {}
    for name in BASELINES:
        pooled[name] = {gap: {} for gap in TEST_GAPS}
        fold_rmse[name] = {}

    for fold in range(len(FOLDS)):
        train, val, test = load_omx(fold) # the baselines need no training, so only test is used
        for name, model in BASELINES.items():
            scores = evaluate(model, test, list(TEST_GAPS))
            fold_rmse[name][fold] = {gap: rmse(scores, gap) for gap in TEST_GAPS}
            for gap in TEST_GAPS:
                pooled[name][gap].update(scores[gap])
        by_baseline = {name: fold_rmse[name][fold] for name in BASELINES}
        print_table(f"Fold {fold}: test on {', '.join(FOLDS[fold])}  ({len(test)} recordings)", by_baseline)

    pooled_rmse = {}
    extra_error = {}
    for name in BASELINES:
        pooled_rmse[name] = {gap: rmse(pooled[name], gap) for gap in TEST_GAPS}
        extra_error[name] = {gap: pooled_rmse[name][gap] - pooled_rmse[name][0] for gap in TEST_GAPS}

    print_table("All folds pooled (every window of every recording, once)", pooled_rmse)
    print_table("Extra error from the dropout, pooled: RMSE at each gap minus RMSE at gap 0", extra_error, sign=True)

    save(pooled, pooled_rmse, extra_error, fold_rmse)


def save(pooled, pooled_rmse, extra_error, fold_rmse):
    """Write results/baselines/baselines.json. For each baseline:

        rmse: pooled RMSE in degrees per gap
        extra_error: how much a gap adds to the error, rmse(gap) - rmse(0) (the proposal's main measure)
        fold_rmse: RMSE per fold and gap
        scores: the raw squared-error sums and counts per gap and task, so any table can be recomputed later
    """
    result = {
        "gaps": list(TEST_GAPS),
        "folds": [list(fold) for fold in FOLDS],
        "baselines": {},
    }
    for name in BASELINES:
        result["baselines"][name] = {
            "rmse": pooled_rmse[name],
            "extra_error": extra_error[name],
            "fold_rmse": fold_rmse[name],
            "scores": pooled[name],
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
