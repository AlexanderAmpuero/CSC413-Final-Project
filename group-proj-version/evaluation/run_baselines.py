"""The two baselines that need no training, scored as RMSE in degrees on every fold and test gap.

    hold-last: predict the last received position (what P0/P1 give when the model outputs 0)
    dead reckoning: last position + command change since that reading (what P2 gives when the model outputs 0)

The baselines themselves are the Hold and DeadReckoning models in models/baselines.py;
this script only scores them with evaluation/evaluate.py and prints the tables.

NOTE: How to run: (ensure you are in group-proj-version and in .venv)
    python -m evaluation.run_baselines

Running the file directly (python evaluation/run_baselines.py, or VS Code's Run button) fails with
"No module named 'data'".
"""
from data.dataset import FOLDS, TEST_GAPS
from data.recordings import load_omx
from evaluation.evaluate import evaluate, rmse
from models.baselines import DeadReckoning, Hold

BASELINES = {
    "hold-last": Hold(),
    "dead reckoning": DeadReckoning(),
}


def header():
    text = f"{'baseline':16}"
    for gap in TEST_GAPS:
        text += f"{'gap ' + str(gap):>10}"
    return text


def row(name, scores):
    text = f"{name:16}"
    for gap in TEST_GAPS:
        text += f"{rmse(scores, gap):10.3f}"
    return text


def main():
    # Every recording is in exactly one test fold, so pooling the folds covers the whole dataset once.
    # Scores are kept per task, and each task is tested in exactly one fold, so the folds' scores can simply be merged.
    pooled = {}
    for name in BASELINES:
        pooled[name] = {gap: {} for gap in TEST_GAPS}

    for fold in range(len(FOLDS)):
        train, val, test = load_omx(fold) # the baselines need no training, so only test is used
        print(f"\nFold {fold}: test on {', '.join(FOLDS[fold])}  ({len(test)} recordings)")
        print(header())

        for name, model in BASELINES.items():
            scores = evaluate(model, test, list(TEST_GAPS))
            print(row(name, scores))
            for gap in TEST_GAPS:
                pooled[name][gap].update(scores[gap])

    print("\nAll folds pooled (every window of every recording, once)")
    print(header())
    for name in BASELINES:
        print(row(name, pooled[name]))


if __name__ == "__main__":
    main()