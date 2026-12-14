"""Test error of any Model at each dropout length."""
import numpy as np

from data.dataset import HORIZON
from data.recordings import Recording
from models.base import Model

Scores = dict[int, dict[str, dict[str, float]]]  # gap -> task -> {"sse": degrees^2, "n": count}


def eval_frames(rec: Recording, max_gap: int) -> np.ndarray:
    """Frames scored at every gap; the same frames as dataset.Windows when max_gap = max(TEST_GAPS)."""
    return np.arange(max_gap, len(rec.pos) - HORIZON)


def evaluate(model: Model, recordings: list[Recording], gaps: list[int]) -> Scores:
    model.eval()
    scores: Scores = {gap: {} for gap in gaps}
    for rec in recordings:
        t = eval_frames(rec, max(gaps))
        for gap in gaps:
            last_seen = np.repeat((t - gap)[:, None], rec.pos.shape[1], axis=1)
            error = np.degrees(model.predict(rec, t, last_seen) - rec.pos[t + HORIZON])
            task = scores[gap].setdefault(rec.task, {"sse": 0.0, "n": 0})
            task["sse"] += float((error**2).sum())
            task["n"] += error.size
    return scores


def rmse(scores: Scores, gap: int) -> float:
    """RMSE in degrees over every scored frame and joint."""
    tasks = scores[gap].values()
    return (sum(t["sse"] for t in tasks) / sum(t["n"] for t in tasks)) ** 0.5
