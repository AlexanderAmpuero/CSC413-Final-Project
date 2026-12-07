"""Kalman filter baseline (based on proposal Section 4.1.2).

What it does
    Predicts the positions of joints 1-4, 100 ms ahead, while sensor readings are missing.
    No neural network: a classical filter that the learned models must beat.

How it works (Sinopoli et al., 2004, Kalman filtering with intermittent observations)
    Each frame of the 2-second input window:
        reading arrived -> PREDICT, then UPDATE (blend the reading with the prediction)
        reading lost -> PREDICT only (uncertainty grows)
    After the last frame, PREDICT 6 more frames to reach the target time.

Motion model, per joint
    State x = [q, v]: position and change in position per frame.
        v[k+1] = phi * v[k] + kappa * (c[k - d] - offset - q[k])
        q[k+1] = q[k] + v[k+1]
    c: command, d: command delay in frames, phi: momentum, kappa: how strongly the joint follows the command,
    offset: command minus position at the last reading (e.g. sag under gravity).

Fitted on training data only
    d, phi, kappa, and the noise covariances Q and R.
"""
import numpy as np

from data.dataset import CMD, HISTORY, HORIZON, POS, TEST_GAPS, load_fold


def fit(train):
    """Fit the motion model and noise for each joint, on training data only."""


def kalman_filter(windows, gap, params):
    """Predict joints 1-4 at t + 6 frames for each window, with the last `gap` frames missing."""


if __name__ == "__main__":
    # For each fold: fit on train, then report RMSE in degrees at each test dropout length.
    pass
