"""Levels of the dead-reckoning prior (proposal: "Prior levels: cell or prior?").

A prior decides two things for a window model (models/window_model.py):
    inputs: how many of the 26 window columns of data/dataset.py make_window the network sees
    anchor: the prediction the network corrects; the network learns target - anchor

P0 (no prior): no command change as input, predicts the change since the last reading
P1 (prior as input): command change as input, predicts the change since the last reading
P2 (prior in the prediction): command change as input, predicts a correction to dead reckoning
"""
from dataclasses import dataclass

from models.base import Model
from models.baselines import DeadReckoning, Hold

NO_COMMAND_CHANGE = 22 # 20 channels, reading age, reading received
ALL_COLUMNS = 26 # plus the command change since the last reading (4)


@dataclass(frozen=True)
class Prior:
    name: str
    inputs: int # the network sees window columns [0, inputs)
    anchor: Model # needs no fitting: anchor.predict(rec, t, gap) is the prediction before the network


PRIORS = {
    "P0": Prior("P0", NO_COMMAND_CHANGE, Hold()),
    "P1": Prior("P1", ALL_COLUMNS, Hold()),
    "P2": Prior("P2", ALL_COLUMNS, DeadReckoning()),
}
