from pathlib import Path

import pytest

DATA_FOLDER = Path(__file__).parent.parent / "data"

# these tests read the recordings or the delay traces, which are not tracked
NEEDS_DATA = [
    "test_draws_repeat_with_the_seed",
    "test_no_reading_from_the_future",
    "test_training_delays_stay_under_the_cap",
    "test_counts",
    "test_no_motion_on_both_sides_of_a_fold",
    "test_same_files_as_window_dataset",
    "test_so101_leaves_one_payload_out",
    "test_window_shows_no_reading_from_inside_the_gap",
    "test_cache_holds_every_omx_recording",
    "test_every_split_groups_its_training_recordings",
    "test_variant_folds_hold_out_only_variants_with_siblings",
]


def data_is_there():
    raw = DATA_FOLDER / "raw_data"
    rtt = DATA_FOLDER / "rtt_pools.npz"
    return raw.is_dir() and rtt.is_file()


def pytest_collection_modifyitems(config, items):
    if data_is_there():
        return
    skip = pytest.mark.skip(reason="data not found, see the Data section of the README")
    for item in items:
        if item.originalname in NEEDS_DATA:
            item.add_marker(skip)
