import os

import pytest

from data import RAW, load_splits

needs_data = pytest.mark.skipif(not os.path.exists(RAW), reason="raw data not in repo")


@needs_data
def test_split_sizes():
    train, valid, test = load_splits()
    assert len(train) == 27690
    assert len(valid) == 11440
    assert len(test) == 2058


@needs_data
def test_duration_is_removed():
    for part in load_splits():
        assert "duration" not in part.columns


@needs_data
def test_target_is_binary():
    train, valid, test = load_splits()
    assert set(train["target"].unique()) == {0, 1}