import numpy as np
import pytest
from qfl.data.splits import ClientDatasetSplit, split_train_val_test


def test_group_split_is_reproducible_and_has_no_writer_leakage():
    x = np.arange(60).reshape(30, 2); y = np.arange(30) % 2; writers = np.repeat(np.arange(10), 3)
    left = split_train_val_test("c", x, y, writer_ids=writers, seed=7, val_fraction=.2, test_fraction=.2)
    right = split_train_val_test("c", x, y, writer_ids=writers, seed=7, val_fraction=.2, test_fraction=.2)
    assert np.array_equal(left.indices_train, right.indices_train)
    assert not set(left.writer_ids_train) & set(left.writer_ids_test)


def test_explicit_index_leakage_fails():
    empty = np.empty((0, 1)); labels = np.empty(0)
    with pytest.raises(ValueError, match="Index leakage"):
        ClientDatasetSplit("c", empty, labels, empty, labels, empty, labels, indices_train=np.array([1]), indices_val=np.array([1]))
