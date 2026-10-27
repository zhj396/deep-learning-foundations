"""Sentence-pair split sizes and reproducibility."""

import pytest

from split import shuffle_split


@pytest.mark.parametrize("size", [0, 1])
def test_split_requires_nonempty_training_set(size):
    pairs = [(str(i), str(i)) for i in range(size)]

    with pytest.raises(ValueError, match="nonempty training split"):
        shuffle_split(pairs, seed=42)


@pytest.mark.parametrize("size,counts", [
    (2, (1, 0, 1)),
    (39, (37, 0, 2)),
    (40, (38, 1, 1)),
    (100, (95, 2, 3)),
])
def test_split_rounding_and_determinism(size, counts):
    pairs = [(f"en {i}", f"pt {i}") for i in range(size)]
    train, valid, test = shuffle_split(pairs, seed=42)

    assert (len(train), len(valid), len(test)) == counts
    assert sorted(train + valid + test) == sorted(pairs)
    assert (train, valid, test) == shuffle_split(pairs, seed=42)
