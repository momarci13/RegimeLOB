from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def purged_temporal_split(
    n_samples: int,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    embargo: int = 20,
) -> TemporalSplit:
    """Chronological split with gaps that prevent overlapping forward labels."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be in (0, 1)")
    train_end = int(n_samples * train_fraction)
    validation_end = int(n_samples * (train_fraction + validation_fraction))
    if validation_end >= n_samples or train_end <= embargo:
        raise ValueError("invalid fractions or embargo for dataset size")
    train = np.arange(0, train_end - embargo)
    validation = np.arange(train_end, validation_end - embargo)
    test = np.arange(validation_end, n_samples)
    return TemporalSplit(train=train, validation=validation, test=test)

