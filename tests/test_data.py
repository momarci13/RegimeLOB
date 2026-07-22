import numpy as np

from regime_lob.data import SyntheticLOBConfig, generate_synthetic_lob
from regime_lob.features import compute_features, make_targets


def test_synthetic_book_is_valid_and_reproducible():
    cfg = SyntheticLOBConfig(n_events=600, levels=3, seed=7)
    first = generate_synthetic_lob(cfg)
    second = generate_synthetic_lob(cfg)
    assert first.equals(second)
    assert np.all(first["ask_price_1"] > first["bid_price_1"])
    assert np.all(first["bid_size_1"] > 0)


def test_targets_only_use_forward_midprice():
    frame = generate_synthetic_lob(SyntheticLOBConfig(n_events=600))
    features = compute_features(frame)
    targets = make_targets(features["mid"], horizon=10, threshold_bps=0.5)
    expected = (features["mid"].iloc[10] / features["mid"].iloc[0] - 1) * 10_000
    assert np.isclose(targets["forward_return_bps"].iloc[0], expected)
    assert targets["forward_return_bps"].tail(10).isna().all()

