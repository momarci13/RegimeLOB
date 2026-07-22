from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticLOBConfig:
    n_events: int = 12_000
    levels: int = 5
    seed: int = 42
    tick_size: float = 0.01


def generate_synthetic_lob(config: SyntheticLOBConfig) -> pd.DataFrame:
    """Generate a causal, non-stationary LOB stream with known latent regimes.

    The generator is intentionally transparent: order-flow imbalance predicts the next
    efficient-price innovation, while persistence, volatility, and spread change at
    deterministic regime boundaries. It is a smoke-test dataset, not market evidence.
    """
    if config.n_events < 500:
        raise ValueError("n_events must be at least 500")
    rng = np.random.default_rng(config.seed)
    n, levels = config.n_events, config.levels
    boundaries = np.array([0, int(n * 0.35), int(n * 0.68), n])
    latent_regime = np.zeros(n, dtype=int)
    latent_regime[boundaries[1] : boundaries[2]] = 1
    latent_regime[boundaries[2] :] = 2
    persistence = np.array([0.72, -0.25, 0.35])
    volatility = np.array([0.0035, 0.009, 0.0055])
    base_spread_ticks = np.array([1.0, 2.5, 1.5])

    imbalance = np.zeros(n)
    innovations = rng.normal(size=n)
    for t in range(1, n):
        regime = latent_regime[t]
        imbalance[t] = (
            persistence[regime] * imbalance[t - 1]
            + np.sqrt(max(1 - persistence[regime] ** 2, 0.05)) * innovations[t]
        )
    imbalance = np.tanh(imbalance)

    mid = np.empty(n)
    mid[0] = 100.0
    for t in range(1, n):
        regime = latent_regime[t]
        drift = 0.006 * imbalance[t - 1]
        mid[t] = max(1.0, mid[t - 1] + drift + volatility[regime] * rng.normal())

    data: dict[str, np.ndarray] = {
        "timestamp": np.arange(n, dtype=np.int64),
        "latent_regime": latent_regime,
    }
    spread_ticks = np.maximum(
        1.0, base_spread_ticks[latent_regime] + rng.normal(0, 0.25, size=n)
    )
    for level in range(1, levels + 1):
        distance = (spread_ticks / 2 + level - 1) * config.tick_size
        data[f"bid_price_{level}"] = mid - distance
        data[f"ask_price_{level}"] = mid + distance
        depth_scale = 75 + 18 * level
        bid_intensity = depth_scale * np.exp(0.75 * imbalance)
        ask_intensity = depth_scale * np.exp(-0.75 * imbalance)
        data[f"bid_size_{level}"] = rng.poisson(np.clip(bid_intensity, 1, None)) + 1
        data[f"ask_size_{level}"] = rng.poisson(np.clip(ask_intensity, 1, None)) + 1
    return pd.DataFrame(data)


def load_lob_csv(path: str | Path, levels: int = 5) -> pd.DataFrame:
    """Load a normalized LOB CSV and validate the expected top-N-level schema."""
    frame = pd.read_csv(path)
    required = ["timestamp"]
    for level in range(1, levels + 1):
        required.extend(
            [
                f"bid_price_{level}",
                f"ask_price_{level}",
                f"bid_size_{level}",
                f"ask_size_{level}",
            ]
        )
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return frame

