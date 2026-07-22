from __future__ import annotations

import numpy as np
import pandas as pd


def compute_features(frame: pd.DataFrame, levels: int = 5) -> pd.DataFrame:
    """Compute causal microstructure features using information available at event t."""
    bid, ask = frame["bid_price_1"], frame["ask_price_1"]
    bid_size, ask_size = frame["bid_size_1"], frame["ask_size_1"]
    mid = (bid + ask) / 2
    spread = ask - bid
    total = (bid_size + ask_size).clip(lower=1)
    microprice = (ask * bid_size + bid * ask_size) / total

    out = pd.DataFrame(index=frame.index)
    out["mid"] = mid
    out["spread_bps"] = spread / mid * 10_000
    out["microprice_delta_bps"] = (microprice - mid) / mid * 10_000
    out["top_imbalance"] = (bid_size - ask_size) / total
    for level in range(1, levels + 1):
        bs = frame[f"bid_size_{level}"].astype(float)
        asks = frame[f"ask_size_{level}"].astype(float)
        out[f"imbalance_l{level}"] = (bs - asks) / (bs + asks).clip(lower=1)
        out[f"log_depth_l{level}"] = np.log1p(bs + asks)
    weighted_bid = sum(frame[f"bid_size_{i}"] / i for i in range(1, levels + 1))
    weighted_ask = sum(frame[f"ask_size_{i}"] / i for i in range(1, levels + 1))
    out["weighted_imbalance"] = (weighted_bid - weighted_ask) / (
        weighted_bid + weighted_ask
    ).clip(lower=1)
    returns = np.log(mid).diff()
    out["return_1"] = returns
    out["return_5"] = np.log(mid).diff(5)
    out["realized_vol_20"] = returns.rolling(20, min_periods=20).std()
    out["trade_intensity_20"] = 1.0 / frame["timestamp"].diff().rolling(20).mean().clip(1e-9)
    return out.replace([np.inf, -np.inf], np.nan)


def make_targets(mid: pd.Series, horizon: int, threshold_bps: float) -> pd.DataFrame:
    """Create forward-return regression and {-1,0,1} classification targets."""
    future_return_bps = (mid.shift(-horizon) / mid - 1.0) * 10_000
    label = np.select(
        [future_return_bps < -threshold_bps, future_return_bps > threshold_bps],
        [-1, 1],
        default=0,
    ).astype(float)
    label[future_return_bps.isna()] = np.nan
    return pd.DataFrame({"forward_return_bps": future_return_bps, "label": label})


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"mid", "forward_return_bps", "label", "regime"}
    return [column for column in frame.columns if column not in excluded]

