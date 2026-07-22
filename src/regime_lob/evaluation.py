from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss


CLASSES = np.array([-1, 0, 1])


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    prediction = CLASSES[np.argmax(probabilities, axis=1)]
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=CLASSES)),
    }


def trading_metrics(
    probabilities: np.ndarray,
    forward_returns_bps: np.ndarray,
    transaction_cost_bps: float = 0.4,
    confidence_threshold: float = 0.45,
) -> dict[str, float]:
    prediction = CLASSES[np.argmax(probabilities, axis=1)]
    confidence = probabilities.max(axis=1)
    position = np.where(confidence >= confidence_threshold, prediction, 0).astype(float)
    turnover = np.abs(np.diff(position, prepend=0.0))
    pnl = position * forward_returns_bps - turnover * transaction_cost_bps
    std = pnl.std(ddof=1)
    return {
        "mean_pnl_bps": float(pnl.mean()),
        "pnl_std_bps": float(std),
        "event_sharpe": float(pnl.mean() / std) if std > 0 else 0.0,
        "turnover": float(turnover.mean()),
        "participation": float(np.mean(position != 0)),
        "hit_rate_active": float(np.mean(pnl[position != 0] > 0)) if np.any(position != 0) else 0.0,
    }


def evaluate_by_regime(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    regimes: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for regime in np.unique(regimes):
        mask = regimes == regime
        row = {"regime": int(regime), "n": int(mask.sum())}
        row.update(classification_metrics(y_true[mask], probabilities[mask]))
        rows.append(row)
    return pd.DataFrame(rows)

