import numpy as np

from regime_lob.evaluation import classification_metrics, trading_metrics


def test_metrics_are_finite():
    y = np.array([-1, 0, 1, 1])
    probabilities = np.array(
        [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7], [0.2, 0.2, 0.6]]
    )
    metrics = classification_metrics(y, probabilities)
    metrics.update(trading_metrics(probabilities, np.array([-1.0, 0.0, 1.0, 0.5])))
    assert all(np.isfinite(value) for value in metrics.values())

