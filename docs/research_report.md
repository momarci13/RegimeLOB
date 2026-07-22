# Regime-Aware Limit Order Book Forecasting

## Research question

Can causal regime information and sequence models improve short-horizon mid-price direction
forecasting after temporal leakage, transaction costs, and distribution shift are accounted for?

## Hypotheses

1. Order-flow imbalance contains short-lived predictive information.
2. Model ranking changes across volatility/liquidity regimes.
3. A temporal convolutional network can exploit paths unavailable to snapshot baselines, but its
   additional complexity will not necessarily dominate after costs.

## Experimental design

The benchmark compares balanced logistic regression, a random forest, and a causal temporal
convolutional network. Labels are future mid-price returns thresholded into down, stationary, and
up classes. All splits are chronological. Purging and embargo prevent forward-label windows from
crossing split boundaries. Feature scaling and regime clustering are fitted on the training period
only.

The bundled generator creates a known non-stationary process for deterministic integration tests.
Its results validate the pipeline and must not be interpreted as evidence of real trading alpha.
The same runner accepts normalized real event-level LOB data via `--csv`.

## Metrics

Primary statistical metrics are balanced accuracy, macro F1, and multiclass log loss. Economic
diagnostics include turnover, participation, hit rate, average net return in basis points, and an
unannualized event-level return-to-risk ratio. Results are also stratified by train-fitted regimes.

## Limitations and next experiment

Synthetic market dynamics are dramatically simpler than a live exchange. Overlapping horizons
make observations dependent, so conventional IID confidence intervals would be invalid. The next
credible stage is repeated walk-forward evaluation on multiple instruments/days, block-bootstrap
uncertainty intervals, and latency-aware execution simulation using real top-of-book events.

