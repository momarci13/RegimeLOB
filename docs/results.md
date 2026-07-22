# Reproduced demo results

The end-to-end smoke test was run with `configs/demo.yaml`, seed 42, and 12,000 generated events.
After feature warm-up, label truncation, purging, and embargo, the untouched test partition contains
2,392 events.

| Model | Accuracy | Balanced accuracy | Macro F1 | Log loss | Mean net PnL (bps/event) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.4482 | **0.382853** | 0.3712 | 1.0885 | 0.0131 |
| Random forest | **0.5205** | 0.382844 | **0.3771** | **1.0121** | **0.1487** |
| TCN | 0.3658 | 0.3180 | 0.2873 | 1.1188 | -0.0568 |

The random forest leads on accuracy, macro F1, log loss, and the illustrative cost-aware diagnostic.
Logistic regression narrowly leads on balanced accuracy. The TCN is poorly calibrated and mostly
abstains at the configured confidence threshold. This rejects the simplistic hypothesis that a
sequence model must outperform snapshot baselines.

These measurements come from a synthetic process designed to exercise the pipeline. The PnL column
is a diagnostic—not evidence of tradable alpha—and its event-level Sharpe value is deliberately not
annualized. The next empirical milestone is a multi-day, multi-instrument walk-forward study on real
exchange data with block-bootstrap confidence intervals.
