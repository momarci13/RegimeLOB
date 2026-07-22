# RegimeLOB

Research-grade, leakage-aware limit order book forecasting under non-stationarity.

RegimeLOB compares interpretable snapshot baselines with a causal temporal convolutional network,
then asks the question that matters in noisy markets: **when does each model work, and does the
signal survive turnover and transaction costs?**

## Why this project exists

Random train/test splits and cost-free accuracy are misleading for market data. This repository
uses chronological purged splits, train-only preprocessing, explicit regime stratification, and
cost-aware diagnostics. The included synthetic market is a deterministic integration test—not a
claim of profitability.

## Included

- Causal microstructure features over five book levels
- Three-class future mid-price target
- Purged chronological train/validation/test split with embargo
- Train-fitted liquidity/volatility regime clustering
- Balanced logistic regression and random-forest baselines
- Causal temporal convolutional network with validation selection
- Accuracy, macro F1, log loss, turnover, participation, and net-PnL diagnostics
- Per-regime evaluation, tested CLI, and reproducible configuration
- Adapter for normalized real LOB CSV files

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
regime-lob --config configs/demo.yaml --output artifacts/demo
```

The run writes metrics, per-regime tables, metadata, and a comparison plot to `artifacts/demo`.

On Windows systems that have not enabled long paths, PyTorch installation can fail when the
repository itself has a long path. In that case, create the environment at a short location:

```powershell
py -3.11 -m venv C:\rlvenv
& C:\rlvenv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Reproduced demo result

The checked-in synthetic smoke test uses seed 42 and 2,392 untouched test events. Random forest
achieves the best accuracy (0.520) and macro F1 (0.377); logistic regression has marginally higher
balanced accuracy (0.382853 vs. 0.382844). The TCN does not beat the simpler baselines. This is a
useful negative result: model complexity alone does not overcome regime shift and class imbalance.

![Held-out model comparison](artifacts/demo/model_comparison.png)

## Real-data schema

Pass `--csv data/raw/book.csv`. Rows must be time ordered or have a sortable `timestamp`, plus:

```text
timestamp,
bid_price_1, ask_price_1, bid_size_1, ask_size_1,
...,
bid_price_5, ask_price_5, bid_size_5, ask_size_5
```

Raw data is gitignored because most exchange datasets restrict redistribution.

## Leakage controls

1. Splits are chronological, never shuffled.
2. An embargo at least as long as the prediction horizon separates partitions.
3. Scaling, clustering, and model fitting use training rows only.
4. Regime inputs are lagged by one event.
5. Model selection uses validation data; the test set is evaluated once.

## Repository map

```text
configs/                 Reproducible experiment definitions
docs/research_report.md  Research question, hypotheses, design, limitations
src/regime_lob/          Data, features, splits, regimes, models, evaluation
tests/                   Unit tests for causal invariants and interfaces
```

## Interpretation

The synthetic demo proves that the research machinery runs end to end. It does not establish an
edge in real markets. A credible empirical claim requires licensed/reproducible exchange data,
multi-day walk-forward tests, uncertainty estimates robust to serial dependence, and a realistic
execution model. See the [research report](docs/research_report.md) for the planned extension.

## License

MIT
