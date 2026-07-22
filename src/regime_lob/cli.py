from __future__ import annotations

import argparse

from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Regime-aware LOB forecasting benchmark")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--output", default="artifacts/demo")
    parser.add_argument("--csv", default=None, help="Optional normalized real LOB CSV")
    args = parser.parse_args()
    results = run_experiment(args.config, args.output, args.csv)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

