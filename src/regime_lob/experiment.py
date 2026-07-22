from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from .data import SyntheticLOBConfig, generate_synthetic_lob, load_lob_csv
from .evaluation import classification_metrics, evaluate_by_regime, trading_metrics
from .features import compute_features, feature_columns, make_targets
from .models import (
    TCNClassifier,
    build_logistic,
    build_random_forest,
    fit_tcn,
    make_sequences,
    predict_tcn,
)
from .regimes import CausalRegimeModel
from .split import purged_temporal_split


def _aligned_probabilities(model, x: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(x)
    output = np.full((len(x), 3), 1e-9)
    mapping = {-1: 0, 0: 1, 1: 2}
    classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    for source, label in enumerate(classes):
        output[:, mapping[int(label)]] = raw[:, source]
    return output / output.sum(axis=1, keepdims=True)


def run_experiment(config_path: str | Path, output_dir: str | Path, csv_path: str | None = None):
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data_cfg = config["data"]
    if csv_path:
        raw = load_lob_csv(csv_path, data_cfg["levels"])
    else:
        raw = generate_synthetic_lob(
            SyntheticLOBConfig(data_cfg["n_events"], data_cfg["levels"], seed)
        )
    features = compute_features(raw, data_cfg["levels"])
    targets = make_targets(features["mid"], data_cfg["horizon"], data_cfg["threshold_bps"])
    dataset = pd.concat([features, targets], axis=1).dropna().reset_index(drop=True)
    columns = feature_columns(dataset)
    split_cfg = config["split"]
    split = purged_temporal_split(
        len(dataset),
        split_cfg["train_fraction"],
        split_cfg["validation_fraction"],
        split_cfg["embargo"],
    )
    x = dataset[columns].to_numpy(dtype=np.float64)
    y = dataset["label"].to_numpy(dtype=int)
    returns = dataset["forward_return_bps"].to_numpy()
    regime_model = CausalRegimeModel(random_state=seed).fit(dataset.iloc[split.train])
    regimes = regime_model.predict(dataset)

    models = {
        "logistic": build_logistic(config["models"]["logistic"]["C"]),
        "random_forest": build_random_forest(seed=seed, **config["models"]["random_forest"]),
    }
    probabilities: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(x[split.train], y[split.train])
        probabilities[name] = _aligned_probabilities(model, x[split.test])

    scaler = StandardScaler().fit(x[split.train])
    scaled_x = scaler.transform(x).astype(np.float32)
    length = data_cfg["sequence_length"]
    train_seq = make_sequences(scaled_x, split.train, length)
    validation_seq = make_sequences(scaled_x, split.validation, length)
    test_seq = make_sequences(scaled_x, split.test, length)
    tcn_cfg = config["models"]["tcn"]
    tcn = TCNClassifier(len(columns), tcn_cfg["channels"])
    fit_tcn(
        tcn,
        train_seq,
        y[split.train] + 1,
        validation_seq,
        y[split.validation] + 1,
        epochs=tcn_cfg["epochs"],
        batch_size=tcn_cfg["batch_size"],
        learning_rate=tcn_cfg["learning_rate"],
        seed=seed,
    )
    probabilities["tcn"] = predict_tcn(tcn, test_seq)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(models["logistic"], model_dir / "logistic.joblib")
    joblib.dump(models["random_forest"], model_dir / "random_forest.joblib")
    joblib.dump(scaler, model_dir / "feature_scaler.joblib")
    torch.save(
        {
            "state_dict": tcn.state_dict(),
            "n_features": len(columns),
            "channels": tcn_cfg["channels"],
            "sequence_length": length,
            "class_order": [-1, 0, 1],
        },
        model_dir / "tcn.pt",
    )
    rows = []
    eval_cfg = config["evaluation"]
    for name, probs in probabilities.items():
        row = {"model": name}
        row.update(classification_metrics(y[split.test], probs))
        row.update(trading_metrics(probs, returns[split.test], **eval_cfg))
        rows.append(row)
        evaluate_by_regime(y[split.test], probs, regimes[split.test]).to_csv(
            output / f"regime_metrics_{name}.csv", index=False
        )
    results = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    results.to_csv(output / "metrics.csv", index=False)
    metadata = {
        "seed": seed,
        "n_samples": len(dataset),
        "n_train": len(split.train),
        "n_validation": len(split.validation),
        "n_test": len(split.test),
        "features": columns,
        "data_source": str(csv_path) if csv_path else "synthetic_smoke_test",
        "warning": "Synthetic results are engineering validation, not evidence of market alpha.",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(results["model"], results["balanced_accuracy"], color=["#2563eb", "#14b8a6", "#f59e0b"])
    ax.axhline(1 / 3, color="black", linestyle="--", linewidth=1, label="chance")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Leakage-safe held-out performance (synthetic smoke test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=180)
    plt.close(fig)
    return results
