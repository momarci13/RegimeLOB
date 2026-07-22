from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def build_logistic(c: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=c, max_iter=1_000, class_weight="balanced")),
        ]
    )


def build_random_forest(n_estimators: int = 200, max_depth: int = 8, seed: int = 42):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


class TCNClassifier(nn.Module):
    def __init__(self, n_features: int, channels: int = 32, n_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=2, dilation=1),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Remove right padding after each causal convolution before pooling.
        h = self.network[0](x.transpose(1, 2))[..., : x.shape[1]]
        h = self.network[1](h)
        h = self.network[2](h)[..., : x.shape[1]]
        h = self.network[3](h)
        return self.head(self.network[4](h).squeeze(-1))


def make_sequences(x: np.ndarray, indices: np.ndarray, length: int) -> np.ndarray:
    sequences = []
    for idx in indices:
        start = max(0, idx - length + 1)
        window = x[start : idx + 1]
        if len(window) < length:
            padding = np.repeat(window[[0]], length - len(window), axis=0)
            window = np.concatenate([padding, window], axis=0)
        sequences.append(window)
    return np.asarray(sequences, dtype=np.float32)


def fit_tcn(
    model: TCNClassifier,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> TCNClassifier:
    torch.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y).long()),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    counts = np.bincount(train_y, minlength=3)
    weights = len(train_y) / np.maximum(counts, 1)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.mean(), dtype=torch.float32))
    val_x = torch.from_numpy(validation_x)
    val_y = torch.from_numpy(validation_y).long()
    best_loss, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = criterion(model(val_x), val_y).item()
        if loss < best_loss:
            best_loss, best_state = loss, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_tcn(model: TCNClassifier, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()

