"""NSL-KDD data loading and efficient preprocessing.

The preprocessing here is fit on the training split only, so categorical
levels and scaling statistics never leak from the test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

CATEGORICAL = ["protocol_type", "service", "flag"]
TARGET = "attack_flag"
# Metadata, not a traffic measurement: keeping it would leak the answer.
LEAKY = ["difficulty_level"]


def load_raw(path: str | Path, columns: Iterable[str] = COLUMNS) -> pd.DataFrame:
    """Load a KDDTrain+/KDDTest+ file and add the binary target."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download NSL-KDD into NSLKDDdataset/ "
            "(see README) or use src.nslkdd.synthetic_frame() for a demo."
        )
    df = pd.read_csv(path, names=list(columns))
    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in the NSL-KDD file")
    df[TARGET] = (df["label"].astype(str).str.lower() != "normal").astype(np.int8)
    return df


def feature_frame(df: pd.DataFrame, engineer: bool = False) -> pd.DataFrame:
    """Return only the traffic features (no label, target, or leaky metadata)."""
    drop = ["label", TARGET, *LEAKY]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    return engineer_features(X) if engineer else X


LOG_COLUMNS = [
    "duration", "src_bytes", "dst_bytes", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add cheap transforms for heavy-tailed traffic counters.

    Byte counts and connection counts span several orders of magnitude; their
    logs are much easier for a linear layer to use. The ratios capture how
    asymmetric a connection is in one feature instead of two.
    """
    X = X.copy()
    for c in LOG_COLUMNS:
        if c in X.columns:
            X[f"log1p_{c}"] = np.log1p(np.clip(X[c].to_numpy(), 0, None))
    if {"src_bytes", "dst_bytes"} <= set(X.columns):
        X["bytes_ratio"] = X["src_bytes"] / (X["dst_bytes"] + 1.0)
    if {"srv_count", "count"} <= set(X.columns):
        X["srv_ratio"] = X["srv_count"] / (X["count"] + 1.0)
    return X


def split_frame(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Stratified split that returns raw feature frames, not encoded arrays."""
    X = feature_frame(df)
    y = df[TARGET].to_numpy(dtype=np.int8)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


@dataclass
class Preprocessor:
    """One-hot encode categoricals and standardize numeric columns only.

    Numeric-only scaling keeps the binary one-hot columns untouched (scaling
    them is wasted work) and the output is float32, halving memory versus the
    float64 arrays produced by ``StandardScaler``.
    """

    scale_numeric: bool = True
    categorical: list[str] = field(default_factory=lambda: list(CATEGORICAL))
    feature_names_: list[str] = field(default_factory=list, init=False)
    _numeric: list[str] = field(default_factory=list, init=False)
    _categories: dict[str, list[str]] = field(default_factory=dict, init=False)
    _mean: np.ndarray | None = field(default=None, init=False)
    _std: np.ndarray | None = field(default=None, init=False)

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self._numeric = [c for c in X.columns if c not in self.categorical]
        num = X[self._numeric].to_numpy(dtype=np.float32)
        if self.scale_numeric:
            self._mean = num.mean(axis=0)
            std = num.std(axis=0)
            std[std == 0] = 1.0
            self._std = std
        self._categories = {
            c: sorted(X[c].astype(str).unique().tolist()) for c in self.categorical
        }
        names = list(self._numeric)
        for c in self.categorical:
            names.extend(f"{c}_{level}" for level in self._categories[c])
        self.feature_names_ = names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.feature_names_:
            raise RuntimeError("Preprocessor must be fitted before transform()")
        num = X[self._numeric].to_numpy(dtype=np.float32)
        if self.scale_numeric and self._mean is not None and self._std is not None:
            num = (num - self._mean) / self._std
        parts = [num]
        for c in self.categorical:
            levels = self._categories[c]
            lookup = {level: i for i, level in enumerate(levels)}
            block = np.zeros((len(X), len(levels)), dtype=np.float32)
            codes = X[c].astype(str).map(lookup).to_numpy()
            rows = np.flatnonzero(pd.notna(codes))
            block[rows, codes[rows].astype(np.int64)] = 1.0
            parts.append(block)
        return np.hstack(parts)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def get_feature_names(self) -> list[str]:
        return list(self.feature_names_)


def synthetic_frame(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Small NSL-KDD-shaped frame for tests and demos (no download needed)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    data = {c: rng.integers(0, 5, n) for c in COLUMNS if c not in CATEGORICAL + ["label"]}
    data["difficulty_level"] = rng.integers(1, 21, n)
    data["duration"] = rng.integers(0, 200, n)
    data["src_bytes"] = rng.lognormal(5 + 2.0 * y, 0.8).astype(int)
    data["dst_bytes"] = rng.lognormal(5 + 0.8 * y, 0.8).astype(int)
    data["count"] = rng.integers(1, 512, n)
    data["srv_count"] = rng.integers(1, 512, n)
    for c in ["serror_rate", "srv_serror_rate", "dst_host_serror_rate",
              "dst_host_srv_serror_rate"]:
        data[c] = np.clip(rng.normal(0.1 + 0.65 * y, 0.12), 0, 1).round(2)
    for c in ["rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate"]:
        data[c] = np.clip(rng.normal(0.2 - 0.15 * y, 0.1), 0, 1).round(2)
    data["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n, p=[0.7, 0.2, 0.1])
    data["service"] = rng.choice(
        ["http", "ftp_data", "private", "domain_u", "ecr_i"], n
    )
    data["flag"] = rng.choice(["SF", "S0", "REJ", "RSTO"], n, p=[0.7, 0.15, 0.1, 0.05])
    data["label"] = np.where(y == 1, "neptune", "normal")
    data[TARGET] = y.astype(np.int8)
    return pd.DataFrame(data, columns=COLUMNS + [TARGET])
