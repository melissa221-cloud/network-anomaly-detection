"""Reusable detector and a small command-line interface.

Examples
--------
Train on NSL-KDD and save the detector:

    python -m src.detection train --train NSLKDDdataset/KDDTrain+.txt \
        --out artifacts/detector.pkl

Score new traffic:

    python -m src.detection score --model artifacts/detector.pkl \
        --data NSLKDDdataset/KDDTest+.txt --out artifacts/predictions.csv

Compare the from-scratch models on the official test set:

    python -m src.detection benchmark \
        --train NSLKDDdataset/KDDTrain+.txt --test NSLKDDdataset/KDDTest+.txt
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .evaluate import best_threshold, detection_metrics, format_metrics
from .nslkdd import Preprocessor, TARGET, feature_frame, load_raw
from .scratch import LogisticRegressionGD, NeuralNetwork


@dataclass
class Detector:
    """Preprocessor + from-scratch model + a detection threshold."""

    kind: str = "nn"  # "nn" or "logistic"
    hidden: int = 32
    epochs: int | None = None
    batch_size: int = 256
    learning_rate: float | None = None
    l2: float | None = None
    class_weight: str | None = None
    patience: int = 6
    tune_threshold: bool = True
    threshold_beta: float = 2.0
    max_fpr: float | None = None
    val_size: float = 0.15
    engineer: bool = False
    random_state: int = 42
    verbose: bool = False

    threshold_: float = field(default=0.5, init=False)
    model_: object = field(default=None, init=False)
    preprocessor_: Preprocessor | None = field(default=None, init=False)
    validation_metrics_: dict = field(default_factory=dict, init=False)
    history_: dict = field(default_factory=dict, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)

    def _build_model(self):
        if self.kind == "nn":
            return NeuralNetwork(
                hidden=self.hidden,
                learning_rate=self.learning_rate or 1e-3,
                epochs=self.epochs or 40,
                batch_size=self.batch_size,
                l2=self.l2 if self.l2 is not None else 1e-5,
                class_weight=self.class_weight,
                patience=self.patience,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if self.kind == "logistic":
            return LogisticRegressionGD(
                learning_rate=self.learning_rate or 0.01,
                epochs=self.epochs or 80,
                batch_size=self.batch_size,
                l2=self.l2 if self.l2 is not None else 1e-4,
                class_weight=self.class_weight,
                patience=self.patience * 2,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        raise ValueError("kind must be 'nn' or 'logistic'")

    def fit(self, df: pd.DataFrame) -> "Detector":
        if TARGET not in df.columns:
            raise ValueError(f"Training frame must contain '{TARGET}'")
        X = feature_frame(df, engineer=self.engineer)
        y = df[TARGET].to_numpy(dtype=np.int8)
        if self.val_size and self.val_size > 0:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=self.val_size, stratify=y,
                random_state=self.random_state,
            )
        else:
            X_tr, y_tr, X_val, y_val = X, y, None, None

        self.preprocessor_ = Preprocessor().fit(X_tr)
        X_tr_enc = self.preprocessor_.transform(X_tr)
        X_val_enc = (
            self.preprocessor_.transform(X_val) if X_val is not None else None
        )
        self.feature_names_ = self.preprocessor_.get_feature_names()

        self.model_ = self._build_model()
        self.model_.fit(X_tr_enc, y_tr, X_val_enc, y_val)
        self.history_ = dict(getattr(self.model_, "history_", {}))

        if X_val_enc is not None and y_val is not None:
            val_scores = self.model_.predict_proba(X_val_enc)
            self.threshold_ = (
                best_threshold(
                    y_val, val_scores,
                    beta=self.threshold_beta, max_fpr=self.max_fpr,
                )
                if self.tune_threshold
                else 0.5
            )
            self.validation_metrics_ = detection_metrics(
                y_val, val_scores, self.threshold_
            )
        else:
            self.threshold_ = 0.5
        return self

    def predict_proba(self, data) -> np.ndarray:
        if self.model_ is None or self.preprocessor_ is None:
            raise RuntimeError("Detector is not fitted")
        if isinstance(data, pd.DataFrame):
            data = self.preprocessor_.transform(
                feature_frame(data, engineer=self.engineer)
            )
        return self.model_.predict_proba(np.asarray(data, dtype=np.float32))

    def detect(self, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        """Return per-connection probabilities and attack flags."""
        threshold = self.threshold_ if threshold is None else threshold
        scores = self.predict_proba(df)
        out = pd.DataFrame(
            {
                "attack_probability": scores,
                "is_attack": (scores >= threshold).astype(np.int8),
            },
            index=df.index,
        )
        if "label" in df.columns:
            out.insert(0, "label", df["label"].to_numpy())
        if TARGET in df.columns:
            out.insert(1 if "label" in out.columns else 0, "attack_flag",
                       df[TARGET].to_numpy())
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        with open(path, "rb") as fh:
            detector = pickle.load(fh)
        if not isinstance(detector, cls):
            raise TypeError(f"{path} does not contain a Detector")
        return detector


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--train", required=True, help="KDDTrain+ file")
        p.add_argument("--kind", choices=["nn", "logistic"], default="nn")
        p.add_argument("--hidden", type=int, default=32)
        p.add_argument("--epochs", type=int, default=None)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--learning-rate", type=float, default=None)
        p.add_argument("--l2", type=float, default=None)
        p.add_argument("--class-weight", choices=["balanced"], default=None)
        p.add_argument("--beta", type=float, default=2.0,
                       help="F-beta used to tune the threshold (2 = recall-first)")
        p.add_argument("--max-fpr", type=float, default=None)
        p.add_argument("--no-tune", action="store_true")
        p.add_argument("--engineer", action="store_true",
                       help="add log1p byte/count features and ratios")
        p.add_argument("--seed", type=int, default=42)

    train = sub.add_parser("train", help="train and save a detector")
    common(train)
    train.add_argument("--out", default="artifacts/detector.pkl")
    train.add_argument("--quiet", action="store_true")

    score = sub.add_parser("score", help="flag attacks in a file")
    score.add_argument("--model", required=True)
    score.add_argument("--data", required=True)
    score.add_argument("--out", default=None)
    score.add_argument("--threshold", type=float, default=None)

    bench = sub.add_parser("benchmark", help="compare models on a test file")
    common(bench)
    bench.add_argument("--test", required=True, help="KDDTest+ file")
    bench.add_argument("--kinds", nargs="+", choices=["nn", "logistic"],
                       default=["logistic", "nn"])
    return parser


def _make_detector(args) -> Detector:
    return Detector(
        kind=args.kind,
        hidden=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        l2=args.l2,
        class_weight=args.class_weight,
        threshold_beta=args.beta,
        max_fpr=args.max_fpr,
        tune_threshold=not args.no_tune,
        engineer=args.engineer,
        random_state=args.seed,
        verbose=not getattr(args, "quiet", False),
    )


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "train":
        df = load_raw(args.train)
        detector = _make_detector(args).fit(df)
        path = detector.save(args.out)
        print(format_metrics(detector.validation_metrics_, "validation"))
        print(f"saved detector -> {path}")
        return 0

    if args.command == "score":
        detector = Detector.load(args.model)
        df = load_raw(args.data)
        out = detector.detect(df, threshold=args.threshold)
        flagged = int(out["is_attack"].sum())
        print(f"scored {len(out):,} connections, flagged {flagged:,} "
              f"({flagged / max(len(out), 1):.2%}) as attacks")
        if TARGET in df.columns:
            print(format_metrics(
                detection_metrics(df[TARGET], out["attack_probability"],
                                  detector.threshold_ if args.threshold is None
                                  else args.threshold),
                "evaluation",
            ))
        if args.out:
            out.to_csv(args.out, index=False)
            print(f"wrote {args.out}")
        return 0

    if args.command == "benchmark":
        train_df = load_raw(args.train)
        test_df = load_raw(args.test)
        X_test, y_test = feature_frame(test_df), test_df[TARGET].to_numpy()
        for kind in args.kinds:
            args.kind = kind
            detector = _make_detector(args).fit(train_df)
            scores = detector.predict_proba(X_test)
            print(f"\n=== {kind} ===")
            print(format_metrics(detector.validation_metrics_, "validation"))
            print(format_metrics(detection_metrics(y_test, scores, 0.5),
                                 "test @ threshold 0.5"))
            print(format_metrics(
                detection_metrics(y_test, scores, detector.threshold_),
                f"test @ tuned threshold {detector.threshold_:.4f}",
            ))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
