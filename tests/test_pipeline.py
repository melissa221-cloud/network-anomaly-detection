"""End-to-end tests that do not need the NSL-KDD download."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection import Detector
from src.evaluate import best_threshold, detection_metrics, threshold_curve
from src.nslkdd import Preprocessor, TARGET, feature_frame, split_frame, synthetic_frame
from src.scratch import LogisticRegressionGD, NeuralNetwork, stable_sigmoid


def test_sigmoid_is_stable():
    z = np.array([-1000.0, -10.0, 0.0, 10.0, 1000.0], dtype=np.float32)
    out = stable_sigmoid(z)
    assert np.isfinite(out).all()
    assert abs(out[2] - 0.5) < 1e-6
    assert out[0] == 0.0 and out[-1] == 1.0


def test_preprocessor_handles_unseen_categories():
    df = synthetic_frame(200, seed=1)
    pre = Preprocessor().fit(feature_frame(df))
    encoded = pre.transform(feature_frame(df))
    assert encoded.dtype == np.float32
    assert encoded.shape == (200, len(pre.get_feature_names()))

    unseen = feature_frame(df).head(3).copy()
    unseen["service"] = "never_seen_before"
    out = pre.transform(unseen)
    assert out.shape == (3, encoded.shape[1])
    assert np.isfinite(out).all()


def test_split_has_no_leaky_columns():
    df = synthetic_frame(500, seed=2)
    X_tr, X_te, y_tr, y_te = split_frame(df)
    assert "difficulty_level" not in X_tr.columns
    assert "label" not in X_tr.columns
    assert TARGET not in X_tr.columns
    assert len(X_tr) + len(X_te) == len(df)
    assert set(np.unique(y_tr)) == {0, 1}


def test_logistic_learns_synthetic_signal():
    df = synthetic_frame(2500, seed=3)
    X_tr, X_te, y_tr, y_te = split_frame(df)
    pre = Preprocessor().fit(X_tr)
    model = LogisticRegressionGD(epochs=60, batch_size=128, random_state=0).fit(
        pre.transform(X_tr), y_tr
    )
    acc = (model.predict(pre.transform(X_te)) == y_te).mean()
    assert acc > 0.9, acc


def test_network_learns_synthetic_signal():
    df = synthetic_frame(2500, seed=4)
    X_tr, X_te, y_tr, y_te = split_frame(df)
    pre = Preprocessor().fit(X_tr)
    model = NeuralNetwork(hidden=16, epochs=25, batch_size=128, random_state=0).fit(
        pre.transform(X_tr), y_tr
    )
    acc = (model.predict(pre.transform(X_te)) == y_te).mean()
    assert acc > 0.9, acc
    assert model.predict_proba(pre.transform(X_te)).shape == y_te.shape


def test_threshold_sweep_and_metrics():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.95])
    thresholds, tp, fp = threshold_curve(y, scores)
    assert thresholds[0] == np.inf and tp[0] == 0 and fp[0] == 0
    thr = best_threshold(y, scores, beta=2.0)
    assert 0.3 < thr <= 0.7
    metrics = detection_metrics(y, scores, thr)
    assert metrics["recall"] == 1.0
    assert metrics["fn"] == 0
    assert metrics["roc_auc"] == 1.0


def test_detector_fit_detect_roundtrip():
    df = synthetic_frame(3000, seed=5)
    detector = Detector(kind="nn", hidden=16, epochs=20, batch_size=128).fit(df)
    preds = detector.detect(df.head(50))
    assert len(preds) == 50
    assert set(preds.columns) >= {"attack_probability", "is_attack", "attack_flag"}
    assert preds["attack_probability"].between(0, 1).all()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "detector.pkl"
        detector.save(path)
        loaded = Detector.load(path)
        np.testing.assert_allclose(
            loaded.predict_proba(df.head(50)),
            detector.predict_proba(df.head(50)),
            atol=1e-6,
        )


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
