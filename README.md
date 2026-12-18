# Network Anomaly Detection with Machine Learning

A supervised machine learning project for classifying network traffic as **normal** or **attack** using the **NSL-KDD** intrusion detection dataset.

The project covers the complete workflow: exploratory data analysis, leakage-free preprocessing, models implemented both with scikit-learn/XGBoost and **from scratch** (logistic regression and a neural network), evaluation on the official KDDTest+ set with unseen attacks, threshold tuning for detection, and a reusable scoring pipeline.

## Project Overview

The goal is to build models that distinguish legitimate network connections from malicious traffic and package them into a detector that can score new connections.

### Models

- Logistic Regression — baseline, implemented with scikit-learn and from scratch
- Random Forest — tree-based ensemble
- XGBoost — gradient boosting
- Neural Network — one hidden ReLU layer, implemented from scratch with NumPy

### Main tasks

- Explore and understand the NSL-KDD dataset
- Convert the multi-class target into a binary target (`attack_flag`)
- Exclude `difficulty_level` (dataset metadata, not a traffic measurement) to avoid data leakage
- One-hot encode categorical features using training-only levels
- Standardize numeric features only (trees use unscaled data)
- Train and compare models
- Complete the from-scratch logistic regression and neural network training loops
- Tune the detection threshold for recall-first operation (F2)
- Evaluate on the official KDDTest+ file, including attacks never seen in training
- Analyze false positives, false negatives, and detection rate per attack type
- Provide a command-line pipeline to train, save, load, and score detectors

## Dataset

- **Dataset:** NSL-KDD
- **Files used:** `KDDTrain+.txt` (125,973 rows) and `KDDTest+.txt` (22,544 rows)
- **Features:** 41 traffic features + `label` + `difficulty_level`
- **Target:** `attack_flag` (`0` = normal, `1` = attack)

Training class distribution:

- **67,343 normal connections**
- **58,630 attack connections**

KDDTest+ contains **17 attack labels that never appear in KDDTrain+** (for example `apache2`, `mailbomb`, `processtable`, `snmpgetattack`, `snmpguess`, `worm`). It is therefore a much harder and more realistic test than a random holdout of the training file.

> The raw dataset and generated files (`*.csv`, `artifacts/`, `*.pkl`) are excluded from the repository through `.gitignore`. Download NSL-KDD from the [official source](https://www.unb.ca/cic/datasets/nsl.html) and place these files in `NSLKDDdataset/`:

```text
NSLKDDdataset/
├── KDDTrain+.txt
└── KDDTest+.txt
```

## Project Structure

```text
network-anomaly-detection/
├── 01_exploration.ipynb          # EDA, preprocessing, LR / RF / XGBoost
├── 02_from_scratch.ipynb         # Logistic regression + neural network from scratch
├── 03_detection_pipeline.ipynb   # Detector on KDDTest+, threshold trade-off, unseen attacks
├── src/
│   ├── nslkdd.py                 # Loading, leakage-free preprocessing, feature engineering
│   ├── scratch.py                # Vectorized logistic regression and neural network
│   ├── evaluate.py               # Detection metrics and threshold selection
│   └── detection.py              # Detector class + train/score/benchmark CLI
├── tests/
│   └── test_pipeline.py          # Synthetic end-to-end tests (no dataset needed)
├── requirements.txt
├── conftest.py
├── README.md
└── .gitignore
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/melissa221-cloud/network-anomaly-detection.git
cd network-anomaly-detection
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download NSL-KDD and place `KDDTrain+.txt` and `KDDTest+.txt` in `NSLKDDdataset/`.

### 5. Run the notebooks or the pipeline

```bash
jupyter notebook
```

Open `01_exploration.ipynb` and run the cells in order, then `02_from_scratch.ipynb` and `03_detection_pipeline.ipynb`.

## Methodology

### 1. Data preparation

The notebooks keep two DataFrames with different purposes:

| | `df` | `df_clean` |
|---|---|---|
| Purpose | Exploration and visualization | Machine learning |
| Original categorical columns | Kept | One-hot encoded |
| `label` | Available for exploration | Removed from modeling data |
| `difficulty_level` | Kept for EDA | Excluded from modeling features |

The categorical features `protocol_type`, `service`, and `flag` are one-hot encoded because their categories have no natural numerical order.

For modeling, `src/nslkdd.py` fits the encoder on the **training split only** (`Preprocessor`), so categorical levels and scaling statistics never leak from the test data. Unseen categories become an all-zero one-hot block instead of causing a column mismatch. For example, the service `http_2784` appears only in the 20% test split; encoding on the full dataset would create a training column that is always zero.

The encoded split has **121 model features** after excluding `difficulty_level` (122 when encoding the full dataset, which also includes the test-only service level).

### 2. Exploratory Data Analysis

`01_exploration.ipynb` covers:

- Dataset dimensions and structure
- Missing-value and duplicate analysis (none found)
- Class distribution
- Correlation analysis
- Feature distribution analysis (boxplot of `dst_host_srv_serror_rate` by class)

The most correlated numeric feature with `attack_flag` was `dst_host_srv_serror_rate`. Correlation is an exploratory tool only; it does not guarantee that a feature is most useful inside a multivariate model.

### 3. Train/Test Split

- **80/20 stratified split** of KDDTrain+ for the notebooks' holdout evaluation
- `random_state=42` for reproducibility

The detection pipeline additionally carves a **15% stratified validation split** from the training data for early stopping and threshold tuning, keeping KDDTest+ untouched.

### 4. Feature Scaling

- `LogisticRegression` uses standardized features.
- Tree models (Random Forest, XGBoost) are trained on **unscaled** data because trees are invariant to monotonic scaling; avoiding the unnecessary scaling step saves memory and compute.
- In `Preprocessor`, only numeric columns are standardized and the encoded output is `float32`; one-hot columns are left untouched.

### 5. Model Results on the Internal Holdout (KDDTrain+ 80/20)

| Model | Source | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `01_exploration.ipynb` | 0.9723 | 0.9767 | 0.9634 | 0.9700 |
| Random Forest | `01_exploration.ipynb` | 0.9989 | 0.9995 | 0.9982 | 0.9988 |
| XGBoost | `01_exploration.ipynb` | 0.9992 | 0.9992 | 0.9991 | 0.9992 |
| Logistic Regression (from scratch) | `02_from_scratch.ipynb` | 0.9644 | 0.9707 | 0.9522 | 0.9613 |
| Neural Network (from scratch) | `02_from_scratch.ipynb` | 0.9952 | 0.9951 | 0.9946 | 0.9949 |

The neural network's holdout metrics at the F2-tuned threshold (0.161): precision 0.9868, recall 0.9978, F1 0.9922, FPR 0.0117, FNR 0.0022.

These holdout numbers are high because the test split comes from the same distribution as training. The official KDDTest+ results below are a better estimate of real-world detection performance.

### 6. Detection on the Official KDDTest+ Set

Trained on KDDTrain+ with balanced class weights; threshold tuned for F2 on the internal validation split (never on KDDTest+).

| Model | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (from scratch) | 0.144 | 0.7812 | 0.9071 | 0.6859 | 0.7812 | 0.7211 | 0.8328 | 0.0928 |
| Neural Network (from scratch) | 0.328 | 0.8172 | 0.9601 | 0.7083 | 0.8152 | 0.7475 | 0.9143 | 0.0389 |

At the default 0.5 threshold the neural network gets accuracy 0.8112, precision 0.9645, recall 0.6938, F1 0.8071, FPR 0.0338. The validation-tuned threshold raises recall to 0.7083 with modestly higher FPR (0.0389).

Why the gap versus the holdout? KDDTest+ contains 17 attack types unseen in training. The threshold trade-off and per-attack error breakdown in `03_detection_pipeline.ipynb` show where detection succeeds and fails.

Threshold behavior on KDDTest+ for the neural network:

| Threshold | Precision | Recall | F1 | F2 | FPR |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.9226 | 0.7547 | 0.8302 | 0.7832 | 0.0837 |
| 0.10 | 0.9396 | 0.7397 | 0.8277 | 0.7725 | 0.0628 |
| 0.20 | 0.9490 | 0.7293 | 0.8248 | 0.7647 | 0.0518 |
| 0.30 | 0.9534 | 0.7126 | 0.8156 | 0.7505 | 0.0460 |
| 0.50 | 0.9645 | 0.6938 | 0.8071 | 0.7351 | 0.0338 |

### 7. Confusion Matrix and Error Analysis

For the neural network at the tuned threshold on KDDTest+:

- **True Negative (TN):** 9,333
- **False Positive (FP):** 378 (normal traffic flagged as attack)
- **False Negative (FN):** 3,743 (attacks missed)
- **True Positive (TP):** 9,090 (attacks detected)

Detection rate for the most common attack labels (>= 50 test connections, lowest first):

| Attack label | Test connections | Detection rate |
|---|---:|---:|
| `snmpguess` | 331 | 0.006 |
| `mailbomb` | 293 | 0.007 |
| `processtable` | 685 | 0.013 |
| `snmpgetattack` | 178 | 0.017 |
| `guess_passwd` | 1,231 | 0.119 |
| `httptunnel` | 133 | 0.248 |
| `warezmaster` | 944 | 0.385 |
| `mscan` | 996 | 0.769 |
| `satan` | 735 | 0.884 |
| `neptune` | 4,657 | 1.000 |

The biggest weakness is generalization to **novel attack families** that share few traffic features with the training attacks. This is why recall on KDDTest+ is ~0.71 despite ~0.995 on the internal holdout.

### 8. Feature Importance

XGBoost feature importance on the modeling features (which exclude `difficulty_level`) ranks:

1. `service_ecr_i` — 0.384
2. `service_http` — 0.176
3. `src_bytes` — 0.172
4. `hot` — 0.047
5. `dst_host_same_srv_rate` — 0.018
6. `count` — 0.018
7. `logged_in` — 0.018
8. `service_ftp_data` — 0.014

An important observation is that `dst_host_srv_serror_rate`, despite being the most correlated individual feature with the target, is not among the top XGBoost features. Correlation evaluates one feature against the target; feature importance evaluates usefulness within the trained model alongside other features.

## Important Limitation: `difficulty_level`

`difficulty_level` is metadata associated with NSL-KDD rather than a genuine network traffic measurement. Including it in a production-style model would introduce **data leakage**, because it is not available for newly observed connections.

The current modeling code excludes it (`src/nslkdd.feature_frame` and both modeling notebooks). It is retained only for exploratory correlation analysis in `01_exploration.ipynb`. An earlier prototype included it in the second notebook; that has been fixed.

## Detection Pipeline

`src/detection.py` packages preprocessing, model training, validation, threshold tuning, and scoring behind a `Detector` class and a CLI.

### Train and save

```bash
python -m src.detection train \
    --train NSLKDDdataset/KDDTrain+.txt \
    --out artifacts/detector.pkl \
    --class-weight balanced
```

Options include `--kind {nn,logistic}`, `--hidden`, `--epochs`, `--batch-size`, `--learning-rate`, `--l2`, `--beta` (threshold objective, default 2.0 = recall-first), `--max-fpr`, `--engineer` (log1p byte/count features and ratios), `--no-tune`, and `--seed`.

### Score new traffic

```bash
python -m src.detection score \
    --model artifacts/detector.pkl \
    --data NSLKDDdataset/KDDTest+.txt \
    --out artifacts/predictions.csv
```

The output CSV contains `label`, `attack_flag`, `attack_probability`, and `is_attack` for each connection. Use `--threshold` to override the tuned threshold.

### Benchmark models on KDDTest+

```bash
python -m src.detection benchmark \
    --train NSLKDDdataset/KDDTrain+.txt \
    --test NSLKDDdataset/KDDTest+.txt \
    --class-weight balanced
```

### Use the `Detector` from Python

```python
from src.detection import Detector
from src.nslkdd import load_raw

detector = Detector(kind="nn", class_weight="balanced").fit(load_raw("NSLKDDdataset/KDDTrain+.txt"))
detector.save("artifacts/detector.pkl")

detector = Detector.load("artifacts/detector.pkl")
flagged = detector.detect(load_raw("NSLKDDdataset/KDDTest+.txt"))
print(flagged["is_attack"].mean())
```

## Efficiency Improvements

- **Single forward pass per gradient step:** the logistic loss is computed from the same predictions used for the gradient instead of recomputing `sigmoid(z)` in a separate cost function.
- **Vectorized NumPy math:** stable sigmoid without overflow warnings, matrix products instead of loops, and chunked prediction to bound memory.
- **Preprocessing fit on train only:** `Preprocessor` one-hot encodes with a fixed level list and scales numeric columns only, all in `float32`.
- **Tree models avoid scaling:** Random Forest and XGBoost train directly on raw features.
- **Better neural network training:** He initialization for ReLU, mini-batches, Adam, L2 regularization, early stopping with best-weight restoration, and optional balanced class weights. The old `randn * 0.01` initialization left ReLU units with almost no gradient.
- **Reusable code instead of notebook-only code:** `src/` modules and CLI avoid re-running exploration cells to score traffic.

## Reproducibility

- `random_state=42` for stratified splits and model initialization
- Documented preprocessing and threshold selection
- `03_detection_pipeline.ipynb` evaluates on the official KDDTest+ file with thresholds chosen only from validation data
- Synthetic unit tests run without the dataset

Run the tests:

```bash
python -m pytest -q
# or
python tests/test_pipeline.py
```

## Future Work

- Add Random Forest and XGBoost to the `Detector` benchmark on KDDTest+
- Improve detection of unseen attack families (anomaly/one-class components, domain-specific features)
- Calibrate thresholds against an explicit false-positive budget (`--max-fpr` is supported but not yet analyzed per attack type)
- Add SHAP-based explanations for individual predictions
- Multi-class classification of attack types alongside binary detection
- Evaluate on KDDTest-21 and under concept drift / online updates

## Author

**Melissa Hallal**

Network anomaly detection project combining networking and machine learning.
