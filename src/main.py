"""
src/main.py

End-to-end pipeline for Credit Risk dataset (loan_status) using Logistic Regression.

Defaults:
  - data path: data/credit_risk_dataset.csv
  - target: loan_status

Usage:
  python src/main.py
  python src/main.py --data-path data/another.csv --target-col loan_status

What it does:
  - Loads CSV and lightly normalizes string 'NA' -> np.nan
  - Runs quick EDA (class balance, histograms, missingness)
  - Builds ColumnTransformer (median impute + StandardScaler for numeric;
    most_frequent + OneHotEncoder for categoricals)
  - Trains LogisticRegression (with optional class_weight)
  - Evaluates (confusion matrix, ROC, PR, threshold analysis)
  - Interprets coefficients -> odds ratios and saves CSV
  - Saves trained pipeline (joblib) and summary JSON
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------ Utilities ----------------------------------


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


# ------------------------------ Data IO -----------------------------------


def load_csv_generic(path: str, target_col: str = "loan_status") -> pd.DataFrame:
    """
    Load CSV and normalize:
      - strip column names
      - replace literal 'NA' and similar with np.nan
      - strip whitespace from string columns
      - try to normalize target to numeric 0/1 if possible
    """
    df = pd.read_csv(path)
    # normalize column names
    df.columns = [c.strip() for c in df.columns]

    # replace common placeholders with np.nan
    df = df.replace(["NA", "N/A", "nan", "None"], np.nan)

    # strip whitespace for object columns
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
        # convert literal 'nan' and empty strings back to np.nan
        df.loc[df[c].isin(["nan", "", "None", "NoneType", "NaN"]), c] = np.nan

    # Try to make target numeric if present and textual (e.g., 'paid'/'default', '1'/'0', 'Current' etc.)
    if target_col in df.columns:
        # If already numeric, leave it
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            # Lowercase strings for mapping
            sample_vals = df[target_col].dropna().astype(str).str.lower().unique().tolist()
            # common positive/negative terms mapping (extend if needed)
            mapping = {}
            if any(v in ["1", "true", "yes", "approved", "paid", "fully paid", "fully_paid", "current", "good"]
                   for v in sample_vals):
                # map common positive labels to 1
                for v in sample_vals:
                    if v in ["1", "true", "yes", "approved", "paid", "fully paid", "fully_paid", "current", "good"]:
                        mapping[v] = 1
                # map common negative labels to 0
                for v in sample_vals:
                    if v in ["0", "false", "no", "default", "charged off", "bad", "late"]:
                        mapping[v] = 0
            # Fallback: if values are only two unique strings, map first->1 second->0
            if not mapping and len(sample_vals) == 2:
                mapping[sample_vals[0]] = 1
                mapping[sample_vals[1]] = 0
            if mapping:
                df[target_col] = df[target_col].astype(str).str.lower().map(mapping)
    return df


# ------------------------------ EDA ---------------------------------------


def run_eda(df: pd.DataFrame, target_col: str, outdir: str):
    ensure_dir(outdir)
    logging.info("Running EDA and saving figures to %s", outdir)

    # class balance plot if target exists
    if target_col in df.columns:
        try:
            counts = df[target_col].value_counts(dropna=False)
            fig, ax = plt.subplots(figsize=(5, 4))
            counts.plot(kind="bar", ax=ax)
            ax.set_title("Class balance")
            ax.set_xlabel("Class")
            ax.set_ylabel("Count")
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, "class_balance.png"))
            plt.show()
            plt.close(fig)
        except Exception as e:
            logging.debug("Could not plot class balance: %s", e)

    # numeric histograms (up to 6)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col]
    n_show = min(6, len(numeric_cols))
    if n_show > 0:
        fig, axes = plt.subplots(n_show, 1, figsize=(6, 2.5 * n_show))
        for i, col in enumerate(numeric_cols[:n_show]):
            ax = axes[i] if n_show > 1 else axes
            df[col].dropna().hist(ax=ax, bins=30)
            ax.set_title(f"Distribution: {col}")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "numeric_histograms.png"))
        plt.show()
        plt.close(fig)

    # missingness summary
    miss = df.isnull().sum().sort_values(ascending=False)
    if miss[miss > 0].size > 0:
        miss[miss > 0].to_csv(os.path.join(outdir, "missing_values_summary.csv"))

    logging.info("EDA complete.")


# ------------------------------ Preprocessing -----------------------------


def build_preprocessor(
    df: pd.DataFrame, target_col: str
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Infer numeric and categorical columns and construct a ColumnTransformer.
    """
    all_cols = [c for c in df.columns if c != target_col]
    numeric_cols = df[all_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in all_cols if c not in numeric_cols]

    logging.info("Numeric columns: %s", numeric_cols)
    logging.info("Categorical columns: %s", categorical_cols)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor, numeric_cols, categorical_cols


# ------------------------------ Training ----------------------------------


def train_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
    random_state: int = 42,
    class_weight: str = None,
    C: float = 1.0,
):
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="liblinear",
        class_weight=(None if class_weight in (None, "none") else class_weight),
        random_state=random_state,
        max_iter=1000,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("clf", clf)])
    logging.info("Fitting LogisticRegression pipeline...")
    pipeline.fit(X_train, y_train)
    logging.info("Training complete.")
    return pipeline


# ------------------------------ Evaluation --------------------------------


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    outdir: str,
    threshold: float = 0.5,
):
    ensure_dir(outdir)
    logging.info("Evaluating on test set...")

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    roc_auc = roc_auc_score(y_test, probs)

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "threshold": float(threshold),
    }

    # save metrics JSON
    with open(os.path.join(outdir, "test_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # confusion matrix (plot)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax)
    ax.set_title(f"Confusion matrix (threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "confusion_matrix.png"))
    plt.show()
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "roc_curve.png"))
    plt.show()
    plt.close(fig)

    # Precision-Recall curve
    p, r, _ = precision_recall_curve(y_test, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(r, p)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "precision_recall_curve.png"))
    plt.show()
    plt.close(fig)

    # threshold analysis
    thresholds = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in thresholds:
        p_t = (probs >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_test, p_t, zero_division=0)),
                "recall": float(recall_score(y_test, p_t, zero_division=0)),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "threshold_analysis.csv"), index=False)

    logging.info("Evaluation outputs saved to %s", outdir)
    return metrics


# ------------------------------ Interpretation -----------------------------


def interpret_pipeline(
    pipeline: Pipeline, numeric_cols: List[str], categorical_cols: List[str], outdir: str
) -> pd.DataFrame:
    ensure_dir(outdir)
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]

    # Try get_feature_names_out; fallback to manual concat
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        num_names = numeric_cols
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = list(ohe.get_feature_names_out(categorical_cols))
        feature_names = np.concatenate([num_names, cat_names])

    coefs = clf.coef_.ravel()
    if len(coefs) != len(feature_names):
        logging.warning(
            "Length mismatch: coef (%d) != feature names (%d). Truncating to minimum.",
            len(coefs),
            len(feature_names),
        )
        L = min(len(coefs), len(feature_names))
        coefs = coefs[:L]
        feature_names = feature_names[:L]

    df_coef = pd.DataFrame({"feature": feature_names, "coef": coefs})
    df_coef["odds_ratio"] = np.exp(df_coef["coef"]).round(4)
    df_coef["abs_coef"] = df_coef["coef"].abs()
    df_coef = df_coef.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])
    df_coef.to_csv(os.path.join(outdir, "feature_coefficients_odds.csv"), index=False)
    logging.info("Saved coefficients & odds ratios to %s", outdir)
    return df_coef


# ------------------------------ CLI / main ---------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Credit Risk — Logistic Regression (loan_status)")

    # Defaults so you can run 'python src/main.py' directly
    p.add_argument(
        "--data-path",
        type=str,
        default="data/credit_risk_dataset.csv",
        help="Path to dataset CSV (default: data/credit_risk_dataset.csv)",
    )
    p.add_argument("--target-col", type=str, default="loan_status", help="Target column name (default: loan_status)")
    p.add_argument("--output-dir", type=str, default="outputs", help="Directory to save outputs")
    p.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    p.add_argument("--test-size", type=float, default=0.2, help="Test set proportion")
    p.add_argument(
        "--class-weight", type=str, default="balanced", choices=["balanced", "none"], help="Set to 'balanced' or 'none'"
    )
    p.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for positive class")
    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()

    # prepare output folders
    ensure_dir(args.output_dir)
    eda_dir = os.path.join(args.output_dir, "eda")
    eval_dir = os.path.join(args.output_dir, "evaluation")
    interp_dir = os.path.join(args.output_dir, "interpretation")

    logging.info("Loading data from %s", args.data_path)
    df = load_csv_generic(args.data_path, target_col=args.target_col)

    # check target
    if args.target_col not in df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in data. Columns: {df.columns.tolist()}")

    # If target not numeric, attempt mapping to 0/1 handled in loader; final check:
    if df[args.target_col].isnull().all():
        raise ValueError(f"Target column '{args.target_col}' contains only NaN. Inspect CSV.")

    # If some target values still non-numeric, attempt to coerce
    if not pd.api.types.is_numeric_dtype(df[args.target_col]):
        try:
            df[args.target_col] = pd.to_numeric(df[args.target_col])
        except Exception:
            # If can't convert, drop rows where target is missing and try again
            df = df.dropna(subset=[args.target_col])
            df[args.target_col] = pd.to_numeric(df[args.target_col], errors="coerce")
            if df[args.target_col].isnull().any():
                raise ValueError(
                    f"Target column '{args.target_col}' could not be coerced to numeric. Unique values: {df[args.target_col].unique()}"
                )

    # Show quick info
    logging.info("Data loaded: %d rows, %d columns", df.shape[0], df.shape[1])
    if args.target_col in df.columns:
        logging.info("Target value counts:\n%s", df[args.target_col].value_counts(dropna=False).to_string())

    # EDA
    run_eda(df, args.target_col, eda_dir)

    # Build preprocessor
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(df, args.target_col)

    # Prepare X, y and split stratified (if possible)
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col].astype(int)

    # If stratify fails because one class missing, don't stratify (but log)
    stratify_arg = y if len(y.unique()) > 1 else None
    if stratify_arg is None:
        logging.warning("Only one class present in target; train/test split will not stratify.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=stratify_arg, random_state=args.random_state
    )

    class_weight = None if args.class_weight == "none" else args.class_weight
    pipeline = train_pipeline(
        X_train, y_train, preprocessor, random_state=args.random_state, class_weight=class_weight, C=args.C
    )

    metrics = evaluate_pipeline(pipeline, X_test, y_test, eval_dir, threshold=args.threshold)

    df_coef = interpret_pipeline(pipeline, numeric_cols, categorical_cols, interp_dir)

    # save trained pipeline
    model_path = os.path.join(args.output_dir, "model_pipeline.joblib")
    joblib.dump(pipeline, model_path)
    logging.info("Saved trained pipeline to %s", model_path)

    # save a run summary
    summary = {
        "n_rows": int(df.shape[0]),
        "n_features": int(df.shape[1]) - 1,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "metrics": metrics,
    }
    with open(os.path.join(args.output_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logging.info("Pipeline run complete. All outputs saved under %s", args.output_dir)


if __name__ == "__main__":
    main()
