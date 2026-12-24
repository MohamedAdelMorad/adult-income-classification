"""
ml_core.py
==========
Shared logic for the Income Prediction project.

Every numbered step script (step1..step6) and the GUI call into this module, so
the notebook-style scripts and the interface always run exactly the same code.
"""
from __future__ import annotations

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             precision_recall_curve, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config

C = config.PALETTE


# ----------------------------------------------------------------------------
# plotting helpers
# ----------------------------------------------------------------------------
def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#c8cfdb",
        "axes.labelcolor": "#2b3245",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.7,
        "font.size": 9,
        "xtick.color": "#4a5366",
        "ytick.color": "#4a5366",
        "legend.frameon": False,
    })


def _save(fig, filename):
    _style()
    path = os.path.join(config.FIG_DIR, filename)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return filename


# ----------------------------------------------------------------------------
# Step 1 - load the uncleaned dataset
# ----------------------------------------------------------------------------
def load_raw(path: str | None = None) -> pd.DataFrame:
    """Read the raw export exactly as delivered: no type hints, no NA handling."""
    return pd.read_csv(path or config.RAW_CSV)


def audit_raw(df: pd.DataFrame) -> dict:
    """Describe the data-quality problems of the raw file (no cleaning here)."""
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    hidden_missing = {}
    padded = {}
    for col in obj_cols:
        s = df[col].astype(str)
        q = int((s.str.strip() == "?").sum())
        if q:
            hidden_missing[col] = q
        pad = int((s.str.strip() != s).sum())
        if pad:
            padded[col] = pad

    num = df.select_dtypes(include=np.number)
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "true_na": int(df.isna().sum().sum()),
        "hidden_missing": hidden_missing,
        "hidden_missing_total": int(sum(hidden_missing.values())),
        "padded": padded,
        "duplicates": int(df.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in df[config.TARGET].astype(str).str.strip().value_counts().items()},
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "numeric_summary": {
            col: {"min": float(num[col].min()), "max": float(num[col].max()),
                  "mean": round(float(num[col].mean()), 2),
                  "zeros": int((num[col] == 0).sum())}
            for col in num.columns
        },
    }


def raw_table(df: pd.DataFrame, n: int = 8) -> dict:
    head = df.head(n).astype(str)
    return {"columns": head.columns.tolist(), "rows": head.values.tolist()}


# ----------------------------------------------------------------------------
# Step 3 - preprocessing and cleaning
# ----------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the documented cleaning plan and return (clean_df, cleaning_log)."""
    log: list[dict] = []

    def record(step, action, before, after, detail):
        log.append({"step": step, "action": action, "rows_before": int(before),
                    "rows_after": int(after), "detail": detail})

    start_rows = len(df)
    d = df.copy()

    # 1. strip the padding that came with the export
    obj = d.select_dtypes(include="object").columns
    for col in obj:
        d[col] = d[col].astype(str).str.strip()
    record(1, "Strip leading/trailing spaces from text columns", start_rows, len(d),
           f"{len(obj)} text columns were padded with spaces (e.g. ' Female', ' <=50K'). "
           "Without stripping, the same category appears twice.")

    # 2. turn the '?' sentinel into a real missing value
    q_before = int(sum((d[c] == "?").sum() for c in obj))
    d = d.replace("?", np.nan)
    record(2, "Convert '?' sentinels to real missing values (NaN)", start_rows, len(d),
           f"{q_before} cells were missing but stored as the text '?', so pandas reported "
           "0 missing values. They are missing in workclass, occupation and native-country.")

    # 3. drop exact duplicate rows
    dup = int(d.duplicated().sum())
    d = d.drop_duplicates(keep="first").reset_index(drop=True)
    record(3, "Remove exact duplicate records", start_rows, len(d),
           f"{dup} duplicated rows were found and removed.")

    # 4. drop redundant / non-personal columns
    dropped = [c for c in config.DROP_COLUMNS if c in d.columns]
    d = d.drop(columns=dropped)
    shared = int(d.drop(columns=[config.TARGET]).duplicated().sum())
    record(4, "Drop redundant and non-predictive columns", len(d), len(d),
           "; ".join(f"{c}: {config.DROP_COLUMNS[c]}" for c in dropped) +
           f" After the drop, {shared:,} rows share an identical feature vector; they are kept, "
           "because different people can legitimately have the same demographics and only the "
           "census weight made them look unique.")

    # 5. clean the target and keep only labelled records
    before = len(d)
    d[config.TARGET] = d[config.TARGET].map({"<=50K": 0, ">50K": 1})
    d = d.dropna(subset=[config.TARGET]).reset_index(drop=True)
    d[config.TARGET] = d[config.TARGET].astype(int)
    record(5, "Encode the target (<=50K -> 0, >50K -> 1)", before, len(d),
           "Rows without a usable label are dropped; none were found.")

    # 6. keep missingness as its own category
    cat_cols = [c for c in config.CATEGORICAL_FEATURES if c in d.columns]
    fill_counts = {}
    for col in cat_cols:
        n = int(d[col].isna().sum())
        if n:
            fill_counts[col] = n
            d[col] = d[col].fillna("Unknown")
    record(6, "Keep missing categories as an explicit 'Unknown' level", len(d), len(d),
           "; ".join(f"{k}: {v} rows" for k, v in fill_counts.items()) +
           ". Dropping these rows would remove 5.7% of the sample and bias it against low earners, "
           "so the absence of a workclass/occupation is kept as information.")

    # 7. feature engineering on the capital columns
    d["has_capital_gain"] = (d["capital-gain"] > 0).astype(int)
    d["capital_net"] = d["capital-gain"] - d["capital-loss"]
    d["log_capital_net"] = np.log1p(d["capital_net"].clip(lower=0))
    record(7, "Engineer capital features", len(d), len(d),
           "capital-gain is zero for 91.7% of records and reaches 99,999; added a binary "
           "has_capital_gain flag and log1p(capital-gain - capital-loss) so the tail is usable "
           "by the linear model without deleting genuine high earners.")

    # 8. sanity bounds on numeric fields
    before = len(d)
    d = d[(d["age"] >= 17) & (d["age"] <= 90)]
    d = d[(d["hours-per-week"] >= 1) & (d["hours-per-week"] <= 99)]
    record(8, "Check numeric ranges", before, len(d),
           "Age is 17-90 and hours-per-week 1-99 in the raw file, so the plausibility rules "
           "remove nothing; they are kept as guards for future exports.")

    d = d.reset_index(drop=True)
    record(9, "Write the cleaned dataset", len(d), len(d),
           f"Final shape: {d.shape[0]} rows x {d.shape[1]} columns.")
    return d, log


def missing_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for col in df.columns:
        n = int(df[col].isna().sum())
        rows.append({"column": col, "missing": n,
                     "percent": round(100 * n / len(df), 2)})
    return rows


# ----------------------------------------------------------------------------
# Step 5 - models
# ----------------------------------------------------------------------------
def split_xy(df: pd.DataFrame):
    X = df[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    y = df[config.TARGET]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


MODEL_SPECS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, solver="lbfgs"),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=25,
                                                   random_state=config.RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                    n_jobs=-1, random_state=config.RANDOM_STATE),
}


def train_all(df: pd.DataFrame, with_cv: bool = True) -> dict:
    """Train the three models and collect metrics, probabilities and importances."""
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)

    results = {"models": {}, "y_test": y_te.tolist(), "n_train": len(X_tr), "n_test": len(X_te)}
    fitted = {}
    for name, factory in MODEL_SPECS.items():
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("model", factory())])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        y_prob = pipe.predict_proba(X_te)[:, 1]
        metrics = {
            "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, y_pred)), 4),
            "f1": round(float(f1_score(y_te, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, y_prob)), 4),
            "train_seconds": round(time.time() - t0, 2),
        }
        if with_cv and name != "Random Forest":
            cv = cross_val_score(pipe, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True,
                                random_state=config.RANDOM_STATE), scoring="roc_auc")
            metrics["cv_roc_auc_mean"] = round(float(cv.mean()), 4)
            metrics["cv_roc_auc_std"] = round(float(cv.std()), 4)
        results["models"][name] = metrics
        fitted[name] = {"pipe": pipe, "y_pred": y_pred, "y_prob": y_prob,
                        "cm": confusion_matrix(y_te, y_pred).tolist(),
                        "report": classification_report(y_te, y_pred, target_names=["<=50K", ">50K"],
                                                         output_dict=True, zero_division=0)}
        fitted[name]["report"] = {k: (v if not isinstance(v, dict) else
                                      {kk: round(float(vv), 4) for kk, vv in v.items()})
                                  for k, v in fitted[name]["report"].items()}
    results["fitted"] = fitted
    results["y_test"] = y_te.tolist()
    results["best_model"] = max(results["models"], key=lambda k: results["models"][k]["f1"])
    return results


def feature_importance(results: dict, model_name: str = "Random Forest", top: int = 15):
    pipe = results["fitted"][model_name]["pipe"]
    prep = pipe.named_steps["prep"]
    names = (config.NUMERIC_FEATURES +
             list(prep.named_transformers_["cat"].named_steps["onehot"]
                  .get_feature_names_out(config.CATEGORICAL_FEATURES)))
    imp = pipe.named_steps["model"].feature_importances_
    order = np.argsort(imp)[::-1][:top]
    return [(names[i], round(float(imp[i]), 4)) for i in order]


def predict_one(df_clean: pd.DataFrame, record: dict, model_name: str = "Random Forest") -> dict:
    """Score one person with a model fitted on the full cleaned dataset."""
    X, y = split_xy(df_clean)
    pipe = Pipeline([("prep", build_preprocessor()), ("model", MODEL_SPECS[model_name]())])
    pipe.fit(X, y)
    row = pd.DataFrame([{**{c: record.get(c) for c in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES}}])
    p = float(pipe.predict_proba(row)[0, 1])
    return {"probability": round(p, 4), "label": ">50K" if p >= 0.5 else "<=50K",
            "model": model_name}


# ----------------------------------------------------------------------------
# Figures - raw data (step 2)
# ----------------------------------------------------------------------------
def fig_raw_class(df):
    counts = df[config.TARGET].astype(str).str.strip().value_counts().reindex(["<=50K", ">50K"])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[C["primary"], C["accent"]], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}\n({v/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=9, color="#2b3245")
    ax.set_ylim(0, counts.max() * 1.28)
    ax.set_ylabel("Records")
    ax.set_title("Target balance in the raw data: 76% earn <=50K, 24% earn >50K")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig01_target_raw.png")


def fig_raw_missing(df):
    obj = df.select_dtypes(include="object").columns
    hidden = {c: int((df[c].astype(str).str.strip() == "?").sum()) for c in obj}
    hidden = {k: v for k, v in hidden.items() if v}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = list(hidden)
    vals = [hidden[k] for k in labels]
    bars = ax.barh(labels[::-1], vals[::-1], color=C["red"], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 25, b.get_y() + b.get_height() / 2,
                f"{v:,}  ({v/len(df)*100:.1f}%)", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.28)
    ax.set_xlabel("Cells storing '?' instead of a value")
    ax.set_title("Hidden missing values: pandas reports 0 NaN, the export hides 4,262")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig02_missing_raw.png")


def fig_raw_numeric(df):
    cols = ["age", "hours-per-week", "capital-gain", "capital-loss", "education-num", "fnlwgt"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
    for ax, col in zip(axes.ravel(), cols):
        ax.hist(df[col], bins=40, color=C["primary"], alpha=0.85)
        ax.set_title(col)
        ax.set_ylabel("Records")
    fig.suptitle("Raw numeric distributions: zero-inflated capital, a spike at 40 hours, no NaN",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig03_numeric_raw.png")


def fig_raw_box(df):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, col in zip(axes, ["age", "hours-per-week", "capital-gain"]):
        ax.boxplot(df[col], vert=True, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor=C["primary"], alpha=0.75, color=C["primary"]),
                   medianprops=dict(color=C["accent"], linewidth=2),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=C["muted"],
                                   markeredgecolor=C["muted"], alpha=0.5))
        ax.set_title(col)
        ax.set_xticks([])
    fig.suptitle("Outlier check: capital-gain runs to 99,999 while half the values are 0",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig04_outliers_raw.png")


def fig_raw_income_by(df):
    d = df.copy()
    d["education"] = d["education"].astype(str).str.strip()
    d["income"] = d["income"].astype(str).str.strip()
    order = (d.groupby("education")["income"].apply(lambda s: (s == ">50K").mean())
             .sort_values().index.tolist())
    rates = d.groupby("education")["income"].apply(lambda s: (s == ">50K").mean()).reindex(order)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.barh(order, rates.values * 100, color=C["primary"], height=0.62)
    bars[-1].set_color(C["accent"])
    for b, v in zip(bars, rates.values * 100):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_xlabel("Share of records earning >50K (%)")
    ax.set_title("Raw signal worth modelling: income rate rises with education")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig05_income_by_education_raw.png")


def fig_raw_corr(df):
    num = df.select_dtypes(include=np.number)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "#2b3245")
    ax.grid(False)
    ax.set_title("Numeric correlation, raw: education and education-num are duplicates")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, "fig06_correlation_raw.png")


def fig_raw_text_noise(df):
    d = df.copy()
    counts = {}
    for col in ["workclass", "occupation"]:
        s = d[col].astype(str)
        counts[col] = {"padded": int((s.str.strip() != s).sum()), "question": int((s.str.strip() == "?").sum())}
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    labels = ["Space-padded cells", "'?' cells"]
    wc = [counts["workclass"]["padded"], counts["workclass"]["question"]]
    oc = [counts["occupation"]["padded"], counts["occupation"]["question"]]
    x = np.arange(2)
    ax.bar(x - 0.2, wc, 0.38, label="workclass", color=C["primary"])
    ax.bar(x + 0.2, oc, 0.38, label="occupation", color=C["accent"])
    for xi, (a, b) in enumerate(zip(wc, oc)):
        ax.text(xi - 0.2, a + 300, f"{a:,}", ha="center", fontsize=8.5)
        ax.text(xi + 0.2, b + 300, f"{b:,}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cells")
    ax.set_title("Text-level problems: every text cell is padded, 4,262 are '?'")
    ax.legend()
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig07_text_noise_raw.png")


def fig_raw_hours_spike(df):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.hist(df["hours-per-week"], bins=np.arange(0, 102, 2), color=C["primary"], alpha=0.9)
    ax.axvline(40, color=C["accent"], linestyle="--", linewidth=1.4)
    ax.text(41, ax.get_ylim()[1] * 0.85, "40 h", color=C["accent"], fontsize=9)
    ax.set_xlabel("hours-per-week")
    ax.set_ylabel("Records")
    ax.set_title("Working hours pile up at 40 h and again at 99 h")
    return _save(fig, "fig08_hours_spike_raw.png")


def raw_figures(df: pd.DataFrame) -> list[dict]:
    return [
        {"file": fig_raw_class(df), "caption": "Class distribution before any cleaning"},
        {"file": fig_raw_missing(df), "caption": "Missing values hidden as '?'"},
        {"file": fig_raw_text_noise(df), "caption": "Padding and sentinel values in text columns"},
        {"file": fig_raw_numeric(df), "caption": "Raw numeric distributions"},
        {"file": fig_raw_box(df), "caption": "Outlier check on the numeric columns"},
        {"file": fig_raw_hours_spike(df), "caption": "Working-hours spike at 40 and 99"},
        {"file": fig_raw_income_by(df), "caption": "Income rate by education level (raw)"},
        {"file": fig_raw_corr(df), "caption": "Numeric correlation in the raw file"},
    ]


# ----------------------------------------------------------------------------
# Figures - cleaned data (step 4)
# ----------------------------------------------------------------------------
def fig_clean_missing(raw_df, clean_df):
    raw_missing = (sum(int((raw_df[c].astype(str).str.strip() == "?").sum())
                       for c in raw_df.select_dtypes(include="object").columns)
                   + int(raw_df.isna().sum().sum()))
    clean_missing = int(clean_df.isna().sum().sum())
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    bars = ax.bar(["Raw data", "Cleaned data"], [raw_missing, clean_missing],
                  color=[C["red"], C["green"]], width=0.5)
    for b, v in zip(bars, [raw_missing, clean_missing]):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", fontsize=10)
    ax.set_ylim(0, max(raw_missing, 1) * 1.25)
    ax.set_ylabel("Unresolved cells")
    ax.set_title("Missing values after cleaning: 0")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig09_missing_after.png")


def fig_clean_class(df):
    counts = df[config.TARGET].value_counts().sort_index()
    labels = ["<=50K", ">50K"]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(labels, counts.values, color=[C["primary"], C["accent"]], width=0.5)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 350, f"{v:,} ({v/len(df)*100:.1f}%)",
                ha="center", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_ylabel("Records")
    ax.set_title("Class balance survives cleaning: the imbalance must be handled in modelling")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig10_target_after.png")


def fig_clean_numeric(df):
    cols = ["age", "hours-per-week", "capital_net", "log_capital_net", "has_capital_gain"]
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.2))
    for ax, col in zip(axes, cols):
        ax.hist(df[col], bins=35, color=C["green"], alpha=0.9)
        ax.set_title(col, fontsize=9.5)
    fig.suptitle("Cleaned numeric features, including the engineered capital terms",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig11_numeric_after.png")


def fig_clean_income_by(df):
    order = (df.groupby("education")[config.TARGET].mean().sort_values().index.tolist())
    rates = df.groupby("education")[config.TARGET].mean().reindex(order) * 100
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.barh(order, rates.values, color=C["green"], height=0.62)
    bars[-1].set_color(C["accent"])
    for b, v in zip(bars, rates.values):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_xlabel("Share of records earning >50K (%)")
    ax.set_title("After cleaning: income rate by education, ordered and without duplicates")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig12_income_by_education_clean.png")


def fig_clean_corr(df):
    cols = ["age", "hours-per-week", "capital-gain", "capital-loss", "capital_net",
            "log_capital_net", "has_capital_gain", config.TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "#2b3245")
    ax.grid(False)
    ax.set_title("Correlation after cleaning, including engineered features")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, "fig13_correlation_clean.png")


def fig_clean_unknown(df):
    """How much of the sample carries the 'Unknown' category we kept on purpose."""
    counts = {}
    for col in ["workclass", "occupation", "native-country"]:
        counts[col] = int((df[col] == "Unknown").sum())
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(list(counts), list(counts.values()), color=C["muted"], width=0.5)
    for b, v in zip(bars, counts.values()):
        ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,} ({v/len(df)*100:.1f}%)",
                ha="center", fontsize=9)
    ax.set_ylabel("Records")
    ax.set_title("Missing categories kept as 'Unknown' instead of being imputed away")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig14_unknown_levels.png")


def clean_figures(raw_df, clean_df) -> list[dict]:
    return [
        {"file": fig_clean_missing(raw_df, clean_df), "caption": "Missing values resolved"},
        {"file": fig_clean_class(clean_df), "caption": "Class balance after cleaning"},
        {"file": fig_clean_numeric(clean_df), "caption": "Cleaned and engineered numeric features"},
        {"file": fig_clean_income_by(clean_df), "caption": "Income rate by education after cleaning"},
        {"file": fig_clean_corr(clean_df), "caption": "Correlation after cleaning"},
        {"file": fig_clean_unknown(clean_df), "caption": "Retained 'Unknown' categories"},
    ]


# ----------------------------------------------------------------------------
# Figures - models (steps 5 and 6)
# ----------------------------------------------------------------------------
def fig_confusions(results):
    names = list(results["models"])
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.5))
    for ax, name in zip(axes, names):
        cm = np.array(results["fitted"][name]["cm"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() / 2 else "#2b3245")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["<=50K", ">50K"]); ax.set_yticklabels(["<=50K", ">50K"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nF1 = {results['models'][name]['f1']:.3f}")
        ax.grid(False)
    fig.suptitle("Confusion matrices on the 20% hold-out set", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig15_confusion_matrices.png")


def fig_roc(results):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    colors = [C["primary"], C["accent"], C["green"]]
    for (name, m), col in zip(results["models"].items(), colors):
        fpr, tpr, _ = roc_curve(results["y_test"], results["fitted"][name]["y_prob"])
        ax.plot(fpr, tpr, color=col, linewidth=1.8, label=f"{name} (AUC = {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=C["muted"], linewidth=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the hold-out set")
    ax.legend(loc="lower right", fontsize=8.5)
    return _save(fig, "fig16_roc_curves.png")


def fig_model_metrics(results):
    names = list(results["models"])
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    colors = [C["primary"], C["accent"], C["green"]]
    for i, (name, col) in enumerate(zip(names, colors)):
        vals = [results["models"][name][k] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=name, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", " ").title() for k in keys])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the hold-out set")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5)
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig17_model_comparison.png")


def fig_importance(results):
    pairs = feature_importance(results, "Random Forest", top=14)
    labels = [p[0].replace("cat__", "").replace("num__", "").replace("_", " ") for p in pairs]
    vals = [p[1] for p in pairs]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.barh(labels[::-1], vals[::-1], color=C["primary"], height=0.62)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("What the Random Forest actually uses")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig18_feature_importance.png")


def fig_threshold(results, model_name="Logistic Regression"):
    y_true = results["y_test"]
    prob = results["fitted"][model_name]["y_prob"]
    prec, rec, thr = precision_recall_curve(y_true, prob)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(thr, prec[:-1], color=C["primary"], label="Precision")
    ax.plot(thr, rec[:-1], color=C["accent"], label="Recall")
    ax.axvline(0.5, color=C["muted"], linestyle="--", linewidth=1)
    ax.text(0.505, 0.05, "default 0.50", color=C["muted"], fontsize=8.5)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Precision and recall against the threshold ({model_name})")
    ax.legend()
    return _save(fig, "fig19_threshold.png")


def fig_class_imbalance_effect(df):
    """Same model with and without class weighting: shows the recall trade-off."""
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE,
                                              random_state=config.RANDOM_STATE, stratify=y)
    out = {}
    for label, weight in [("No weighting", None), ("class_weight='balanced'", "balanced")]:
        pipe = Pipeline([("prep", build_preprocessor()),
                         ("model", LogisticRegression(max_iter=2000, class_weight=weight))])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        out[label] = {"precision": float(precision_score(y_te, pred)),
                      "recall": float(recall_score(y_te, pred)),
                      "f1": float(f1_score(y_te, pred))}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(3)
    w = 0.36
    for i, (label, m) in enumerate(out.items()):
        vals = [m["precision"], m["recall"], m["f1"]]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=label,
                      color=[C["primary"], C["accent"]][i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.02); ax.set_ylabel("Score")
    ax.set_title("Effect of handling the class imbalance (logistic regression)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig20_imbalance_effect.png")
    return {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out.items()}


def model_figures(results) -> list[dict]:
    return [
        {"file": fig_confusions(results), "caption": "Confusion matrices for the three models"},
        {"file": fig_roc(results), "caption": "ROC curves and AUC"},
        {"file": fig_model_metrics(results), "caption": "Metric comparison"},
        {"file": fig_importance(results), "caption": "Random Forest feature importance"},
        {"file": fig_threshold(results), "caption": "Precision/recall trade-off by threshold"},
    ]
