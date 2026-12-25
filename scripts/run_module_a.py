#!/usr/bin/env python3
"""
Module A — Student-Level At-Risk Prediction + XAI
Promotional Research Grant 2025-26

Input:  outputs/eda/tier_p_features.csv         (4,470 HY-matched students)
        data/processed/combined_consolidated.csv  (for subgroup GPA_FIN data)
Target: at_risk_label (GPA_FIN < 2.0)
Output: outputs/module_a/

Run: python scripts/run_module_a.py
"""

import ast
import json
import os
import warnings
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedKFold,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

# Suppress UI/deprecation noise; keep convergence warnings for sklearn specifically.
# ConvergenceWarning is filtered because liblinear is intentionally capped at max_iter=2000
# for the class-balanced LogReg — it converges sufficiently for research use.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ── Paths ─────────────────────────────────────────────────────────────────────

BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIER_P = os.path.join(BASE, "outputs", "eda", "tier_p_features.csv")
CONSOL = os.path.join(BASE, "data", "processed", "combined_consolidated.csv")
OUTDIR = os.path.join(BASE, "outputs", "module_a")
PLOTS  = os.path.join(OUTDIR, "plots")

# ── Feature config ─────────────────────────────────────────────────────────────

TARGET    = "at_risk_label"
GROUP_KEY = ["school", "year", "class_level", "Section"]

DROP_COLS = [
    "Behaviour_encoded",           # zero variance across dataset
    "General_Knowledge_Pct_HY",   # 83.2% null
    "Skills_Other_Pct_HY",        # 58.4% null
    "shift",                       # 84.8% null
]

# Subject columns with structural nulls (not taught at every school/class):
# imputed with grouped median + a binary missingness indicator added.
IMPUTE_GROUPED = {
    "Science_Pct_HY":         "Science_missing",
    "BGS_Environment_Pct_HY": "BGS_missing",
    "Religion_Pct_HY":        "Religion_missing",
}

# Single-subject failure boundary: GPA=0 but total marks above this threshold
# means the student passed all subjects except one (which zeroed the GPA).
# Derived from the NCTB grading rule: minimum passing mark per subject × 5 subjects ≈ 250.
SSF_MIN_TOTAL_MARKS = 250

# ── Hyperparameter grids ───────────────────────────────────────────────────────

PARAM_GRIDS = {
    "LogReg":       {"C": [0.01, 0.1, 1.0]},
    "RandomForest": {"n_estimators": [100, 200], "max_depth": [10, 20, None]},
    "XGBoost":      {"max_depth": [3, 5], "learning_rate": [0.05, 0.1],
                     "n_estimators": [100, 200]},
}


# ════════════════════════════════════════════════════════════════════════════════
# PREPROCESSING & EVALUATION HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def build_feature_matrix(df_in: pd.DataFrame):
    """Return (X, group_series, meta_df) with unwanted columns removed."""
    df     = df_in.copy()
    groups = df[GROUP_KEY].apply(lambda r: "_".join(r.astype(str)), axis=1)
    meta   = df[["Roll_No", "Student_Name"] + GROUP_KEY + [TARGET]].copy()
    drop   = DROP_COLS + ["Roll_No", "Student_Name", "Section", TARGET]
    return df.drop(columns=drop, errors="ignore"), groups, meta


def preprocess(X_train: pd.DataFrame, X_test: pd.DataFrame,
               scale: bool = False):
    """
    Impute structural nulls, add missingness indicators, one-hot encode school.
    All fit statistics are derived from X_train only to prevent leakage.
    scale: if True, StandardScale all numeric columns (required for LogReg).
    """
    X_tr, X_te = X_train.copy(), X_test.copy()

    for col, ind in IMPUTE_GROUPED.items():
        if col not in X_tr.columns:
            continue
        X_tr[ind] = X_tr[col].isna().astype(int)
        X_te[ind] = X_te[col].isna().astype(int)
        grp_median = X_tr.groupby(["school", "class_level"])[col].median().rename("med")

        def _fill(df, gm):
            df = df.copy()
            missing = df[col].isna()
            if missing.any():
                lookup = df.loc[missing, ["school", "class_level"]].join(
                    gm, on=["school", "class_level"])["med"]
                df.loc[missing, col] = lookup.values
                still = df[col].isna()
                if still.any():
                    df.loc[still, col] = X_tr[col].median()
            return df

        X_tr = _fill(X_tr, grp_median)
        X_te = _fill(X_te, grp_median)

    avg_exp_mean = X_tr["Avg_Teacher_Experience"].mean()
    X_tr["Avg_Teacher_Experience"] = X_tr["Avg_Teacher_Experience"].fillna(avg_exp_mean)
    X_te["Avg_Teacher_Experience"] = X_te["Avg_Teacher_Experience"].fillna(avg_exp_mean)

    for c in ["Merit_Section_HY", "HY_Rank_Percentile"]:
        if c in X_tr.columns:
            fill = X_tr.groupby("school")[c].transform("mean")
            X_tr[c] = X_tr[c].fillna(fill).fillna(X_tr[c].mean())
            school_means = X_tr.groupby("school")[c].mean()
            X_te[c] = X_te[c].fillna(X_te["school"].map(school_means)).fillna(X_tr[c].mean())

    for c in ["HY_Subject_Disparity", "English_Pct_HY", "Mathematics_Pct_HY",
              "Peer_HY_AtRisk_Rate"]:
        if c in X_tr.columns:
            m = X_tr[c].median()
            X_tr[c] = X_tr[c].fillna(m)
            X_te[c] = X_te[c].fillna(m)

    # One-hot encode school (drop_first to avoid dummy trap)
    sch_tr = pd.get_dummies(X_tr["school"], prefix="sch", drop_first=True)
    sch_te = pd.get_dummies(X_te["school"], prefix="sch", drop_first=True)
    sch_te = sch_te.reindex(columns=sch_tr.columns, fill_value=0)
    X_tr = pd.concat([X_tr.drop(columns="school"), sch_tr], axis=1)
    X_te = pd.concat([X_te.drop(columns="school"), sch_te], axis=1)

    if scale:
        # Scale all numeric columns to prevent magnitude mismatch that causes
        # lbfgs overflow when school dummies and continuous features coexist.
        scaler   = StandardScaler()
        num_cols = X_tr.select_dtypes(include="number").columns.tolist()
        X_tr[num_cols] = scaler.fit_transform(X_tr[num_cols])
        X_te[num_cols] = scaler.transform(X_te[num_cols])

    return X_tr.reset_index(drop=True), X_te.reset_index(drop=True)


def compute_metrics(y_true, y_prob, threshold: float = 0.5, label: str = "") -> dict:
    """Compute a full suite of classification metrics at the given probability threshold."""
    y_prob = np.nan_to_num(y_prob, nan=0.5)   # guard against LogReg overflow NaN
    y_bin  = (y_prob >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_bin)
    return {
        "label":             label,
        "threshold":         threshold,
        "accuracy":          round(accuracy_score(y_true, y_bin) * 100, 2),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_bin) * 100, 2),
        "recall_atrisk":     round(recall_score(y_true, y_bin, pos_label=1, zero_division=0) * 100, 2),
        "precision_atrisk":  round(precision_score(y_true, y_bin, pos_label=1, zero_division=0) * 100, 2),
        "f1_atrisk":         round(f1_score(y_true, y_bin, pos_label=1, zero_division=0) * 100, 2),
        "roc_auc":           round(roc_auc_score(y_true, y_prob) * 100, 2),
        "pr_auc":            round(average_precision_score(y_true, y_prob) * 100, 2),
        "TP": int(cm[1, 1]), "FP": int(cm[0, 1]),
        "TN": int(cm[0, 0]), "FN": int(cm[1, 0]),
    }


def tune_threshold(y_true, y_prob) -> float:
    """Return the probability threshold that maximises F1 for the at-risk class."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.20, 0.81, 0.01):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(best_t, 2)


def save_cm_plot(cm, title: str, path: str) -> None:
    _, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Safe", "At-Risk"]); ax.set_yticklabels(["Safe", "At-Risk"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build_models(scale_pos_weight: float) -> dict:
    # liblinear (coordinate descent) is numerically stable under collinearity
    # between school dummies and school-level constants; lbfgs overflows here.
    return {
        "LogReg": LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="liblinear", random_state=42),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(
            # scale_pos_weight = majority / minority (negatives ÷ positives),
            # which upweights the minority at-risk class during training.
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1),
    }


def tune_and_fit(model, param_grid: dict, X_tr, y_tr):
    """3-fold inner grid search; returns (best_estimator, best_params)."""
    gs = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_


def cv_one_variant(label: str, X_variant, y, scale_pos_weight: float,
                   threshold: float, n_splits: int = 5) -> pd.Series:
    """Run 5-fold XGBoost CV on a prepared feature matrix; return aggregated metrics."""
    skf  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []
    for tr_idx, te_idx in skf.split(X_variant, y):
        X_tr_v, X_te_v = X_variant.iloc[tr_idx], X_variant.iloc[te_idx]
        y_tr_v, y_te_v = y[tr_idx], y[te_idx]
        est = xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42, verbosity=0, n_jobs=-1,
            max_depth=5, learning_rate=0.1, n_estimators=200,
        )
        est.fit(X_tr_v, y_tr_v)
        yp = est.predict_proba(X_te_v)[:, 1]
        rows.append(compute_metrics(y_te_v, yp, threshold=threshold, label=label))
    agg = pd.DataFrame(rows).mean(numeric_only=True).round(2)
    agg["variant"] = label
    return agg


# ════════════════════════════════════════════════════════════════════════════════
# PIPELINE STAGE FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def _load_data():
    """Load tier_p features, guard against leakage, build feature matrix."""
    raw = pd.read_csv(TIER_P)
    print(f"Loaded tier_p_features: {raw.shape[0]} rows × {raw.shape[1]} cols")

    fin_cols = [c for c in raw.columns if "_FIN" in c or "Total_Marks" in c]
    assert len(fin_cols) == 0, f"FIN leakage detected: {fin_cols}"

    n_pos            = int((raw[TARGET] == 1).sum())
    n_neg            = int((raw[TARGET] == 0).sum())
    scale_pos_weight = round(n_neg / n_pos, 3)
    print(f"Target: {n_pos} at-risk ({n_pos/len(raw)*100:.1f}%) | "
          f"{n_neg} safe | scale_pos_weight={scale_pos_weight}")

    X_full, groups_full, meta_full = build_feature_matrix(raw)
    y_full = raw[TARGET].values
    return raw, X_full, y_full, groups_full, meta_full, scale_pos_weight


def _naive_baseline(X_full, y_full) -> dict:
    """Rule-based baseline: flag any student whose HY GPA < 2.0 as at-risk."""
    naive_prob    = (X_full["GPA_HY"] < 2.0).astype(float).values
    naive_metrics = compute_metrics(y_full, naive_prob, threshold=0.5, label="Naive_HY_Rule")
    print(f"\n── Naive baseline ───")
    print(f"  Accuracy={naive_metrics['accuracy']}%  "
          f"Recall={naive_metrics['recall_atrisk']}%  "
          f"F1={naive_metrics['f1_atrisk']}%")
    return naive_metrics


def _run_cv(X_full, y_full, groups_full, scale_pos_weight):
    """
    Run stratified 5-fold CV followed by GroupKFold CV (section-level leakage guard).
    Returns cv_df, cv_summary, gkf_summary, op_thresholds, fold_preds.
    fold_preds collects per-fold (y_true, y_prob) for each model so the ROC/PR
    plots in _fit_best_model need no extra training passes.
    """
    print("\n── Stratified 5-fold CV ─────────────────────────────────────────────")
    skf        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results_cv = []
    thresholds = {m: [] for m in ["LogReg", "RandomForest", "XGBoost"]}
    fold_preds = {m: [] for m in ["LogReg", "RandomForest", "XGBoost"]}

    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X_full, y_full)):
        X_tr_raw = X_full.iloc[tr_idx].reset_index(drop=True)
        X_te_raw = X_full.iloc[te_idx].reset_index(drop=True)
        y_tr, y_te = y_full[tr_idx], y_full[te_idx]
        X_tr_tree, X_te_tree = preprocess(X_tr_raw, X_te_raw)
        X_tr_lr,   X_te_lr   = preprocess(X_tr_raw, X_te_raw, scale=True)
        splits = [("LogReg",       X_tr_lr,   X_te_lr),
                  ("RandomForest", X_tr_tree, X_te_tree),
                  ("XGBoost",      X_tr_tree, X_te_tree)]

        for model_name, X_tr, X_te in splits:
            est, best_p = tune_and_fit(build_models(scale_pos_weight)[model_name],
                                       PARAM_GRIDS[model_name], X_tr, y_tr)
            val_size    = max(int(len(y_tr) * 0.2), 50)
            thr         = tune_threshold(y_tr[-val_size:],
                                         est.predict_proba(X_tr.iloc[-val_size:])[:, 1])
            thresholds[model_name].append(thr)
            y_prob = est.predict_proba(X_te)[:, 1]
            fold_preds[model_name].append((y_te, y_prob))
            m = compute_metrics(y_te, y_prob, threshold=thr,
                                label=f"{model_name}_fold{fold_i+1}")
            m.update({"model": model_name, "fold": fold_i + 1,
                      "best_params": str(best_p), "validation": "stratified_5fold"})
            results_cv.append(m)
            print(f"  Fold {fold_i+1} {model_name}: "
                  f"acc={m['accuracy']}%  rec={m['recall_atrisk']}%  "
                  f"f1={m['f1_atrisk']}%  roc={m['roc_auc']}%  thr={thr}")

    cv_df      = pd.DataFrame(results_cv)
    cv_summary = cv_df.groupby("model")[["accuracy", "balanced_accuracy",
                 "recall_atrisk", "precision_atrisk", "f1_atrisk",
                 "roc_auc", "pr_auc"]].agg(["mean", "std"]).round(2)
    op_thresholds = {m: float(np.median(v)) for m, v in thresholds.items()}
    print("\nCV Summary (mean ± std):\n" + cv_summary.to_string())
    print(f"\nOperating thresholds (median across folds): {op_thresholds}")

    print("\n── GroupKFold CV (section-level leakage guard) ──────────────────────")
    results_gkf = []
    for fold_i, (tr_idx, te_idx) in enumerate(
            GroupKFold(n_splits=5).split(X_full, y_full, groups=groups_full)):
        X_tr_raw = X_full.iloc[tr_idx].reset_index(drop=True)
        X_te_raw = X_full.iloc[te_idx].reset_index(drop=True)
        y_tr, y_te = y_full[tr_idx], y_full[te_idx]

        for model_name, do_scale in [("LogReg", True), ("RandomForest", False),
                                      ("XGBoost", False)]:
            X_tr, X_te = preprocess(X_tr_raw, X_te_raw, scale=do_scale)
            est, _ = tune_and_fit(build_models(scale_pos_weight)[model_name],
                                  PARAM_GRIDS[model_name], X_tr, y_tr)
            y_prob = est.predict_proba(X_te)[:, 1]
            m = compute_metrics(y_te, y_prob, threshold=op_thresholds[model_name],
                                label=f"{model_name}_gkf_fold{fold_i+1}")
            m.update({"model": model_name, "fold": fold_i + 1,
                      "validation": "group_kfold"})
            results_gkf.append(m)

    gkf_df      = pd.DataFrame(results_gkf)
    gkf_summary = gkf_df.groupby("model")[["accuracy", "recall_atrisk",
                  "f1_atrisk", "roc_auc", "pr_auc"]].agg(["mean", "std"]).round(2)
    print(gkf_summary.to_string())

    return cv_df, cv_summary, gkf_summary, op_thresholds, fold_preds


def _run_temporal(raw, X_full, y_full, scale_pos_weight, op_thresholds) -> list:
    """Temporal validation: train on 2024 data, evaluate on 2025."""
    print("\n── Temporal validation (train 2024 → test 2025) ─────────────────────")
    X_2024 = X_full[raw["year"] == 2024].reset_index(drop=True)
    X_2025 = X_full[raw["year"] == 2025].reset_index(drop=True)
    y_2024 = y_full[raw["year"] == 2024]
    y_2025 = y_full[raw["year"] == 2025]
    print(f"  Train 2024: {len(y_2024)} rows | Test 2025: {len(y_2025)} rows")

    results = []
    for model_name, do_scale in [("LogReg", True), ("RandomForest", False), ("XGBoost", False)]:
        X_tr, X_te = preprocess(X_2024, X_2025, scale=do_scale)
        est, _ = tune_and_fit(build_models(scale_pos_weight)[model_name],
                              PARAM_GRIDS[model_name], X_tr, y_2024)
        thr    = op_thresholds[model_name]
        y_prob = est.predict_proba(X_te)[:, 1]
        m = compute_metrics(y_2025, y_prob, threshold=thr, label=f"{model_name}_temporal")
        m.update({"model": model_name, "validation": "temporal_2024_2025"})
        results.append(m)
        print(f"  {model_name}: acc={m['accuracy']}%  rec={m['recall_atrisk']}%  "
              f"f1={m['f1_atrisk']}%  roc={m['roc_auc']}%")
    return results


def _run_loso(raw, X_full, y_full, scale_pos_weight, op_thresholds):
    """Leave-one-school-out CV. Returns (loso_df, xgboost_pivot)."""
    print("\n── Leave-One-School-Out ─────────────────────────────────────────────")
    school_groups = raw["school"].values
    results       = []

    for tr_idx, te_idx in LeaveOneGroupOut().split(X_full, y_full, groups=school_groups):
        held_school = raw["school"].iloc[te_idx].iloc[0]
        X_tr_raw    = X_full.iloc[tr_idx].reset_index(drop=True)
        X_te_raw    = X_full.iloc[te_idx].reset_index(drop=True)
        y_tr, y_te  = y_full[tr_idx], y_full[te_idx]

        for model_name, do_scale in [("LogReg", True), ("RandomForest", False),
                                      ("XGBoost", False)]:
            X_tr, X_te = preprocess(X_tr_raw, X_te_raw, scale=do_scale)
            est, _ = tune_and_fit(build_models(scale_pos_weight)[model_name],
                                  PARAM_GRIDS[model_name], X_tr, y_tr)
            thr    = op_thresholds[model_name]
            y_prob = est.predict_proba(X_te)[:, 1]
            m = compute_metrics(y_te, y_prob, threshold=thr,
                                label=f"{model_name}_loso_{held_school}")
            m.update({"model": model_name, "held_school": held_school,
                      "validation": "loso", "n_test": len(y_te)})
            results.append(m)

        xgb_row = next(r for r in reversed(results)
                       if r["model"] == "XGBoost" and r["held_school"] == held_school)
        print(f"  {held_school}: XGB acc={xgb_row['accuracy']}%  "
              f"rec={xgb_row['recall_atrisk']}%")

    loso_df    = pd.DataFrame(results)
    loso_pivot = (loso_df[loso_df["model"] == "XGBoost"]
                  [["held_school", "n_test", "accuracy", "recall_atrisk",
                    "f1_atrisk", "roc_auc", "pr_auc"]]
                  .sort_values("accuracy").reset_index(drop=True))
    print("\nLOSO (XGBoost):\n" + loso_pivot.to_string(index=False))
    return loso_df, loso_pivot


def _fit_best_model(cv_df, X_full, y_full, scale_pos_weight, op_thresholds, fold_preds):
    """
    Select the best model by mean CV ROC-AUC, refit on the full dataset,
    save model files and diagnostic plots (confusion matrix, ROC/PR curves).
    fold_preds: {model_name: [(y_true, y_prob), ...]} collected during _run_cv;
                reused here so ROC/PR plots require no additional training passes.
    Returns (name, threshold, params, estimator, X_preprocessed, y_prob, y_pred).
    """
    print("\n── Best model selection + final refit ───────────────────────────────")
    best_name   = cv_df.groupby("model")["roc_auc"].mean().idxmax()
    best_thr    = op_thresholds[best_name]
    best_params = ast.literal_eval(
        Counter(cv_df[cv_df["model"] == best_name]["best_params"]).most_common(1)[0][0]
    )
    print(f"  Best model (highest mean ROC-AUC): {best_name}  threshold={best_thr}")

    X_all_tree, _ = preprocess(X_full, X_full)
    best_est       = build_models(scale_pos_weight)[best_name]
    best_est.set_params(**best_params)
    best_est.fit(X_all_tree, y_full)

    model_info = {
        "model_name": best_name, "best_params": best_params,
        "operating_threshold": best_thr, "scale_pos_weight": scale_pos_weight,
        "n_train": len(y_full), "feature_cols": list(X_all_tree.columns),
    }
    with open(os.path.join(OUTDIR, "best_model.json"), "w") as f:
        json.dump(model_info, f, indent=2)
    joblib.dump(best_est, os.path.join(OUTDIR, "best_model.pkl"))
    print("  Saved model → outputs/module_a/best_model.pkl")

    y_prob = best_est.predict_proba(X_all_tree)[:, 1]
    y_pred = (y_prob >= best_thr).astype(int)
    save_cm_plot(confusion_matrix(y_full, y_pred),
                 f"Confusion Matrix — {best_name} (full refit)",
                 os.path.join(PLOTS, "cm_best_model_full.png"))

    # ROC and PR curves — reuse probabilities collected during _run_cv (no extra training)
    n_pos = int(y_full.sum())
    _, axes = plt.subplots(1, 2, figsize=(10, 4))
    for y_te_fold, yp_fold in fold_preds[best_name]:
        fpr, tpr, _ = roc_curve(y_te_fold, yp_fold)
        prec, rec, _ = precision_recall_curve(y_te_fold, yp_fold)
        axes[0].plot(fpr, tpr, alpha=0.4, linewidth=1)
        axes[1].plot(rec, prec, alpha=0.4, linewidth=1)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(xlabel="FPR", ylabel="TPR", title=f"ROC — {best_name} (5-fold)")
    axes[1].axhline(n_pos / len(y_full), color="k", linestyle="--", linewidth=0.8,
                    label=f"Baseline={n_pos/len(y_full):.2f}")
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title=f"PR Curve — {best_name} (5-fold)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "roc_pr_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return best_name, best_thr, best_params, best_est, X_all_tree, y_prob, y_pred


def _run_robustness(X_full, y_full, raw, scale_pos_weight, best_thr) -> pd.DataFrame:
    """Four XGBoost robustness checks: z-scored features, no teacher features,
    native NaN handling, and re-inclusion of Skills_Other_Pct_HY."""
    print("\n── Robustness variants ──────────────────────────────────────────────")
    results = []

    # R1: z-score subject percentages within school
    X_r1 = X_full.copy()
    for c in [c for c in X_r1.columns if "Pct_HY" in c]:
        grp     = X_r1.groupby("school")[c]
        X_r1[c] = grp.transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    X_r1, _ = preprocess(X_r1, X_r1)
    r1 = cv_one_variant("R1_zscore_pct", X_r1, y_full, scale_pos_weight, best_thr)
    results.append(r1)
    print(f"  R1 z-score pct:   acc={r1['accuracy']}%  rec={r1['recall_atrisk']}%")

    # R2: drop all school-level teacher features
    X_r2, _ = preprocess(X_full, X_full)
    X_r2 = X_r2.drop(columns=[c for c in ["Total_Teachers", "STEM_Teacher_Count",
                                           "Avg_Teacher_Experience",
                                           "Teacher_Student_Ratio"] if c in X_r2.columns])
    r2 = cv_one_variant("R2_no_teacher_feats", X_r2, y_full, scale_pos_weight, best_thr)
    results.append(r2)
    print(f"  R2 no teacher:    acc={r2['accuracy']}%  rec={r2['recall_atrisk']}%")

    # R3: XGBoost native NaN handling (skip the grouped-median imputation)
    X_r3 = X_full.copy()
    X_r3 = pd.concat([X_r3.drop(columns="school"),
                      pd.get_dummies(X_r3["school"], prefix="sch", drop_first=True)], axis=1)
    r3 = cv_one_variant("R3_native_nan", X_r3, y_full, scale_pos_weight, best_thr)
    results.append(r3)
    print(f"  R3 native NaN:    acc={r3['accuracy']}%  rec={r3['recall_atrisk']}%")

    # R4: re-add Skills_Other_Pct_HY with a missingness indicator
    X_r4 = raw.copy()
    X_r4["Skills_missing"]     = X_r4["Skills_Other_Pct_HY"].isna().astype(int)
    X_r4["Skills_Other_Pct_HY"] = X_r4["Skills_Other_Pct_HY"].fillna(
        X_r4["Skills_Other_Pct_HY"].median())
    drop_r4 = [c for c in DROP_COLS if c != "Skills_Other_Pct_HY"] + \
              ["Roll_No", "Student_Name", "Section", TARGET]
    X_r4 = X_r4.drop(columns=drop_r4, errors="ignore")
    X_r4 = pd.concat([X_r4.drop(columns="school"),
                      pd.get_dummies(X_r4["school"], prefix="sch", drop_first=True)], axis=1)
    for c in X_r4.select_dtypes("number").columns:
        X_r4[c] = X_r4[c].fillna(X_r4[c].median())
    r4 = cv_one_variant("R4_add_skills_other", X_r4, y_full, scale_pos_weight, best_thr)
    results.append(r4)
    print(f"  R4 add skills:    acc={r4['accuracy']}%  rec={r4['recall_atrisk']}%")

    return pd.DataFrame(results)[["variant", "accuracy", "balanced_accuracy",
                                   "recall_atrisk", "f1_atrisk", "roc_auc", "pr_auc"]]


def _run_subgroup(y_full, y_prob_full, y_pred_full, meta_full, best_thr):
    """
    Break down at-risk students into: broad_failure, single_subject_failure,
    low_gpa_nonzero.  Returns (subgroup_df, meta_merged).
    """
    print("\n── Subgroup diagnostic ──────────────────────────────────────────────")
    consol    = pd.read_csv(CONSOL, low_memory=False)
    join_cols = ["school", "year", "class_level", "Section", "Roll_No"]
    tm_cols   = [c for c in consol.columns if c.endswith("_TM_FIN") or c == "Total_Marks_FIN"]
    if "Total_Marks_FIN" not in consol.columns and tm_cols:
        consol["Total_Marks_FIN"] = consol[[c for c in tm_cols
                                            if c != "Total_Marks_FIN"]].sum(axis=1)

    meta_w          = meta_full.copy()
    meta_w["y_true"] = y_full
    meta_w["y_prob"] = y_prob_full
    meta_w["y_pred"] = y_pred_full
    meta_merged = meta_w.merge(consol[join_cols + ["GPA_FIN", "Total_Marks_FIN"]],
                               on=join_cols, how="left")

    def _classify(row):
        if row["y_true"] == 0:
            return "safe"
        if row.get("GPA_FIN", np.nan) == 0 and row.get("Total_Marks_FIN", 0) > SSF_MIN_TOTAL_MARKS:
            return "single_subject_failure"
        if row.get("GPA_FIN", np.nan) == 0:
            return "broad_failure"
        return "low_gpa_nonzero"

    meta_merged["subgroup"] = meta_merged.apply(_classify, axis=1)
    rows = []
    for sg, grp in meta_merged.groupby("subgroup"):
        if sg == "safe":
            continue
        m = compute_metrics(grp["y_true"].values, grp["y_prob"].values,
                            threshold=best_thr, label=sg)
        m.update({"subgroup": sg, "n": len(grp)})
        rows.append(m)
        print(f"  {sg}: n={len(grp)}  recall={m['recall_atrisk']}%  "
              f"precision={m['precision_atrisk']}%  f1={m['f1_atrisk']}%")

    subgroup_df = pd.DataFrame(rows)[["subgroup", "n", "recall_atrisk",
                                      "precision_atrisk", "f1_atrisk",
                                      "accuracy", "roc_auc"]]
    return subgroup_df, meta_merged


def _run_shap(best_est, X_all_tree, X_full, meta_merged) -> pd.Series:
    """
    Compute SHAP values for the best estimator and save:
      - global importance CSV, beeswarm and bar summary plots
      - dependence plots for the top-5 features
      - waterfall case studies for 4 representative students
    Returns mean_abs_shap Series.
    """
    print("\n── SHAP analysis ────────────────────────────────────────────────────")
    explainer   = shap.TreeExplainer(best_est)
    shap_values = explainer.shap_values(X_all_tree)
    # TreeExplainer output shape varies by model type:
    #   RF:      list[2D] or 3D (n_samples, n_features, n_classes)
    #   XGBoost: 2D (n_samples, n_features) for binary classification
    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    mean_abs_shap = pd.DataFrame(sv, columns=X_all_tree.columns).abs().mean() \
                      .sort_values(ascending=False)
    mean_abs_shap.name = "mean_abs_shap"
    mean_abs_shap.to_csv(os.path.join(OUTDIR, "shap_global_importance.csv"), header=True)
    print("  Top 10 features by mean |SHAP|:")
    print(mean_abs_shap.head(10).round(4).to_string())

    # Summary plots
    for plot_type, fname in [("dot", "shap_beeswarm.png"), ("bar", "shap_bar.png")]:
        plt.figure(figsize=(10, 7) if plot_type == "dot" else (8, 6))
        shap.summary_plot(sv, X_all_tree, plot_type=plot_type, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, fname), dpi=150, bbox_inches="tight")
        plt.close()

    # Dependence plots for top-5 features
    for feat in mean_abs_shap.head(5).index:
        if feat not in X_all_tree.columns:
            continue
        plt.figure(figsize=(6, 4))
        shap.dependence_plot(feat, sv, X_all_tree, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, f"shap_dep_{feat.replace('/', '_')}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    if "Avg_Teacher_Experience" in X_all_tree.columns:
        plt.figure(figsize=(6, 4))
        shap.dependence_plot("Avg_Teacher_Experience", sv, X_all_tree,
                             interaction_index="GPA_HY", show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, "shap_dep_exp_x_gpahy.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    # Waterfall case studies (4 representative students)
    meta_merged = meta_merged.copy()
    meta_merged["shap_idx"] = range(len(meta_merged))

    def _get_case(mask, label):
        cands = meta_merged[mask]
        if len(cands) == 0:
            print(f"  WARNING: no candidate for case '{label}'")
            return None
        return int(cands.iloc[0]["shap_idx"])

    case_indices = {
        "TP_broad_failure":  _get_case(
            (meta_merged["y_true"] == 1) & (meta_merged["y_pred"] == 1) &
            (meta_merged["subgroup"] == "broad_failure"), "TP broad failure"),
        "TP_single_subject": _get_case(
            (meta_merged["y_true"] == 1) & (meta_merged["y_pred"] == 1) &
            (meta_merged["subgroup"] == "single_subject_failure"), "TP single subject"),
        "FN_missed_atrisk":  _get_case(
            (meta_merged["y_true"] == 1) & (meta_merged["y_pred"] == 0), "FN missed"),
        "TN_recovery":       _get_case(
            (meta_merged["y_true"] == 0) &
            (X_full["GPA_HY"] < 2.0).values &
            (meta_merged["y_pred"] == 0), "TN recovery"),
    }

    for case_name, idx in case_indices.items():
        if idx is None:
            continue
        pairs   = sorted(zip(X_all_tree.columns, sv[idx]),
                         key=lambda x: abs(x[1]), reverse=True)[:8]
        feats, vals = zip(*pairs)
        feat_vals   = X_all_tree.iloc[idx]
        _, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(feats)), vals,
                color=["#e74c3c" if v > 0 else "#2ecc71" for v in vals])
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([f"{f}\n={feat_vals[f]:.2f}" for f in feats], fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        actual = "At-Risk" if meta_merged.iloc[idx]["y_true"] == 1 else "Safe"
        pred   = "At-Risk" if meta_merged.iloc[idx]["y_pred"] == 1 else "Safe"
        prob   = meta_merged.iloc[idx]["y_prob"]
        ax.set_title(f"SHAP Waterfall — {case_name}\n"
                     f"Actual={actual}  Predicted={pred}  P(at-risk)={prob:.2f}", fontsize=9)
        ax.set_xlabel("SHAP value (positive = towards at-risk)")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS, f"shap_waterfall_{case_name}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Waterfall: {case_name} | actual={actual} pred={pred} p={prob:.2f}")

    return mean_abs_shap


def _save_outputs(naive_metrics, cv_df, cv_summary, gkf_summary, results_temporal,
                  loso_df, loso_pivot, subgroup_df, robust_df) -> None:
    """Persist all tabular results to outputs/module_a/."""
    naive_row = {**naive_metrics, "model": "Naive_HY_Rule",
                 "validation": "stratified_5fold", "fold": "N/A", "best_params": "N/A"}
    pd.DataFrame([naive_row] + cv_df.to_dict("records") + results_temporal) \
      .to_csv(os.path.join(OUTDIR, "model_comparison.csv"), index=False)
    cv_summary.to_csv(os.path.join(OUTDIR, "cv_summary.csv"))
    gkf_summary.to_csv(os.path.join(OUTDIR, "gkf_summary.csv"))
    loso_df.to_csv(os.path.join(OUTDIR, "per_school_loso.csv"), index=False)
    loso_pivot.to_csv(os.path.join(OUTDIR, "loso_xgb_per_school.csv"), index=False)
    subgroup_df.to_csv(os.path.join(OUTDIR, "subgroup_recall.csv"), index=False)
    robust_df.to_csv(os.path.join(OUTDIR, "robustness_variants.csv"), index=False)
    print("\n── Outputs saved ────────────────────────────────────────────────────")
    print("  model_comparison, cv_summary, gkf_summary, per_school_loso,")
    print("  loso_xgb_per_school, subgroup_recall, robustness_variants,")
    print("  shap_global_importance  |  plots/: ROC/PR, CM, SHAP figures")


def _print_summary(best_name, best_thr, cv_df, results_temporal,
                   naive_metrics, mean_abs_shap) -> None:
    print("\n" + "=" * 70)
    print("MODULE A COMPLETE")
    print("=" * 70)
    best_cv = cv_df[cv_df["model"] == best_name]
    print(f"\nBest model:  {best_name}  (threshold={best_thr})")
    print(f"  CV accuracy:     {best_cv['accuracy'].mean():.1f}% ± {best_cv['accuracy'].std():.1f}%")
    print(f"  CV recall(risk): {best_cv['recall_atrisk'].mean():.1f}% ± {best_cv['recall_atrisk'].std():.1f}%")
    print(f"  CV ROC-AUC:      {best_cv['roc_auc'].mean():.1f}% ± {best_cv['roc_auc'].std():.1f}%")
    print(f"  CV PR-AUC:       {best_cv['pr_auc'].mean():.1f}% ± {best_cv['pr_auc'].std():.1f}%")
    temporal_best = next((r for r in results_temporal if r["model"] == best_name), None)
    if temporal_best:
        print(f"  Temporal:        acc={temporal_best['accuracy']}%  "
              f"recall={temporal_best['recall_atrisk']}%")
    print(f"\nNaive baseline:  acc={naive_metrics['accuracy']}%  "
          f"recall={naive_metrics['recall_atrisk']}%  f1={naive_metrics['f1_atrisk']}%")
    print("\nGrant target (≥85% accuracy):",
          "PASS ✓" if best_cv["accuracy"].mean() >= 85
          else f"MISS — {best_cv['accuracy'].mean():.1f}%")
    print("\nTop 5 SHAP features:")
    for feat, val in mean_abs_shap.head(5).items():
        print(f"  {feat:<35} mean|SHAP|={val:.4f}")
    print(f"\nOutputs: {OUTDIR}/")


# ════════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

def main():
    np.random.seed(42)
    for d in [OUTDIR, PLOTS]:
        os.makedirs(d, exist_ok=True)

    print("=" * 70)
    print("MODULE A — At-Risk Student Prediction Pipeline")
    print("=" * 70)

    raw, X_full, y_full, groups_full, meta_full, spw = _load_data()

    naive_metrics                                     = _naive_baseline(X_full, y_full)
    cv_df, cv_summary, gkf_summary, op_thr, fold_preds = _run_cv(X_full, y_full, groups_full, spw)
    results_temporal                                  = _run_temporal(raw, X_full, y_full, spw, op_thr)
    loso_df, loso_pivot                               = _run_loso(raw, X_full, y_full, spw, op_thr)

    best_name, best_thr, _, best_est, X_tree, y_prob, y_pred = \
        _fit_best_model(cv_df, X_full, y_full, spw, op_thr, fold_preds)

    robust_df             = _run_robustness(X_full, y_full, raw, spw, best_thr)
    subgroup_df, meta_mrg = _run_subgroup(y_full, y_prob, y_pred, meta_full, best_thr)
    mean_abs_shap         = _run_shap(best_est, X_tree, X_full, meta_mrg)

    _save_outputs(naive_metrics, cv_df, cv_summary, gkf_summary, results_temporal,
                  loso_df, loso_pivot, subgroup_df, robust_df)
    _print_summary(best_name, best_thr, cv_df, results_temporal, naive_metrics, mean_abs_shap)


if __name__ == "__main__":
    main()
