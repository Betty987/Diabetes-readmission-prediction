#!/usr/bin/env python3
"""
Ensemble methods for 30-day readmission prediction (lecture: Ensemble Learning).

Models
  1. Random Forest  (bagging + random feature subsets, majority vote of trees)
  2. AdaBoost       (boosting: re-weight misclassified rows, weighted vote)
  3. Combinations of different algorithms (kNN + Decision Tree + Random Forest)
       a. Majority vote  - each model votes with its own validation threshold
       b. Weighted vote  - average of probabilities, weighted by how much
                           better than random each model is on validation
       c. Stacking       - a logistic regression learns how to combine them

Procedure (same for every model)
  * fit on TRAIN
  * choose settings by ROC-AUC on VALIDATION
  * choose the decision threshold by F1 on VALIDATION (evaluate.pick_threshold)
  * report TRAIN and VALIDATION metrics
  * TEST is scored only with --test, once all choices are final

Usage
  python3 ensemble.py            # tune + train/val results
  python3 ensemble.py --quick    # smaller grids, for a fast check
  python3 ensemble.py --test     # also score the final models on TEST (run once)

Requires: run `python3 preprocess.py` first. Uses the shared evaluate.py.
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")  # save figures without a display (e.g. on erdos)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from evaluate import (compute_metrics, final_test, get_scores, load_splits,
                      pick_threshold, plot_results, save_result)

SEED = 42
OUT_DIR = "results"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def full_metrics(y, scores, threshold):
    """evaluate.compute_metrics plus the false positive / false negative rates."""
    m = compute_metrics(y, scores, threshold)
    m["fpr"] = m["fp"] / max(m["fp"] + m["tn"], 1)   # healthy patients flagged
    m["fnr"] = m["fn"] / max(m["fn"] + m["tp"], 1)   # readmissions missed
    return m


def report_rows(name, model, data, threshold, include_test=False):
    """Train / val (/ test) metrics for one final model, as table rows."""
    splits = [("train", data.X_train, data.y_train), ("val", data.X_val, data.y_val)]
    if include_test:
        splits.append(("test", data.X_test, data.y_test))
    rows = []
    for split, X, y in splits:
        m = full_metrics(y, get_scores(model, X), threshold)
        rows.append({"model": name, "split": split, **m})
    return rows


def tune(name, make_model, grid, data, fit_kwargs_fn=None):
    """Fit one model per setting on train, keep the best ROC-AUC on validation."""
    log, best = [], None
    for params in grid:
        t0 = time.time()
        model = make_model(params)
        fit_kwargs = fit_kwargs_fn(params, data) if fit_kwargs_fn else {}
        model.fit(data.X_train, data.y_train, **fit_kwargs)
        auc = roc_auc_score(data.y_val, get_scores(model, data.X_val))
        secs = time.time() - t0
        print(f"  {name} {params}  val ROC-AUC {auc:.4f}  ({secs:.0f}s)")
        log.append({"model": name, "params": str(params), "val_roc_auc": auc, "seconds": secs})
        if best is None or auc > best[0]:
            best = (auc, params, model)
    print(f"  -> best {name}: {best[1]} (val ROC-AUC {best[0]:.4f})")
    return best[2], best[1], log


class MajorityVote:
    """Slide 'Majority vote': each model votes 0/1 with its own threshold;
    predict 'readmitted' when more than half of the models say so.
    get_scores() sees the share of votes (0, 1/3, 2/3, 1)."""

    def __init__(self, models, thresholds):
        self.models, self.thresholds = models, thresholds

    def predict_proba(self, X):
        votes = np.mean([get_scores(m, X) >= t for m, t in zip(self.models, self.thresholds)], axis=0)
        return np.column_stack([1 - votes, votes])


class WeightedVote:
    """Slide 'Weighted vote': weighted average of the models' probabilities.
    Weight = validation ROC-AUC - 0.5, i.e. how much better than random
    guessing each model is (accuracy is useless as a weight here: predicting
    'not readmitted' for everyone is already ~89% accurate)."""

    def __init__(self, models, weights):
        self.models = models
        self.weights = np.asarray(weights) / np.sum(weights)

    def predict_proba(self, X):
        p = sum(w * get_scores(m, X) for m, w in zip(self.models, self.weights))
        return np.column_stack([1 - p, p])


def plot_feature_importance(model, feature_names, path, top=15):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    imp.to_csv(path.replace(".png", ".csv"), header=["importance"])
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.tail(top).plot.barh(ax=ax, color="#4C72B0")
    ax.set(title=f"Random Forest: top {top} features (impurity importance)",
           xlabel="Mean decrease in impurity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved feature importance to {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smaller grids (fast check)")
    ap.add_argument("--test", action="store_true",
                    help="also score final models on the TEST set (do this once, at the end)")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    data = load_splits()
    rows, tuning_log, finals = [], [], {}
    t_start = time.time()

    # ---- 0. Baseline: always predict "not readmitted" --------------------- #
    class AlwaysNo:
        def predict_proba(self, X):
            return np.column_stack([np.ones(len(X)), np.zeros(len(X))])
    rows += report_rows("Baseline (always 'not readmitted')", AlwaysNo(), data, 0.5, args.test)

    # ---- 1. Random Forest (bagging) --------------------------------------- #
    print("\n[1] Random Forest")
    rf_grid = [
        {"min_samples_leaf": leaf, "max_features": "sqrt", "class_weight": cw}
        for leaf in ([1, 20] if args.quick else [1, 5, 20])     # 1 = full, unpruned trees
        for cw in [None, "balanced_subsample"]
    ]
    rf, rf_params, log = tune(
        "Random Forest",
        lambda p: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED, **p),
        rf_grid, data)
    tuning_log += log
    finals["Random Forest"] = rf

    # ---- 2. AdaBoost (boosting) ------------------------------------------- #
    print("\n[2] AdaBoost")
    ada_grid = [
        {"depth": d, "learning_rate": lr, "balanced_start": bal}
        for d in ([1, 2] if args.quick else [1, 2, 3])
        for lr in ([1.0] if args.quick else [0.5, 1.0])
        for bal in [False, True]
    ]
    ada, ada_params, log = tune(
        "AdaBoost",
        lambda p: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=p["depth"], random_state=SEED),
            n_estimators=200, learning_rate=p["learning_rate"], random_state=SEED),
        ada_grid, data,
        # balanced_start: initial row weights D1 favour the rare class instead of 1/m
        fit_kwargs_fn=lambda p, d: (
            {"sample_weight": compute_sample_weight("balanced", d.y_train)}
            if p["balanced_start"] else {}))
    tuning_log += log
    finals["AdaBoost"] = ada

    # ---- 3. Combining different algorithms -------------------------------- #
    # Base models: the teammates' tuned kNN (Kwadwo Twumasi, knn.ipynb) and
    # Decision Tree (Abraham Diress, 02_decision_tree.ipynb).
    print("\n[3] Base models for combining: kNN, Decision Tree, Random Forest")
    knn = KNeighborsClassifier(n_neighbors=1601, n_jobs=-1)
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                                  class_weight="balanced", random_state=SEED)
    for name, m in [("kNN (k=1601)", knn), ("Decision Tree (depth 4)", tree)]:
        t0 = time.time()
        m.fit(data.X_train, data.y_train)
        print(f"  {name} fitted ({time.time() - t0:.0f}s)")
        finals[name] = m
    base = [("knn", knn), ("tree", tree), ("rf", rf)]

    print("  scoring base models on validation (kNN prediction is slow)...")
    base_thresholds, base_aucs = [], []
    for _, m in base:
        base_thresholds.append(pick_threshold(m, data))
        base_aucs.append(roc_auc_score(data.y_val, get_scores(m, data.X_val)))

    finals["Majority Vote (kNN+Tree+RF)"] = MajorityVote([m for _, m in base], base_thresholds)
    finals["Weighted Vote (kNN+Tree+RF)"] = WeightedVote([m for _, m in base],
                                                         [a - 0.5 for a in base_aucs])
    print("  weighted-vote weights:",
          {n: round(float(w), 3) for (n, _), w in zip(base, finals["Weighted Vote (kNN+Tree+RF)"].weights)})

    print("  fitting stacking (5-fold, grouped by patient)...")
    t0 = time.time()
    # Out-of-fold predictions must keep each patient's stays in the same fold.
    folds = list(GroupKFold(n_splits=5).split(data.X_train, data.y_train, data.groups_train))
    stack = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
        stack_method="predict_proba", cv=folds, n_jobs=1)
    stack.fit(data.X_train, data.y_train)
    print(f"  stacking fitted ({time.time() - t0:.0f}s); "
          f"meta-learner weights {dict(zip([n for n, _ in base], [round(float(c), 3) for c in stack.final_estimator_.coef_[0]]))}")
    finals["Stacking (kNN+Tree+RF -> LogReg)"] = stack

    # ---- 4. Thresholds, results, figures ---------------------------------- #
    print("\n[4] Final models: threshold on validation, train/val results")
    for name, model in finals.items():
        print(f"\n--- {name}")
        thr = pick_threshold(model, data)
        rows += report_rows(name, model, data, thr, args.test)
        val_m = full_metrics(data.y_val, get_scores(model, data.X_val), thr)
        save_result({"model": name, **val_m})          # shared results/val_results.csv
        plot_results(model, data, name, threshold=thr)
        plt.close("all")
        if args.test:
            final_test(model, data, name, threshold=thr)   # shared results/test_results.csv
            plot_results(model, data, name, threshold=thr, split="test")
            plt.close("all")

    plot_feature_importance(rf, data.feature_names,
                            os.path.join(OUT_DIR, "figures", "rf_feature_importance.png"))

    # ---- 5. Save + print the comparison table ----------------------------- #
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "ensemble_results.csv"), index=False)
    pd.DataFrame(tuning_log).to_csv(os.path.join(OUT_DIR, "ensemble_tuning.csv"), index=False)

    cols = ["accuracy", "fpr", "fnr", "recall", "precision", "f1", "roc_auc", "pr_auc"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    for split in [s for s in ["train", "val", "test"] if s in res["split"].unique()]:
        print(f"\n=== {split.upper()} ===")
        print(res[res.split == split].set_index("model")[cols + ["threshold"]].round(3).to_string())
    print(f"\nChosen settings: Random Forest {rf_params} | AdaBoost {ada_params}")
    print(f"Saved results/ensemble_results.csv, results/ensemble_tuning.csv, results/figures/")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
