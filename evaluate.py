"""
Shared evaluation toolkit for the diabetes readmission project.

Every teammate uses these functions so that all models are loaded, scored and
plotted the same way, and the results table in the report is a fair comparison.

Typical use
    from evaluate import load_splits, evaluate, plot_results, save_result, show_results

    data = load_splits()                      # run preprocess.py first
    model = SomeModel().fit(data.X_train, data.y_train)
    metrics = evaluate(model, data, "Some model")
    plot_results(model, data, "Some model")
    save_result(metrics)
    show_results()

Rules
  * Choose models, settings and thresholds using the VALIDATION set only.
  * Call final_test() once per final model, at the very end of the project.
"""

import os
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

TARGET = "readmitted_30"
ID_COLS = ["encounter_id", "patient_nbr"]

DATA_DIR = "data/processed/model_ready"
RESULTS_PATH = "results/val_results.csv"
TEST_RESULTS_PATH = "results/test_results.csv"


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def load_splits(data_dir=DATA_DIR):
    """Load the train / val / test files made by preprocess.py.

    Returns an object with:
      X_train, y_train, X_val, y_val, X_test, y_test   features and answers
      groups_train      patient ID of each training row, for grouped
                        cross-validation (keeps a patient's stays together)
      feature_names     the 168 feature column names
    """
    if not os.path.exists(os.path.join(data_dir, "train.csv")):
        raise FileNotFoundError(
            f"No data in {data_dir}/. Run `python3 preprocess.py` first."
        )

    data = SimpleNamespace()
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
        setattr(data, f"X_{split}", df.drop(columns=ID_COLS + [TARGET]))
        setattr(data, f"y_{split}", df[TARGET])
        if split == "train":
            data.groups_train = df["patient_nbr"]

    data.feature_names = list(data.X_train.columns)
    print(
        f"Loaded {len(data.feature_names)} features | "
        f"train {len(data.y_train):,}  val {len(data.y_val):,}  test {len(data.y_test):,} rows | "
        f"readmitted rate in train: {data.y_train.mean():.2%}"
    )
    return data


# --------------------------------------------------------------------------- #
# 2. Scoring
# --------------------------------------------------------------------------- #
def get_scores(model, X):
    """The model's risk score for each row: higher = more likely readmitted.

    Most models give a probability (predict_proba). A few, like a linear SVM,
    only give a raw score (decision_function); the ranking metrics still work.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, scores, threshold=0.5):
    """All the numbers we report for one model on one dataset.

    threshold: a row is predicted "readmitted" when its score >= threshold.
    """
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        # Ranking quality: does not depend on the threshold.
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        # Decision quality at the chosen threshold.
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "threshold": threshold,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def pick_threshold(model, data):
    """Find the threshold that gives the best F1 on the VALIDATION set.

    The default 0.5 is rarely right when only ~11% of rows are positive,
    so each model gets its own cutoff, chosen on validation data only.
    """
    scores = get_scores(model, data.X_val)
    precision, recall, thresholds = precision_recall_curve(data.y_val, scores)
    # precision/recall have one more value than thresholds; drop the last.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1))
    print(
        f"Best threshold on validation: {thresholds[best]:.3f} "
        f"(F1 {f1[best]:.3f}, recall {recall[best]:.3f}, precision {precision[best]:.3f})"
    )
    return float(thresholds[best])


def evaluate(model, data, name, threshold=0.5):
    """Score a trained model on the VALIDATION set and print the results."""
    scores = get_scores(model, data.X_val)
    metrics = {"model": name, **compute_metrics(data.y_val, scores, threshold)}
    _print_metrics(metrics, "validation")
    return metrics


def _print_metrics(m, split):
    print(f"\n{m['model']}  ({split} set, threshold {m['threshold']:.3f})")
    print(f"  ROC-AUC   {m['roc_auc']:.3f}    PR-AUC    {m['pr_auc']:.3f}")
    print(f"  Recall    {m['recall']:.3f}    Precision {m['precision']:.3f}    F1 {m['f1']:.3f}")
    print(f"  Accuracy  {m['accuracy']:.3f}")
    print(f"  Caught {m['tp']:,} of {m['tp'] + m['fn']:,} readmissions, "
          f"with {m['fp']:,} false alarms")


# --------------------------------------------------------------------------- #
# 3. Plots
# --------------------------------------------------------------------------- #
def plot_results(model, data, name, threshold=0.5, save_dir="results/figures", split="val"):
    """Confusion matrix, ROC curve and precision-recall curve on VALIDATION
    (default) or, with split="test", on the TEST set (only for final models).

    The figure is also saved as a PNG for the report.
    """
    X, y = (data.X_test, data.y_test) if split == "test" else (data.X_val, data.y_val)
    scores = get_scores(model, X)
    y_pred = (scores >= threshold).astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Confusion matrix: counts of right and wrong predictions
    ConfusionMatrixDisplay(
        confusion_matrix(y, y_pred, labels=[0, 1]),
        display_labels=["Not readmitted", "Readmitted"],
    ).plot(ax=axes[0], colorbar=False, values_format=",")
    axes[0].set_title(f"Confusion matrix (threshold {threshold:.2f})")

    # ROC curve: the diagonal is a coin flip
    fpr, tpr, _ = roc_curve(y, scores)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, scores):.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="grey", label="Coin flip")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate (recall)",
                title="ROC curve")
    axes[1].legend(loc="lower right")

    # Precision-recall curve: the flat line is the share of readmissions
    precision, recall, _ = precision_recall_curve(y, scores)
    axes[2].plot(recall, precision, drawstyle="steps-post", label=f"AP = {average_precision_score(y, scores):.3f}")
    axes[2].axhline(y.mean(), ls="--", color="grey", label=f"Random ({y.mean():.3f})")
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve",
                xlim=(0, 1), ylim=(0, 1))
    axes[2].legend(loc="upper right")

    fig.suptitle(f"{name} ({'test' if split == 'test' else 'validation'} set)", fontsize=13)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{_slug(name)}_{split}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {path}")
    return fig


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


# --------------------------------------------------------------------------- #
# 4. Results table
# --------------------------------------------------------------------------- #
def save_result(metrics, path=RESULTS_PATH):
    """Add (or replace) this model's row in the shared results CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = pd.DataFrame([metrics])
    if os.path.exists(path):
        old = pd.read_csv(path)
        row = pd.concat([old[old["model"] != metrics["model"]], row], ignore_index=True)
    row.to_csv(path, index=False)
    print(f"Saved '{metrics['model']}' to {path}")


def show_results(path=RESULTS_PATH, sort_by="roc_auc"):
    """The comparison table of every saved model, best first."""
    df = pd.read_csv(path).sort_values(sort_by, ascending=False)
    cols = ["model", "roc_auc", "pr_auc", "recall", "precision", "f1", "accuracy", "threshold"]
    return df[cols].reset_index(drop=True).round(3)


# --------------------------------------------------------------------------- #
# 5. Final test (run once, at the end)
# --------------------------------------------------------------------------- #
def final_test(model, data, name, threshold=0.5):
    """Score a FINAL model on the TEST set and save it to the test results.

    Only call this after every choice (model, settings, threshold) has been
    made on the validation set. Looking at test scores and then changing the
    model makes the test score meaningless.
    """
    scores = get_scores(model, data.X_test)
    metrics = {"model": name, **compute_metrics(data.y_test, scores, threshold)}
    _print_metrics(metrics, "TEST")
    save_result(metrics, TEST_RESULTS_PATH)
    return metrics
