"""Per-fold metrics and result files (Section 5.3).

Scores are macro-averaged over classes and reported per fold, so the mean and
standard deviation in the paper are over the leave-one-subject-out folds.
"""
import csv
import os
import threading

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import ATK_NEGATIVE, ATK_POSITIVE, COM_ATK_CLASS
from util import ensure_parent_dir

_save_lock = threading.Lock()

ATTACK_CSV_FIELDS = [
    "fold",
    "atk_precision", "atk_recall", "atk_f1",
    "legit_precision", "legit_recall", "legit_f1",
    "macro_precision", "macro_recall", "macro_f1",
    "accuracy",
]


def make_activity_csv_fields(act_classes):
    fields = ["fold"]
    for cls in act_classes:
        fields += [f"act{cls}_precision", f"act{cls}_recall", f"act{cls}_f1"]
    return fields + ["macro_precision", "macro_recall", "macro_f1", "accuracy"]


def make_combined_csv_fields():
    return ["fold",
            "atk_precision", "atk_recall", "atk_f1",
            "act_macro_precision", "act_macro_recall", "act_macro_f1",
            "macro_precision", "macro_recall", "macro_f1",
            "accuracy"]


def get_activity_classes(act_label):
    return sorted(np.unique(act_label).astype(int).tolist())


def _present(y_true, labels):
    """The subset of `labels` occurring in y_true, order preserved.

    A held-out subject need not perform every activity; averaging over absent
    classes would score the fold against classes it cannot contain.
    """
    seen = {int(v) for v in np.asarray(y_true).ravel()}
    keep = [c for c in labels if int(c) in seen]
    return keep if keep else list(labels)


def attack_metric_row(fold_id, y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[ATK_POSITIVE, ATK_NEGATIVE],
        average=None, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {"fold": fold_id,
            "atk_precision": p[0], "atk_recall": r[0], "atk_f1": f1[0],
            "legit_precision": p[1], "legit_recall": r[1], "legit_f1": f1[1],
            "macro_precision": mp, "macro_recall": mr, "macro_f1": mf1,
            "accuracy": accuracy_score(y_true, y_pred)}


def activity_metric_row(fold_id, y_true, y_pred, act_classes):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=act_classes, average=None, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=_present(y_true, act_classes),
        average="macro", zero_division=0)
    row = {"fold": fold_id, "macro_precision": mp, "macro_recall": mr,
           "macro_f1": mf1, "accuracy": accuracy_score(y_true, y_pred)}
    for i, cls in enumerate(act_classes):
        row[f"act{cls}_precision"] = p[i]
        row[f"act{cls}_recall"] = r[i]
        row[f"act{cls}_f1"] = f1[i]
    return row


def combined_metric_row(fold_id, y_true, y_pred, com_classes,
                        y_act_true, y_act_pred, act_classes):
    """The combined task rewards a method only when both branches are right
    on the same window."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[COM_ATK_CLASS], average=None, zero_division=0)
    ap, ar, af1, _ = precision_recall_fscore_support(
        y_act_true, y_act_pred, labels=act_classes, average="macro",
        zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=com_classes, average="macro", zero_division=0)
    return {"fold": fold_id,
            "atk_precision": p[0], "atk_recall": r[0], "atk_f1": f1[0],
            "act_macro_precision": ap, "act_macro_recall": ar,
            "act_macro_f1": af1,
            "macro_precision": mp, "macro_recall": mr, "macro_f1": mf1,
            "accuracy": accuracy_score(y_true, y_pred)}


def save_rows(rows, path, fields):
    """Append rows, writing the header on first use. Called per fold, so a
    crash leaves the completed folds usable."""
    with _save_lock:
        ensure_parent_dir(path)
        header = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if header:
                w.writeheader()
            w.writerows(rows)


def save_predictions(path, fold_id, pred, act_classes):
    """One row per test window, so post-hoc analyses need no retraining.

    The corruption probability is called att_prob rather than p_attack: a
    'p_' prefix would be picked up by consumers scanning for per-class
    activity probability columns.
    """
    ensure_parent_dir(path)
    header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["fold", "window_index", "y_true", "y_pred",
                        "att_true", "att_pred", "att_prob"]
                       + [f"p_{int(c)}" for c in act_classes])
        for i in range(len(pred["window_index"])):
            w.writerow([fold_id,
                        int(pred["window_index"][i]),
                        int(pred["act_true"][i]), int(pred["act_pred"][i]),
                        int(pred["att_true"][i]), int(pred["att_pred"][i]),
                        f"{pred['att_prob'][i]:.6f}"]
                       + [f"{v:.6f}" for v in pred["act_probs"][i]])
