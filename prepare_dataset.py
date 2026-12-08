"""Build a dataset cache from raw recordings.

Implements Section 3 (windowing and window labels) and the cosine and
Euclidean parts of Section 4.1 (the intra and inter views), which depend only
on the raw signal and are therefore computed once per dataset rather than per
fold. The PPV, scale-ratio and per-channel-statistics streams are derived from
the cached windows at run time by features.py.

Writes to dataset_cache/<name>/:
    intra_cosine.npy       (N, C, m, m)   segment x segment, per channel
    intra_euclidean.npy    (N, C, m, m)
    inter_cosine.npy       (N, m, C, C)   channel x channel, per segment
    inter_euclidean.npy    (N, m, C, C)
    X_windows.npy          (N, C, n)      the raw windows
    att_label.npy, act_label.npy, com_label.npy, groups.npy
    meta.json

Run:  python prepare_dataset.py
"""
import json
import os
import pickle

import numpy as np
from scipy.stats import mode
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from config import (CHANNEL_LAYOUTS, EPS, M_SEGMENTS, PREPARE_SUBJECTS,
                    STRIDE, WINDOW_SIZE)

# Root of the raw recordings; one directory per dataset below it.
RAW_ROOT = "Data"

# Which datasets to build, and where each subject's pickle lives.
BUILD = {
    "ppg-chest": "S{subject}/attacked.pkl",
    "ppg-wrist": "S{subject}/attacked.pkl",
    "mmash": "user_{subject}/attacked.pkl",
}

# Activity codes to keep, and the offset that maps them to 0..|Y|-1.
# Codes outside `valid` mark transitions or unlabelled stretches; a window is
# dropped if any of its time steps falls outside.
ACTIVITY_RULES = {
    "ppg-chest": {"valid": (1, 2, 3, 4, 5, 6, 7, 8), "offset": 1},
    "ppg-wrist": {"valid": (1, 2, 3, 4, 5, 6, 7, 8), "offset": 1},
    "mmash": {"valid": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), "offset": 1},
}


def standardize(window):
    """Per-channel standardization of a (n, C) window, Eq. (5).

    Removes each channel's operating point and gain within the window, which
    is what makes the cosine and Euclidean views comparable across subjects
    and across channels measured in different units.
    """
    mu = window.mean(axis=0, keepdims=True)
    sigma = window.std(axis=0, keepdims=True) + EPS
    return (window - mu) / sigma


def _padded_segments(window, m):
    """(n, C) -> list of m segments, each padded to the longest length."""
    segments = np.array_split(window, m, axis=0)
    seg_len = max(s.shape[0] for s in segments)
    return segments, seg_len


def intra_views(window, m=M_SEGMENTS):
    """Segment-to-segment comparison within each channel -> two (C, m, m).

    The per-channel matrices are kept rather than averaged, so the encoder
    sees which channel each self-similarity pattern belongs to.
    """
    window = standardize(window)
    C = window.shape[1]
    segments, seg_len = _padded_segments(window, m)

    cos = np.zeros((C, m, m))
    euc = np.zeros((C, m, m))
    for c in range(C):
        rows = np.array([np.pad(s[:, c], (0, seg_len - len(s)))
                         for s in segments])
        cos[c] = np.nan_to_num(cosine_similarity(rows), nan=0.0,
                               posinf=0.0, neginf=0.0)
        euc[c] = np.nan_to_num(euclidean_distances(rows), nan=0.0,
                               posinf=0.0, neginf=0.0)
    return cos, euc


def inter_views(window, m=M_SEGMENTS):
    """Channel-to-channel comparison within each segment -> two (m, C, C)."""
    window = standardize(window)
    C = window.shape[1]
    segments, seg_len = _padded_segments(window, m)

    cos = np.zeros((m, C, C))
    euc = np.zeros((m, C, C))
    for j, seg in enumerate(segments):
        rows = np.array([np.pad(seg[:, c], (0, seg_len - len(seg)))
                         for c in range(C)])
        cos[j] = np.nan_to_num(cosine_similarity(rows), nan=0.0,
                               posinf=0.0, neginf=0.0)
        euc[j] = np.nan_to_num(euclidean_distances(rows), nan=0.0,
                               posinf=0.0, neginf=0.0)
    return cos, euc


def corruption_labels(attack_trace):
    """Per-time-step corruption labels from the recording's attack trace.

    The trace maps each time step to a dict naming the corruption applied
    there; the key 'legit' marks an uncorrupted step.
    """
    labels = []
    attacked = 0
    for _, entry in attack_trace.items():
        for name, _ in entry.items():
            attacked = 0 if name == "legit" else 1
        labels.append(attacked)
    return labels


def build(dataset, subject_range, pattern):
    prefix = max((p for p in CHANNEL_LAYOUTS if dataset.startswith(p)),
                 key=len, default=None)
    if prefix is None:
        raise SystemExit(f"no CHANNEL_LAYOUTS entry matches {dataset!r}")
    names = CHANNEL_LAYOUTS[prefix]
    rule = ACTIVITY_RULES[dataset]

    X_windows, att, act, com, groups = [], [], [], [], []
    ic, ie, rc, re_ = [], [], [], []

    first, last = subject_range
    for subject in range(first, last + 1):
        path = os.path.join(RAW_ROOT, dataset,
                            pattern.format(subject=subject))
        with open(path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        # Channel order comes from CHANNEL_LAYOUTS, so the cache and the
        # pipeline cannot disagree about which column is which sensor.
        X_raw = np.column_stack([data[n] for n in names])
        activity = np.round(np.asarray(data["activity"]).astype(float)).astype(int)
        attack = corruption_labels(data["attack_trace"].squeeze())

        n0 = len(att)
        for start in range(0, len(activity) - WINDOW_SIZE, STRIDE):
            end = start + WINDOW_SIZE
            a_slice = activity[start:end]
            if not np.isin(a_slice, rule["valid"]).all():
                continue

            # Window labels are the majority time-step label, Eq. (3).
            y_raw = int(mode(a_slice, keepdims=False).mode)
            a_win = int(mode(np.array(attack[start:end]),
                             keepdims=False).mode)

            window = X_raw[start:end]              # (n, C)
            cos_i, euc_i = intra_views(window)
            cos_r, euc_r = inter_views(window)

            ic.append(cos_i); ie.append(euc_i)
            rc.append(cos_r); re_.append(euc_r)
            X_windows.append(window.T)             # (C, n)
            att.append(a_win)
            act.append(y_raw - rule["offset"])
            # Corrupted windows collapse into one combined class; the rest
            # keep their activity, shifted so that class 0 stays free.
            com.append(0 if a_win == 1 else y_raw - rule["offset"] + 1)
            groups.append(subject)

        seen = np.asarray(att[n0:])
        print(f"  subject {subject:>3}: {len(seen):>6} windows, "
              f"{100 * (seen == 1).mean():5.1f}% corrupted"
              if len(seen) else f"  subject {subject:>3}: no windows")
        if len(seen) and not (seen == 1).any():
            print(f"    WARNING: no corrupted windows -- this fold cannot "
                  f"be scored for corruption detection under LOSO")

    out = os.path.join("dataset_cache", dataset)
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/intra_cosine.npy", np.asarray(ic, dtype=np.float32))
    np.save(f"{out}/intra_euclidean.npy", np.asarray(ie, dtype=np.float32))
    np.save(f"{out}/inter_cosine.npy", np.asarray(rc, dtype=np.float32))
    np.save(f"{out}/inter_euclidean.npy", np.asarray(re_, dtype=np.float32))
    np.save(f"{out}/X_windows.npy", np.asarray(X_windows, dtype=np.float32))
    np.save(f"{out}/att_label.npy", np.asarray(att, dtype=np.int64))
    np.save(f"{out}/act_label.npy", np.asarray(act, dtype=np.int64))
    np.save(f"{out}/com_label.npy", np.asarray(com, dtype=np.int64))
    np.save(f"{out}/groups.npy", np.asarray(groups, dtype=np.int64))
    with open(f"{out}/meta.json", "w") as f:
        json.dump({"window_size": WINDOW_SIZE, "stride": STRIDE,
                   "m_segments": M_SEGMENTS, "channels": names}, f, indent=2)
    print(f"  -> {out}  ({len(att)} windows, C={len(names)})\n")


if __name__ == "__main__":
    for dataset, pattern in BUILD.items():
        print(f"\n{'=' * 62}\n{dataset}\n{'=' * 62}")
        build(dataset, PREPARE_SUBJECTS[dataset], pattern)
