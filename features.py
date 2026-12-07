"""Feature extraction computed at run time from the cached windows.

Section 4.1:
  * the PPV measure, the third colour channel of the intra and inter views
  * the scale-ratio view, the corruption branch's amplitude-sensitive stream
  * the per-channel statistics, the activity branch's absolute-level stream
"""
import os

import numpy as np

from config import (CHANNEL_LAYOUTS, EPS, LOG_COMPRESS, N_SPECTRAL,
                    RAW_STATS_SEGMENTS, ROCKET_N_KERNELS, SPECTRAL_FEATURES)


# ---------------------------------------------------------------------------
# Channel layout
# ---------------------------------------------------------------------------
def resolve_channel_names(ds_path):
    """-> (names, matched prefix) or (None, None).

    The cache directory name is the key: a display name like "PPGDaLIA_wrist"
    does not carry the family prefix, the path does.
    """
    key = os.path.basename(str(ds_path).rstrip("/\\")).lower()
    hits = [p for p in CHANNEL_LAYOUTS if key.startswith(p)]
    if not hits:
        return None, None
    best = max(hits, key=len)
    return CHANNEL_LAYOUTS[best], best


def resolve_acc_axes(ds_path, n_channels):
    """-> (accelerometer axis indices or None, one line for the log).

    Fails hard on a length mismatch: indices from a stale layout would select
    the wrong signals and every downstream number would still look plausible.
    """
    names, prefix = resolve_channel_names(ds_path)
    if names is None:
        return None, f"no CHANNEL_LAYOUTS entry matches {ds_path!r}"
    if len(names) != n_channels:
        raise SystemExit(
            f"\n  CHANNEL_LAYOUTS[{prefix!r}] lists {len(names)} channels "
            f"{names}\n  but {ds_path} has {n_channels}. The layout is "
            f"stale.\n")
    ax = tuple(i for i, n in enumerate(names) if n.lower().startswith("acc_"))
    if len(ax) != 3:
        return None, f"{len(ax)} acc_* channels in {prefix!r}, magnitude off"
    return ax, f"{prefix}: {ax} = {[names[i] for i in ax]}"


# ---------------------------------------------------------------------------
# PPV (Section 4.1)
# ---------------------------------------------------------------------------
def generate_rocket_kernels(n_kernels=ROCKET_N_KERNELS, seed=0):
    """Random convolutional kernels, drawn once before cross-validation.

    Weights, biases and dilations depend on no observation, so the same bank
    is reused across folds without leakage.
    """
    rng = np.random.default_rng(seed)
    kernels = []
    for _ in range(n_kernels):
        length = int(rng.choice([7, 9, 11]))
        weights = rng.normal(size=length)
        weights = weights - weights.mean()
        kernels.append((weights, float(rng.uniform(-1.0, 1.0)),
                        int(rng.choice([1, 2, 4]))))
    return kernels


def group_kernels_by_shape(kernels):
    """Group kernels by (length, dilation) so each group convolves as one
    matrix product instead of one loop iteration per kernel."""
    groups = {}
    for i, (w, b, d) in enumerate(kernels):
        g = groups.setdefault((len(w), d),
                              {"weights": [], "biases": [], "idx": []})
        g["weights"].append(w)
        g["biases"].append(b)
        g["idx"].append(i)
    for g in groups.values():
        g["weights"] = np.stack(g["weights"], axis=0)
        g["biases"] = np.asarray(g["biases"], dtype=np.float64)
        g["idx"] = np.asarray(g["idx"], dtype=np.int64)
    return groups


def _dilated_window_indices(seg_len, length, dilation):
    """Index matrix of every valid dilated position, or None if the kernel
    is longer than the segment."""
    if seg_len == 0:
        return None, 0
    eff_len = (length - 1) * dilation + 1
    n_windows = max(seg_len - eff_len + 1, 0)
    if n_windows <= 0:
        return None, 0
    base = np.arange(n_windows)[:, None]
    offsets = np.arange(length)[None, :] * dilation
    return base + offsets, n_windows


def rocket_ppv_tensor(window, kernel_groups, m, n_kernels=ROCKET_N_KERNELS):
    """(C, n) window -> (m, C, K) proportion of positive values per kernel.

    Computed on the unstandardized window because the kernels carry a
    non-zero bias and are therefore amplitude-sensitive by design. A kernel
    longer than a segment is applied to the edge-padded segment.
    """
    C = window.shape[0]
    segments = np.array_split(window, m, axis=1)
    out = np.zeros((len(segments), C, n_kernels), dtype=np.float64)

    for j, seg in enumerate(segments):
        seg_len = seg.shape[1]
        if seg_len == 0:
            continue
        for (length, dilation), g in kernel_groups.items():
            idx, n_windows = _dilated_window_indices(seg_len, length, dilation)
            if idx is None:
                eff_len = (length - 1) * dilation + 1
                seg = np.pad(seg, ((0, 0), (0, eff_len - seg_len)),
                             mode="edge")
                idx, n_windows = _dilated_window_indices(eff_len, length,
                                                         dilation)
            windows = seg[:, idx].reshape(-1, length)
            conv = (windows @ g["weights"].T + g["biases"]).reshape(
                C, n_windows, -1)
            out[j][:, g["idx"]] = np.mean(conv > 0, axis=1)
    return out


def _cosine_gram(vectors):
    """Row-wise cosine similarity, with zero rows mapped to zero similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = vectors / norms
    return normed @ normed.T


def rocket_intra_matrix(ppv_tensor):
    """(m, C, K) -> (C, m, m): PPV cosine between segments of one channel."""
    m, C, _ = ppv_tensor.shape
    return np.stack([_cosine_gram(ppv_tensor[:, c, :]) for c in range(C)])


def rocket_inter_tensor(ppv_tensor):
    """(m, C, K) -> (m, C, C): PPV cosine between channels of one segment."""
    m = ppv_tensor.shape[0]
    return np.stack([_cosine_gram(ppv_tensor[j]) for j in range(m)])


# ---------------------------------------------------------------------------
# Scale-ratio view (Section 4.1)
# ---------------------------------------------------------------------------
def scale_ratio_matrix(window, m, eps=EPS):
    """(C, n) window -> (m, C, C, 3) cross-channel log amplitude ratios.

    Computed on the raw window. All three dispersion statistics are
    positively homogeneous, so the matrix is antisymmetric with a zero
    diagonal: scaling one channel by a shifts its row by log(a) and its
    column by -log(a), while scaling every channel by a cancels. Entries are
    clipped so a near-constant segment cannot dominate the image.
    """
    C = window.shape[0]
    segments = np.array_split(window, m, axis=1)
    out = np.zeros((m, C, C, 3), dtype=np.float64)
    for j, seg in enumerate(segments):
        if seg.shape[1] == 0:
            continue
        stats = (seg.std(axis=1) + eps,                              # std
                 seg.max(axis=1) - seg.min(axis=1) + eps,            # range
                 np.sqrt(np.mean(seg ** 2, axis=1)) + eps)           # rms
        for c, stat in enumerate(stats):
            ratio = np.log(stat[:, None]) - np.log(stat[None, :])
            out[j, :, :, c] = np.clip(ratio, -10.0, 10.0)
    return out


# ---------------------------------------------------------------------------
# Per-channel statistics (Section 4.1, activity branch)
# ---------------------------------------------------------------------------
def spectral_block(a, eps=1e-12):
    """[spectral centroid, spectral entropy, low/high power ratio].

    The mean is removed before the transform and bin 0 dropped afterwards: a
    channel with a large offset, such as the gravity component of a static
    accelerometer axis, otherwise puts nearly all its power in bin 0 and all
    three features degenerate to the same value on every window.
    """
    T = a.shape[-1]
    if T < 4:
        z = np.zeros(a.shape[:-1])
        return [z, z, z]
    P = np.abs(np.fft.rfft(a - a.mean(axis=-1, keepdims=True), axis=-1)) ** 2
    P = P[..., 1:]
    if P.shape[-1] < 2:
        z = np.zeros(a.shape[:-1])
        return [z, z, z]
    Pn = P / (P.sum(axis=-1, keepdims=True) + eps)
    k = np.arange(1, P.shape[-1] + 1, dtype=np.float64)
    centroid = (Pn * k).sum(axis=-1)
    entropy = -(Pn * np.log(Pn + eps)).sum(axis=-1) / np.log(len(k))
    half = max(1, len(k) // 4)
    return [centroid, entropy,
            P[..., :half].sum(axis=-1) / (P[..., half:].sum(axis=-1) + eps)]


def _segment_bounds(T, S):
    """Exactly S non-empty slices covering [0, T).

    Not array_split: when T is not divisible by S that can return a different
    number of pieces, which would change the feature width and mismatch the
    batch normalization on a dataset with a different window length.
    """
    edges = [(i * T) // S for i in range(S)] + [T]
    return [(edges[i], min(max(edges[i + 1], edges[i] + 1), T))
            for i in range(S)]


def raw_stats_features(X_raw, acc_axes, n_segments=RAW_STATS_SEGMENTS):
    """(N, C, n) windows -> (N, C', n_stats) per-channel statistics.

    Deliberately amplitude-sensitive and not normalized per window: restoring
    the absolute level that the relational views discard is the whole purpose
    of this stream. C' adds one synthetic channel, the accelerometer vector
    magnitude, which measures movement intensity independently of how the
    device is oriented on the body.
    """
    X = np.asarray(X_raw, dtype=np.float64)
    N, C, T = X.shape
    S = max(1, min(int(n_segments), T))

    if acc_axes:
        mag = np.sqrt((X[:, list(acc_axes), :] ** 2).sum(axis=1, keepdims=True)
                      + 1e-12)
        X = np.concatenate([X, mag], axis=1)
    Cx = X.shape[1]

    def block(a):
        return [a.mean(axis=-1), a.std(axis=-1),
                a.max(axis=-1) - a.min(axis=-1),
                np.sqrt((a ** 2).mean(axis=-1) + 1e-12)]

    feats = list(block(X))                                  # level, spread
    feats.append(np.quantile(X, 0.25, axis=-1))
    feats.append(np.quantile(X, 0.75, axis=-1))
    feats.append(np.median(X, axis=-1))
    feats.append(np.abs(np.diff(X, axis=-1)).mean(axis=-1)  # rate of change
                 if T > 1 else np.zeros((N, Cx)))
    if SPECTRAL_FEATURES:
        feats.extend(spectral_block(X))
    for lo, hi in _segment_bounds(T, S):                    # coarse temporal
        feats.extend(block(X[..., lo:hi]))                  # resolution

    n_stats = 8 + N_SPECTRAL + 4 * S
    assert len(feats) == n_stats, (len(feats), n_stats)
    out = np.stack(feats, axis=-1).astype(np.float32)

    if LOG_COMPRESS:
        # Monotone, so the ordering of amplitudes is preserved while the
        # orders-of-magnitude differences between sensors are compressed.
        out = np.sign(out) * np.log1p(np.abs(out))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
