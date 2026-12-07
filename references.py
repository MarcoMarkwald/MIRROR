"""References and difference images.

Section 4.2 builds the three reference types, Section 4.3 turns a window and
a reference into the images the encoders consume.

  activity    element-wise mean over the training windows of each class
  clean       element-wise mean over the uncorrupted training windows
  temporal    element-wise median over a window's temporal neighbourhood,
              for the scale-ratio view

The activity and clean references use the mean because they are formed from
labelled, uncorrupted training windows: with no contamination to tolerate the
mean is preferable, being the centroid of the set. The temporal reference is
formed from unlabelled windows of unknown corruption status, so it uses the
median, which a corrupted minority cannot pull.
"""
import numpy as np
from PIL import Image

from config import ATK_NEGATIVE, IMAGE_SIZE
from util import progress


def sanitize_matrix(mat):
    return np.nan_to_num(np.asarray(mat, dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)


def _elementwise_mean(matrices):
    stack = np.stack([np.asarray(m, dtype=np.float64) for m in matrices])
    stack[~np.isfinite(stack)] = np.nan
    return np.nan_to_num(np.nanmean(stack, axis=0))


# ---------------------------------------------------------------------------
# References (Section 4.2)
# ---------------------------------------------------------------------------
def activity_references(view_arrays, act_label, train_idx, keys):
    """-> {key: {class: reference matrix}}, from training windows only."""
    out = {}
    for key in keys:
        out[key] = {}
        for cls in np.unique(act_label[train_idx]):
            idx = train_idx[act_label[train_idx] == cls]
            out[key][cls] = _elementwise_mean([view_arrays[key][i]
                                               for i in idx])
    return out


def clean_references(view_arrays, att_label, train_idx, keys):
    """-> {key: reference matrix} over the uncorrupted training windows.

    A corruption is defined by its difference from uncorrupted recording
    conditions rather than by membership of a coherent class, so the
    corruption branch measures against one reference, not one per type.
    """
    clean = train_idx[att_label[train_idx] == ATK_NEGATIVE]
    if len(clean) == 0:
        clean = train_idx
    return {k: _elementwise_mean([view_arrays[k][i] for i in clean])
            for k in keys}


def temporal_references(view_arrays, keys, groups, halfwidth):
    """-> {key: per-window reference}, the median over +/- halfwidth windows.

    Restricted to windows of the same recording, so the neighbourhood is
    truncated rather than padded at a recording boundary. Uses no labels, and
    at test time draws on the unlabelled windows of the held-out subject,
    which is transductive and stated as such in the paper.
    """
    out = {}
    order = {s: np.sort(np.where(groups == s)[0]) for s in np.unique(groups)}
    for key in keys:
        arr = view_arrays[key]
        ref = np.empty(len(arr), dtype=object)
        for idxs in progress(list(order.values()),
                             f"temporal reference {key}"):
            stack = np.stack([np.asarray(arr[i], dtype=np.float64)
                              for i in idxs])
            for j in range(len(idxs)):
                lo = max(0, j - halfwidth)
                hi = min(len(idxs), j + halfwidth + 1)
                ref[idxs[j]] = np.median(stack[lo:hi], axis=0)
        out[key] = ref
    return out


# ---------------------------------------------------------------------------
# Difference images (Section 4.3)
# ---------------------------------------------------------------------------
def pixelize_matrix(x, clip_percentiles=(1, 99), pad_value=0):
    """Map one matrix to uint8 in [0, 255], ignoring NaN padding.

    NaN marks a spare cell of a non-square tiling. Such cells take
    `pad_value` and take no part in the scaling, so the padding cannot shift
    the range the real blocks are mapped onto. The scaling is a function of
    the image alone, so no statistic crosses the fold boundary.
    """
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros(x.shape, dtype=np.uint8)

    lo, hi = np.percentile(x[finite], clip_percentiles)
    x = np.clip(x, lo, hi)

    valid = ~np.isnan(x)
    vals = x[valid]
    mn, mx = float(vals.min()), float(vals.max())
    if mx - mn < 1e-12:
        return np.zeros(x.shape, dtype=np.uint8)

    out = np.full(x.shape, float(pad_value))
    out[valid] = 255.0 * (vals - mn) / (mx - mn)
    return np.clip(out, 0, 255).astype(np.uint8)


def build_image(r, g, b, size=(IMAGE_SIZE, IMAGE_SIZE)):
    """Three grids -> one RGB image at the backbone's input resolution.

    The three measures of a view group share an index set, so stacking them
    as colour channels places a cell's three values at one pixel and a
    first-layer convolution can combine them directly. Nearest-neighbour
    resampling keeps the cell boundaries sharp.
    """
    rgb = np.stack([pixelize_matrix(r), pixelize_matrix(g),
                    pixelize_matrix(b)], axis=-1)
    return Image.fromarray(rgb, mode="RGB").resize(
        size, resample=Image.Resampling.NEAREST)


def _tile(blocks):
    """Tile square blocks into one near-square grid, Section 4.3.

    ceil(sqrt(M)) columns; spare cells stay NaN and are excluded from the
    scaling by pixelize_matrix.
    """
    n = len(blocks)
    h, w = blocks[0].shape
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    img = np.full((rows * h, cols * w), np.nan)
    for j, b in enumerate(blocks):
        r, c = divmod(j, cols)
        img[r * h:(r + 1) * h, c * w:(c + 1) * w] = b
    return img


def _assemble(per_group, group_names):
    """{group: object array of (.., .., 3)} -> object array of RGB images.

    All groups are tiled into a single grid per colour channel, so the
    activity branch's |Y| per-class differences become one image rather than
    |Y| images.
    """
    N = len(per_group[group_names[0]])
    out = np.empty(N, dtype=object)
    for i in range(N):
        channels = [[], [], []]
        for name in group_names:
            stacked = np.moveaxis(np.asarray(per_group[name][i]), -1, 0)
            for ch in range(3):
                a = stacked[ch]
                channels[ch].extend([a[j] for j in range(a.shape[0])]
                                    if a.ndim == 3 else [a])
        out[i] = build_image(*[_tile(c) for c in channels])
    return out


def activity_difference_images(view_arrays, references, act_classes):
    """One image per window: |window - reference| against every class.

    The network sees how the window's relational structure differs from
    every activity class at once, so the class whose blocks are closest is
    directly readable from the image.
    """
    keys = list(references.keys())
    N = len(view_arrays[0])
    per_class = {}
    for cls in act_classes:
        out = np.empty(N, dtype=object)
        for i in range(N):
            out[i] = np.stack(
                [np.abs(np.asarray(view_arrays[ch][i], dtype=np.float64)
                        - references[keys[ch]][cls])
                 for ch in range(len(keys))], axis=-1)
        per_class[cls] = out
    return _assemble(per_class, act_classes)


def corruption_difference_images(view_arrays, clean_refs, temporal_refs, keys):
    """One image per window: |window - reference|, one reference per view.

    The intra and inter views are measured against the clean training mean,
    the scale-ratio view against its own temporal median, because what counts
    as an unusual amplitude is specific to the wearer and the moment.
    """
    N = len(view_arrays[0])
    out = np.empty(N, dtype=object)
    for i in range(N):
        channels = []
        for ch, key in enumerate(keys):
            ref = (temporal_refs[key][i] if key in temporal_refs
                   else clean_refs[key])
            channels.append(np.abs(sanitize_matrix(view_arrays[ch][i]) - ref))
        out[i] = np.stack(channels, axis=-1)
    return _assemble({"clean": out}, ["clean"])
