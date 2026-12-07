"""MIRROR -- leave-one-subject-out evaluation of both branches.

Each window is represented by the relationships among its temporal segments
and sensor channels rather than by its raw values, encoded as the difference
from a task-specific reference, rendered as an RGB image and classified with
a fine-tuned vision backbone. One corruption model and one activity model are
trained per fold and combined into a joint label.

Run:  python prepare_dataset.py     once per dataset
      python run_mirror.py          the evaluation
"""
import os

# Thread caps must be set before numpy, torch or sklearn are imported.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

# Seeding alone does not make a CUDA run reproducible: cuDNN's convolution
# backward kernels accumulate with atomicAdd, whose summation order depends on
# thread scheduling. Early stopping then amplifies the last-bit differences
# into a different kept checkpoint, so without this two runs at the same seed
# disagree and no ablation against a single run is interpretable.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import sys
import threading
import traceback

import numpy as np
import torch
import torch.multiprocessing as mp
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

from config import (ACTIVITY_VIEWS, ATK_NEGATIVE, ATK_POSITIVE, ATTACK_VIEWS,
                    COM_ATK_CLASS, DATASETS, DEBUG, DEBUG_PER_SUBJECT, EPOCHS,
                    GPU_START_INDEX, LOCAL_HALFWIDTH, M_SEGMENTS,
                    MAX_CONCURRENT_FOLDS, OUT_DIR, ROCKET_N_KERNELS,
                    ROCKET_SEED, RUN_SEED, SCALE_VIEW_M, VAL_FRACTION)
from features import (generate_rocket_kernels, group_kernels_by_shape,
                      raw_stats_features, resolve_acc_axes,
                      rocket_inter_tensor, rocket_intra_matrix,
                      rocket_ppv_tensor, scale_ratio_matrix)
from metrics import (ATTACK_CSV_FIELDS, activity_metric_row,
                     attack_metric_row, combined_metric_row,
                     get_activity_classes, make_activity_csv_fields,
                     make_combined_csv_fields, save_predictions, save_rows)
from model import (MultiViewNetwork, predict_proba, resolve_hp, to_class_index,
                   train_model, tune_threshold)
from references import (activity_difference_images, activity_references,
                        clean_references, corruption_difference_images,
                        temporal_references)
from util import progress

VIEW_FILES = {
    "intra_cosine": "intra_cosine.npy",
    "intra_euclidean": "intra_euclidean.npy",
    "inter_cosine": "inter_cosine.npy",
    "inter_euclidean": "inter_euclidean.npy",
}


def load_dataset(path):
    """Read a cache written by prepare_dataset.py."""
    views = {k: np.load(os.path.join(path, f)) for k, f in VIEW_FILES.items()}
    arrays = {n: np.load(os.path.join(path, f"{n}.npy"))
              for n in ("X_windows", "att_label", "act_label", "com_label",
                        "groups")}
    meta_path = os.path.join(path, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return views, arrays, meta


def prepare_out_dir(ds_name, out_dir):
    """Refuse to write into a directory that already holds results: the CSV
    writers append, so a second run would silently merge with the first."""
    path = os.path.join("results", ds_name, out_dir)
    if os.path.isdir(path) and any(f.endswith(".csv")
                                   for f in os.listdir(path)):
        raise SystemExit(
            f"\n  {path} already contains results. Delete it or change "
            f"OUT_DIR.\n")
    os.makedirs(path, exist_ok=True)
    print(f"  writing to {path}")
    return path


def build_runtime_views(views, X_windows, ds_path):
    """Add the PPV, scale-ratio and statistics streams to the cached views.

    These depend only on the raw windows, so they are computed once per
    dataset rather than once per fold.
    """
    view_arrays = {k: list(v) for k, v in views.items()}
    N, C, n = X_windows.shape

    acc_axes, why = resolve_acc_axes(ds_path, C)
    print(f"  accelerometer axes: {why}")
    stats = raw_stats_features(X_windows, acc_axes)
    print(f"  statistics stream: {C} channels x {n} samples -> "
          f"{stats.shape[1]} channels x {stats.shape[2]} statistics")

    groups_ = group_kernels_by_shape(
        generate_rocket_kernels(ROCKET_N_KERNELS, ROCKET_SEED))
    print(f"  ROCKET bank: {ROCKET_N_KERNELS} kernels in {len(groups_)} "
          f"(length, dilation) shapes")

    cache = os.path.join(ds_path, f"ppv_m{M_SEGMENTS}_k{ROCKET_N_KERNELS}"
                                  f"_c{C}_seed{ROCKET_SEED}.npy")
    if os.path.exists(cache):
        ppv = np.load(cache)
        print(f"  loaded cached PPV tensors from {cache}")
    else:
        ppv = np.stack([rocket_ppv_tensor(w, groups_, M_SEGMENTS)
                        for w in progress(X_windows, "PPV", total=N)])
        np.save(cache, ppv)

    view_arrays["intra_rocket_ppv"] = [rocket_intra_matrix(t) for t in ppv]
    view_arrays["inter_rocket_ppv"] = [rocket_inter_tensor(t) for t in ppv]

    print(f"  scale view: m_scale={SCALE_VIEW_M} "
          f"({n // SCALE_VIEW_M} samples per segment)")
    sr = [scale_ratio_matrix(w, SCALE_VIEW_M)
          for w in progress(X_windows, "scale-ratio", total=N)]
    for i, name in enumerate(("std", "range", "energy")):
        view_arrays[f"scale_ratio_{name}"] = [t[..., i] for t in sr]

    return view_arrays, stats


def worker_fn(gpu_id, job_queue, result_queue, run_seed, ds_name):
    # The start method is "spawn", so the child re-imports this module and
    # has the configuration, but not any value the parent assigned at run
    # time; ds_name is therefore passed in explicitly.
    ATK_HP, ACT_HP, provenance = resolve_hp(ds_name)
    try:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    except Exception:
        print(f"  [GPU {gpu_id}] failed to initialise:\n"
              f"{traceback.format_exc()}")
        return

    while True:
        job = job_queue.get()
        if job is None:
            break
        fold_id = None
        try:
            (fold_id, train_idx, test_idx, X_act, X_atk, stats_train,
             stats_test, n_ch, n_stats, att, act, com,
             act_classes, com_classes) = job

            seed = int(run_seed) * 1000 + int(fold_id)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            n_val = max(1, int(len(train_idx) * VAL_FRACTION))
            val_local = np.random.permutation(len(train_idx))[:n_val]

            # -- Corruption branch: no statistics stream. Amplitude
            # invariance is what makes the relational views transfer across
            # subjects, and feeding absolute amplitude back in would undo it.
            atk_classes = [ATK_NEGATIVE, ATK_POSITIVE]
            tr = [X_atk[v][train_idx] for v in range(len(X_atk))]
            te = [X_atk[v][test_idx] for v in range(len(X_atk))]
            y_tr = to_class_index(att[train_idx], atk_classes)

            atk_model, atk_log = train_model(
                MultiViewNetwork(num_views=len(X_atk),
                                 num_classes=len(atk_classes),
                                 per_view_dim=ATK_HP["per_view_dim"],
                                 dropout=ATK_HP["dropout"]),
                tr, y_tr, device, val_idx=val_local, epochs=EPOCHS,
                batch_size=ATK_HP["batch_size"], lr=ATK_HP["lr"],
                patience=ATK_HP["patience"])
            atk_log.insert(0, f"corruption hyperparameters ({provenance}): "
                              f"{ATK_HP}")

            pos = atk_classes.index(ATK_POSITIVE)
            val_probs = predict_proba(
                atk_model, [t[val_local] for t in tr], device)
            threshold, val_f1 = tune_threshold(y_tr[val_local],
                                               val_probs[:, pos], pos)
            atk_log.append(f"tuned threshold: {threshold:.2f} "
                           f"(validation corrupted-class F1 {val_f1:.4f})")

            test_probs = predict_proba(atk_model, te, device)
            y_pred_att = np.where(test_probs[:, pos] >= threshold,
                                  ATK_POSITIVE, ATK_NEGATIVE)
            del atk_model
            torch.cuda.empty_cache()

            # -- Activity branch: relational views plus the statistics stream
            tr = [X_act[v][train_idx] for v in range(len(X_act))]
            te = [X_act[v][test_idx] for v in range(len(X_act))]
            torch.manual_seed(seed + 500000)
            torch.cuda.manual_seed_all(seed + 500000)
            np.random.seed(seed + 500000)

            act_model, act_log = train_model(
                MultiViewNetwork(num_views=len(X_act),
                                 num_classes=len(act_classes),
                                 per_view_dim=ACT_HP["per_view_dim"],
                                 dropout=ACT_HP["dropout"],
                                 stats_cfg={"n_channels": n_ch,
                                            "n_stats": n_stats},
                                 stats_embed_dim=ACT_HP["raw_embed_dim"],
                                 per_channel_dim=ACT_HP["per_channel_dim"]),
                tr, to_class_index(act[train_idx], act_classes), device,
                stats=stats_train, val_idx=val_local, epochs=EPOCHS,
                batch_size=ACT_HP["batch_size"], lr=ACT_HP["lr"],
                patience=ACT_HP["patience"])
            act_log.insert(0, f"activity hyperparameters ({provenance}): "
                              f"{ACT_HP}")

            probs_act = predict_proba(act_model, te, device, stats=stats_test)
            y_pred_act = np.asarray(act_classes)[probs_act.argmax(axis=1)]
            del act_model
            torch.cuda.empty_cache()

            # A corrupted window takes the corrupted class; otherwise the
            # activity label, shifted so class 0 stays reserved.
            y_pred_com = np.where(y_pred_att == ATK_POSITIVE, COM_ATK_CLASS,
                                  y_pred_act + 1)

            result_queue.put({
                "gpu": gpu_id, "fold_id": fold_id,
                "atk_row": attack_metric_row(fold_id, att[test_idx],
                                             y_pred_att),
                "act_row": activity_metric_row(fold_id, act[test_idx],
                                               y_pred_act, act_classes),
                "com_row": combined_metric_row(fold_id, com[test_idx],
                                               y_pred_com, com_classes,
                                               act[test_idx], y_pred_act,
                                               act_classes),
                "atk_log": atk_log, "act_log": act_log,
                "atk_report": classification_report(
                    att[test_idx], y_pred_att,
                    labels=[ATK_NEGATIVE, ATK_POSITIVE], digits=4,
                    zero_division=0),
                "act_report": classification_report(
                    act[test_idx], y_pred_act, labels=act_classes, digits=4,
                    zero_division=0),
                "com_report": classification_report(
                    com[test_idx], y_pred_com, labels=com_classes, digits=4,
                    zero_division=0),
                "pred_rows": {
                    "window_index": np.asarray(test_idx, dtype=np.int64),
                    "act_true": np.asarray(act[test_idx], dtype=np.int64),
                    "act_pred": np.asarray(y_pred_act, dtype=np.int64),
                    "act_probs": np.asarray(probs_act, dtype=np.float32),
                    "att_true": np.asarray(att[test_idx], dtype=np.int64),
                    "att_pred": np.asarray(y_pred_att, dtype=np.int64),
                    "att_prob": np.asarray(test_probs[:, pos],
                                           dtype=np.float32)},
            })
        except Exception:
            result_queue.put({"error": True, "gpu": gpu_id,
                              "fold_id": fold_id,
                              "msg": traceback.format_exc()})


def collect(n_expected, result_queue, results, ds_name, out_dir):
    try:
        act_fields = make_activity_csv_fields(results["_act_classes"])
        com_fields = make_combined_csv_fields()
        base = f"results/{ds_name}/{out_dir}"

        for i in range(n_expected):
            r = result_queue.get()
            if r.get("error"):
                print(f"\n  [GPU {r['gpu']}] error on fold {r['fold_id']}:\n"
                      f"{r['msg']}")
                sys.stdout.flush()
                continue

            print(f"\n{'=' * 65}\n[{i + 1}/{n_expected}]  "
                  f"fold={r['fold_id']}  GPU={r['gpu']}\n{'=' * 65}")
            for title, key in (("Corruption branch", "atk_log"),
                               ("Activity branch", "act_log"),
                               ("Corruption report", "atk_report"),
                               ("Activity report", "act_report"),
                               ("Combined report", "com_report")):
                print(f"\n  -- {title} --")
                lines = (r[key] if isinstance(r[key], list)
                         else r[key].splitlines())
                for line in lines:
                    print(f"    {line}")

            for key in ("atk", "act", "com"):
                results[key].append(r[f"{key}_row"])
            print(f"\n  Running averages ({len(results['atk'])} folds)")
            for name, key in (("Corruption", "atk"), ("Activity", "act"),
                              ("Combined", "com")):
                f1 = np.mean([x["macro_f1"] for x in results[key]])
                acc = np.mean([x["accuracy"] for x in results[key]])
                print(f"    {name:<11} | macro F1={f1:.4f}  acc={acc:.4f}")

            save_predictions(f"{base}/predictions.csv", r["fold_id"],
                             r["pred_rows"], results["_act_classes"])
            save_rows([r["atk_row"]], f"{base}/attack.csv", ATTACK_CSV_FIELDS)
            save_rows([r["act_row"]], f"{base}/activity.csv", act_fields)
            save_rows([r["com_row"]], f"{base}/combined.csv", com_fields)
            sys.stdout.flush()
    except Exception:
        print("\nerror in collector thread:")
        traceback.print_exc()
        sys.stdout.flush()


def run(ds_name, ds_path):
    print(f"\n{'=' * 65}\nDataset: {ds_name}\n{'=' * 65}")
    views, arrays, _ = load_dataset(ds_path)
    X_windows = arrays["X_windows"]
    att = arrays["att_label"].astype(int)
    act = arrays["act_label"].astype(int)
    com = arrays["com_label"].astype(int)
    groups = arrays["groups"]

    if DEBUG:
        keep = np.concatenate([np.where(groups == g)[0][:DEBUG_PER_SUBJECT]
                               for g in np.unique(groups)])
        keep.sort()
        views = {k: v[keep] for k, v in views.items()}
        X_windows, att, act, com, groups = (X_windows[keep], att[keep],
                                            act[keep], com[keep], groups[keep])
        print(f"  DEBUG: {len(keep)} windows")

    act_classes = get_activity_classes(act)
    com_classes = sorted(np.unique(com).astype(int).tolist())
    out_dir = prepare_out_dir(ds_name, OUT_DIR)

    view_arrays, stats = build_runtime_views(views, X_windows, ds_path)
    n_ch, n_stats = stats.shape[1], stats.shape[2]

    # The temporal references depend only on the views and the subject
    # grouping, not on the fold, so they are built once.
    scale_keys = [k for _, ks in ATTACK_VIEWS for k in ks
                  if k.startswith("scale_ratio")]
    temporal = temporal_references(view_arrays, scale_keys, groups,
                                   LOCAL_HALFWIDTH)

    logo = LeaveOneGroupOut()
    splits = list(logo.split(X_windows, com, groups))
    n_gpus = min(torch.cuda.device_count() - GPU_START_INDEX,
                 MAX_CONCURRENT_FOLDS)
    if n_gpus <= 0:
        raise SystemExit("no CUDA device available at GPU_START_INDEX")
    gpu_ids = list(range(GPU_START_INDEX, GPU_START_INDEX + n_gpus))
    print(f"\n  {len(splits)} folds on GPUs {gpu_ids}")

    results = {"atk": [], "act": [], "com": [], "_act_classes": act_classes}
    job_queue = mp.Queue(maxsize=max(1, n_gpus))
    result_queue = mp.Queue()

    collector = threading.Thread(
        target=collect,
        args=(len(splits), result_queue, results, ds_name, OUT_DIR),
        daemon=True)
    collector.start()

    workers = [mp.Process(target=worker_fn,
                          args=(g, job_queue, result_queue, RUN_SEED, ds_name),
                          daemon=False) for g in gpu_ids]
    for p in workers:
        p.start()

    all_keys = [k for _, ks in ATTACK_VIEWS for k in ks]
    clean_keys = [k for k in all_keys if k not in temporal]
    for train_idx, test_idx in splits:
        fold_id = groups[test_idx[0]]
        act_refs = activity_references(
            view_arrays, act, train_idx,
            [k for _, ks in ACTIVITY_VIEWS for k in ks])
        clean_refs = clean_references(view_arrays, att, train_idx,
                                      clean_keys)

        X_act = [activity_difference_images(
            [view_arrays[k] for k in keys],
            {k: act_refs[k] for k in keys}, act_classes)
            for _, keys in ACTIVITY_VIEWS]
        X_atk = [corruption_difference_images(
            [view_arrays[k] for k in keys],
            {k: clean_refs[k] for k in keys if k in clean_refs},
            {k: v for k, v in temporal.items() if k in keys}, keys)
            for _, keys in ATTACK_VIEWS]

        job_queue.put((fold_id, train_idx, test_idx, X_act, X_atk,
                       stats[train_idx], stats[test_idx], n_ch, n_stats,
                       att, act, com, act_classes, com_classes))

    for _ in range(n_gpus):
        job_queue.put(None)
    for p in workers:
        p.join()
    collector.join()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    print(f"  corruption branch: {[n for n, _ in ATTACK_VIEWS]}")
    print(f"  activity branch  : {[n for n, _ in ACTIVITY_VIEWS]} + statistics")
    for name, path in DATASETS.items():
        run(name, path)
