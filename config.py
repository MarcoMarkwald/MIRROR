"""MIRROR -- all configuration.

Every value the paper reports was produced with the settings below. There are
no command-line arguments: change a constant here and re-run.
"""

# -- Labels -----------------------------------------------------------------
ATK_POSITIVE = 1      # corrupted window
ATK_NEGATIVE = 0      # uncorrupted window
COM_ATK_CLASS = 0     # the corrupted class in the combined label space

# -- Windowing (Section 3) --------------------------------------------------
FS = 4                      # Hz
WINDOW_DURATION = 8         # seconds
WINDOW_SIZE = FS * WINDOW_DURATION   # n = 32 samples
STRIDE = FS * 2                      # delta = 8 samples, 75% overlap

# -- Views (Section 4.1) ----------------------------------------------------
M_SEGMENTS = 8        # m, segments per window for the intra and inter views
SCALE_VIEW_M = 2      # m_scale, coarser so each dispersion statistic is
                      # estimated over more samples
EPS = 1e-8            # keeps standardization and the log-ratio defined on a
                      # constant segment

ROCKET_N_KERNELS = 10000     # K
ROCKET_SEED = 0              # data-independent, so the same bank is reused
                             # across folds without leakage

# Per-channel statistics stream (Section 4.1, activity branch only).
RAW_STATS_SEGMENTS = 4
SPECTRAL_FEATURES = True
N_SPECTRAL = 3 if SPECTRAL_FEATURES else 0
LOG_COMPRESS = True          # signed log, monotone, equalises scales across
                             # sensors before batch normalization

# -- References (Section 4.2) -----------------------------------------------
# Half-width of the temporal neighbourhood for the scale-ratio view, in
# windows. Wide enough that a corruption episode cannot dominate its own
# reference, narrow enough to stay inside one activity block.
LOCAL_HALFWIDTH = 50

# -- View groups per branch (Section 4.4) -----------------------------------
# Ordered (name, [R key, G key, B key]); the three keys become the colour
# channels of that view group's image.
ATTACK_VIEWS = [
    ("intra", ["intra_cosine", "intra_euclidean", "intra_rocket_ppv"]),
    ("inter", ["inter_cosine", "inter_euclidean", "inter_rocket_ppv"]),
    ("scale", ["scale_ratio_std", "scale_ratio_range", "scale_ratio_energy"]),
]
ACTIVITY_VIEWS = [
    ("intra", ["intra_cosine", "intra_euclidean", "intra_rocket_ppv"]),
    ("inter", ["inter_cosine", "inter_euclidean", "inter_rocket_ppv"]),
]

# -- Training (Section 4.4) -------------------------------------------------
RUN_SEED = 1
EPOCHS = 100
VAL_FRACTION = 0.1
IMAGE_SIZE = 224           # input resolution of the pretrained backbone

# Hyperparameters for training.
ATK_HP_DEFAULT = {"lr": 1e-4, "batch_size": 32, "patience": 10,
                  "dropout": 0.3, "per_view_dim": 128}
ACT_HP_DEFAULT = {"lr": 3e-4, "batch_size": 32, "patience": 10,
                  "dropout": 0.3, "per_view_dim": 128,
                  "raw_embed_dim": 128, "per_channel_dim": 32}

# -- Execution --------------------------------------------------------------
MAX_CONCURRENT_FOLDS = 8
GPU_START_INDEX = 0         # first CUDA device to use
OUT_DIR = "mirror"          # results/<dataset>/<OUT_DIR>/
DEBUG = False               # keep only DEBUG_PER_SUBJECT windows per subject
DEBUG_PER_SUBJECT = 8

# -- Datasets ---------------------------------------------------------------
# display name -> cache directory written by prepare_dataset.py
DATASETS = {
    "PPGDaLIA_chest": "dataset_cache/ppg-chest",
    "PPGDaLIA_wrist": "dataset_cache/ppg-wrist",
    "MMASH_day1": "dataset_cache/mmash-day1",
}

# Channel order of each raw recording, resolved by longest prefix of the cache
# directory name. The order is fixed within a dataset, so a given block
# position in a tiled image always holds the same sensor.
CHANNEL_LAYOUTS = {
    "ppg-wrist": ["eda_microsec", "acc_x", "acc_y", "acc_z",
                  "bvp", "temp_c", "heart_rate_bpm"],
    "ppg-chest": ["ecg", "resp", "acc_x", "acc_y", "acc_z",
                  "heart_rate_bpm"],
    "mmash": ["acc_x", "acc_y", "acc_z", "heart_rate_bpm"],
}

# Subject ranges and corruption rate used when building each cache.
PREPARE_SUBJECTS = {
    "ppg-chest": (1, 15),
    "ppg-wrist": (1, 15),
    "mmash": (1, 22),
}
