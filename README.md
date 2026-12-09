# MIRROR

Reference implementation of **MIRROR**.

A novel visual representation learning approach for robust classification of multivariate 
wearable data. MIRROR constructs task-specific visual representations that capture relationships
among temporal segments, sensor channels, and consecutive windows. To identify atypical patterns, 
MIRROR represents each window as a difference from a task-specific reference distribution. These
differences are rendered as RGB images and encoded by fine-tuned vision backbones.


## Files

| file | paper |
|---|---|
| `config.py` | every constant; no command-line arguments |
| `prepare_dataset.py` | windowing and window labels (Sec. 3); cosine and Euclidean intra/inter views (Sec. 4.1) |
| `features.py` | PPV, scale-ratio view, per-channel statistics (Sec. 4.1) |
| `references.py` | activity, clean and temporal references (Sec. 4.2); difference images (Sec. 4.3) |
| `model.py` | encoders, fusion, training, decision threshold (Sec. 4.4) |
| `metrics.py` | per-fold scores and result files (Sec. 5.3) |
| `run_mirror.py` | leave-one-subject-out evaluation (Sec. 5) |
| `util.py` | progress output and path helpers |

## Requirements

```
pip install -r requirements.txt
```

Python 3.10 or newer and one CUDA device. All dependencies are under
permissive licences (BSD, MIT, HPND).

## Data

Raw recordings are expected under `Data/<dataset>/`, one pickle per subject:

```
Data/ppg-chest/S1/attacked.pkl        PPG-DaLiA, chest montage
Data/ppg-wrist/S1/attacked.pkl        PPG-DaLiA, wrist montage
Data/mmash/user_1/attacked.pkl        MMASH, day one
```

Each pickle holds one array per sensor channel (named as in
`config.CHANNEL_LAYOUTS`), an `activity` array of per-time-step activity
codes, and an `attack_trace` mapping each time step to the corruption applied
there, with the key `legit` marking an uncorrupted step.

## Running

```
python prepare_dataset.py     # once per dataset; writes dataset_cache/
python run_mirror.py          # the evaluation; writes results/
```

`prepare_dataset.py` computes the parts of the representation that depend
only on the raw signal and caches them, since they are identical across
folds. `run_mirror.py` derives the remaining streams, builds the per-fold
references and difference images, and trains both branches for every fold in
parallel across the available GPUs.

Results are written to `results/<dataset>/<OUT_DIR>/`:

```
attack.csv        per-fold corruption detection scores
activity.csv      per-fold activity recognition scores
combined.csv      per-fold combined-task scores
predictions.csv   per-window predictions and class probabilities
```

Each row is one fold; the numbers reported in the paper are the mean and
standard deviation over the rows.

## Configuration

Everything is a constant at the top of `config.py`. The settings as shipped
are the ones the paper reports. 

## Reproducibility

CUDA convolution backward kernels accumulate with `atomicAdd`, whose
summation order depends on thread scheduling. Early stopping then turns
last-bit differences into a different kept checkpoint. `run_mirror.py`
therefore sets `CUBLAS_WORKSPACE_CONFIG` and enables deterministic cuDNN
algorithms before importing torch; without this, two runs at the same seed do
not agree and an ablation against a single run is not interpretable.

The temporal reference used by the scale-ratio view is transductive: it is
computed from the unlabelled windows surrounding the current one within the
same recording, including at test time. No labels and no training-subject
data enter it. This corresponds to a device calibrating against a recording
rather than to strictly per-window inference, and is stated as a limitation
in the paper.

## Affiliation
The source code is being published in affiliation with the Data Science and Intelligent Systems Group (DSIS), University of Bonn, Germany (https://www.uni-bonn.de) and the Lamarr Institute for Machine Learning and Artificial Intelligence, Bonn, Germany (https://lamarr-institute.org/).


## Acknowledgements
This work was partially funded by the German Federal Ministry of Research,
Technology and Space (BMFTR) (“SecureNeuroAI”, 16KIS2345K).
