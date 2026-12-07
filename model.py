"""Encoders, fusion and training (Section 4.4).

One network per task per fold. The two branches share the construction of the
representation but not a single parameter: each has its own encoders, trained
on its own images against its own references.
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from config import (ACT_HP_BY_DATASET, ACT_HP_DEFAULT, ATK_HP_BY_DATASET,
                    ATK_HP_DEFAULT, IMAGE_SIZE)

# Loaded once; each view group gets its own deep copy, so the encoders are
# independent and no weights are shared between view groups or tasks.
_BASE_BACKBONE = resnet18(weights=ResNet18_Weights.DEFAULT)

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def resolve_hp(ds_name):
    """-> (corruption HP, activity HP, provenance string for the log)."""
    atk = ATK_HP_BY_DATASET.get(ds_name)
    act = ACT_HP_BY_DATASET.get(ds_name)
    if atk is None or act is None:
        return (dict(ATK_HP_DEFAULT), dict(ACT_HP_DEFAULT),
                f"untuned defaults for {ds_name!r}")
    return dict(atk), dict(act), f"tuned for {ds_name!r}"


def to_tensor(img):
    """PIL image -> normalized (3, 224, 224) tensor for the backbone."""
    x = np.nan_to_num(np.asarray(img, dtype=np.float32))
    if x.ndim == 3 and x.shape[-1] == 3:
        x = np.moveaxis(x, -1, 0)
    mn, mx = x.min(), x.max()
    x = (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)
    t = torch.tensor(x, dtype=torch.float32)
    if t.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        t = F.interpolate(t.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE),
                          mode="bilinear", align_corners=False).squeeze(0)
    return (t - _IMAGENET_MEAN) / _IMAGENET_STD


class MultiViewDataset(Dataset):
    """Images are converted per item; the statistics are small enough to hold
    as one tensor."""

    def __init__(self, X_views, y, stats=None):
        self.n_views = len(X_views)
        self.X_views = X_views
        self.y = torch.tensor(np.asarray(y).astype(int), dtype=torch.long)
        self.stats = (torch.tensor(np.asarray(stats, dtype=np.float32))
                      if stats is not None else None)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        views = tuple(to_tensor(self.X_views[v][i])
                      for v in range(self.n_views))
        stats = self.stats[i] if self.stats is not None else torch.zeros(1)
        return views, stats, self.y[i]


class StatsEncoder(nn.Module):
    """MLP over the precomputed per-channel statistics.

    One head is shared across channels: the statistics vector has the same
    layout for every channel, so one set of weights learns what each
    statistic means instead of relearning it per sensor. The per-channel
    embeddings are concatenated rather than pooled, which preserves each
    sensor's identity.

    The batch normalization uses batch statistics and normalizes each
    (channel, statistic) pair independently, so a window louder than its
    batch stays distinguishable -- which is the information this stream
    exists to carry.
    """

    def __init__(self, n_channels, n_stats, embed_dim=128,
                 per_channel_dim=32, dropout=0.3):
        super().__init__()
        self.n_ch = int(n_channels)
        self.n_stats = int(n_stats)
        self.bn = nn.BatchNorm1d(self.n_ch * self.n_stats)
        self.head = nn.Sequential(
            nn.Linear(self.n_stats, per_channel_dim), nn.ReLU(),
            nn.Dropout(dropout))
        self.mix = nn.Sequential(
            nn.Linear(self.n_ch * per_channel_dim, embed_dim), nn.ReLU(),
            nn.Dropout(dropout))
        self.describe = (f"{self.n_ch}ch x {self.n_stats}stat "
                         f"-> {per_channel_dim}")

    def forward(self, x):
        B = x.shape[0]
        z = self.bn(x.reshape(B, -1)).reshape(B, self.n_ch, self.n_stats)
        return self.mix(self.head(z).reshape(B, -1))


class MultiViewNetwork(nn.Module):
    """One ResNet-18 per view group, concatenated, plus an optional
    statistics stream for the activity branch.

    ResNet-18 rather than a larger backbone: the difference images are smooth
    matrix representations rather than natural photographs, and the low
    capacity limits overfitting on the small per-fold training sets that LOSO
    produces.
    """

    def __init__(self, num_views, num_classes, per_view_dim=128, dropout=0.3,
                 stats_cfg=None, stats_embed_dim=128, per_channel_dim=32):
        super().__init__()
        self.num_views = num_views
        self.cnns = nn.ModuleList()
        self.projs = nn.ModuleList()
        for _ in range(num_views):
            backbone = copy.deepcopy(_BASE_BACKBONE)
            self.cnns.append(nn.Sequential(*list(backbone.children())[:-1]))
            self.projs.append(nn.Sequential(
                nn.Linear(backbone.fc.in_features, per_view_dim), nn.ReLU(),
                nn.Dropout(dropout)))

        fused_dim = per_view_dim * num_views
        self.use_stats = stats_cfg is not None
        if self.use_stats:
            self.stats_encoder = StatsEncoder(
                n_channels=stats_cfg["n_channels"],
                n_stats=stats_cfg["n_stats"],
                embed_dim=stats_embed_dim,
                per_channel_dim=per_channel_dim,
                dropout=dropout)
            fused_dim += stats_embed_dim

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, num_classes))

    def forward(self, images, stats=None):
        feats = [self.projs[v](self.cnns[v](images[v]).flatten(1))
                 for v in range(self.num_views)]
        if self.use_stats:
            feats.append(self.stats_encoder(stats))
        return self.classifier(torch.cat(feats, dim=1))


def to_class_index(labels, class_values):
    """Map label values to positions in class_values.

    Cross-entropy requires targets in [0, num_classes). Raw label values
    assume 0..K-1 with every class present in the fold, and neither holds in
    general: a dataset may label activities from 1, and a leave-one-subject-
    out fold may be missing a class entirely.
    """
    lookup = {int(v): i for i, v in enumerate(class_values)}
    missing = sorted(set(int(v) for v in labels) - set(lookup))
    if missing:
        raise ValueError(f"labels {missing} not in {list(class_values)}")
    return np.array([lookup[int(v)] for v in labels], dtype=np.int64)


def train_model(model, X_views, y, device, stats=None, val_idx=None,
                epochs=100, batch_size=32, lr=1e-4, patience=10):
    """Train one branch with class-weighted cross-entropy and early stopping.

    The weights are inversely proportional to the class frequencies, which
    both tasks need under the imbalance of Section 3. Early stopping selects
    the checkpoint with the lowest loss on a validation split drawn from the
    training subjects only.
    """
    log = []
    val_idx = np.asarray(val_idx)
    tr_idx = np.setdiff1d(np.arange(len(y)), val_idx)

    def subset(idx):
        return MultiViewDataset(
            [[X_views[v][i] for i in idx] for v in range(len(X_views))],
            y[idx], stats[idx] if stats is not None else None)

    gen = torch.Generator()
    gen.manual_seed(int(torch.initial_seed()) % (2 ** 31))
    tr_ds, val_ds = subset(tr_idx), subset(val_idx)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           num_workers=0, pin_memory=True, generator=gen,
                           drop_last=len(tr_ds) % batch_size == 1)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = model.to(device)
    n_out = model.classifier[-1].out_features
    present = np.unique(y)
    w = np.ones(n_out, dtype=np.float64)
    w[present] = compute_class_weight("balanced", classes=present, y=y)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=1e-5)

    ckpt = f"best_{os.getpid()}_{id(model)}.pt"
    best, waited = np.inf, 0
    for epoch in range(epochs):
        model.train()
        for views, st, yb in tr_loader:
            views = [v.to(device) for v in views]
            optimizer.zero_grad()
            criterion(model(views, st.to(device)), yb.to(device)).backward()
            optimizer.step()

        model.eval()
        loss = 0.0
        with torch.no_grad():
            for views, st, yb in val_loader:
                views = [v.to(device) for v in views]
                yb = yb.to(device)
                loss += criterion(model(views, st.to(device)),
                                  yb).item() * yb.size(0)
        loss /= len(val_ds)
        log.append(f"epoch {epoch + 1}/{epochs} - val_loss: {loss:.4f}")

        if loss < best:
            best, waited = loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            waited += 1
            if waited >= patience:
                log.append(f"early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(ckpt, weights_only=True))
    os.remove(ckpt)
    return model, log


def predict_proba(model, X_views, device, stats=None, batch_size=64):
    ds = MultiViewDataset(list(X_views),
                          np.zeros(len(X_views[0]), dtype=int), stats)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for views, st, _ in loader:
            views = [v.to(device) for v in views]
            out.append(torch.softmax(model(views, st.to(device)),
                                     dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def tune_threshold(y_true, positive_probs, positive_label):
    """Decision threshold maximising corrupted-class F1 on the validation
    split, Section 4.4.

    Corrupted windows are a small minority, so the argmax boundary is not the
    operating point that maximises F1 for that class.
    """
    best_f1, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        pred = np.where(positive_probs >= t, positive_label,
                        1 - positive_label)
        f1 = f1_score(y_true, pred, pos_label=positive_label, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1
