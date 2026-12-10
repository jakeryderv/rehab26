"""Part C: build fixed-length sequences from any pose source and train classifiers under different splits.

Every source (a pose model's 3D keypoints, or motion capture) is brought to one form before training, so the
same classifier can be trained on any of them and tested on another dataset:

- the twelve joints every source has, as 3D points;
- centred on the middle of the hips, and scaled by the length of the trunk, so position and body size drop out;
- turned about the vertical so the person faces forward at the start of the repetition, so the camera's
  viewpoint drops out as far as the pose model's 3D is right;
- resampled to 64 time steps, so the speed of the repetition drops out.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from rehab26.poses import J, Mocap, load_pose, read_clips

EX_INDEX = {e: i for i, e in enumerate(range(1, 8))}     # one-hot slot of each exercise id, shared by both datasets
N_STEPS = 64


def resample(seq, n=N_STEPS):
    """Linearly interpolate a (frames, ...) array to n evenly spaced time steps."""
    pos = np.linspace(0, len(seq) - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    w = (pos - lo).reshape(-1, *[1] * (seq.ndim - 1))
    return seq[lo] * (1 - w) + seq[hi] * w


def fill_gaps(xyz):
    """Fill frames where the model found nobody by interpolating each coordinate over time."""
    bad = np.isnan(xyz).any(axis=(1, 2))
    if not bad.any():
        return xyz
    t = np.arange(len(xyz))
    flat = xyz.reshape(len(xyz), -1).copy()
    for k in range(flat.shape[1]):
        flat[bad, k] = np.interp(t[bad], t[~bad], flat[~bad, k])
    return flat.reshape(xyz.shape)


def canonical(xyz, y_up=False, start_frac=0.1):
    """(T,12,3) -> (T,12,3) centred on the hips, trunk length 1, facing forward at the start, y pointing down."""
    p = xyz.copy()
    if y_up:                      # motion capture: turn half a circle about x so y points down like the pose models
        p[..., 1:] *= -1
    hips = (p[:, J["l_hip"]] + p[:, J["r_hip"]]) / 2
    shoulders = (p[:, J["l_shoulder"]] + p[:, J["r_shoulder"]]) / 2
    p = (p - hips[:, None]) / np.linalg.norm(shoulders - hips, axis=-1).mean()
    k = max(1, int(len(p) * start_frac))
    d = ((p[:k, J["l_shoulder"]] - p[:k, J["r_shoulder"]]) + (p[:k, J["l_hip"]] - p[:k, J["r_hip"]])).mean(axis=0)
    th = np.arctan2(d[2], d[0])
    c, s = np.cos(th), np.sin(th)
    x, z = p[..., 0].copy(), p[..., 2].copy()
    p[..., 0], p[..., 2] = c * x + s * z, -s * x + c * z
    return p


def load_sequences(poses_root, dataset, source, data_root=None):
    """Return (X, meta). X is (N, 64, 36); meta has one row per sequence with the clip's fields and y (1 = correct).

    A pose model gives one sequence per clip (repetition and camera). `source="mocap"` gives one per repetition,
    needs `data_root`, and exists for REHAB24-6 only. REHAB24-6 repetitions with flagged motion capture are
    dropped for every source, so all sources cover the same repetitions.
    """
    clips = read_clips(poses_root, dataset)
    flagged = set()
    if dataset == "rehab24":
        if data_root is None:
            raise ValueError("REHAB24-6 needs data_root, to read which repetitions have flagged motion capture")
        with open(Path(data_root) / "rehab24-6/raw/Segmentation.csv", newline="") as f:
            flagged = {i for i, r in enumerate(csv.DictReader(f, delimiter=";")) if r["mocap_erroneous"] == "1"}
    clips = [c for c in clips if c["row"] not in flagged]
    if source == "mocap":
        mocap = Mocap(Path(data_root) / "rehab24-6/extracted")
        clips = [c for c in clips if c["cam"] == 17]                # one row per repetition
        frames = [load_pose(poses_root, c, "mediapipe")["frames"] for c in clips]   # the frames the video has
        poses = [canonical(mocap.load(c, f)["xyz"], y_up=True) for c, f in zip(clips, frames)]
    else:
        poses = [canonical(fill_gaps(load_pose(poses_root, c, source)["xyz"])) for c in clips]
    X = np.stack([resample(p).reshape(N_STEPS, -1) for p in poses]).astype("float32")
    meta = pd.DataFrame(clips).assign(y=lambda m: m.correct.astype(int), source=source)
    meta["person"] = meta.dataset + ":" + meta.person.astype(str)   # person ids are only unique within a dataset
    return X, meta.reset_index(drop=True)


def person_folds(meta):
    """Leave one person out: [(train rows, test rows, person)], one per person."""
    return [(np.flatnonzero(meta.person != p), np.flatnonzero(meta.person == p), p) for p in sorted(meta.person.unique())]


def repetition_folds(meta, k=5, seed=0):
    """Split repetitions, not people, into k folds: every person is in training and in test.

    Both cameras' views of a repetition stay in the same fold, and each person's repetitions of each exercise and
    label are spread evenly across folds.
    """
    rng = np.random.default_rng(seed)
    reps = meta.drop_duplicates(["dataset", "row"])[["dataset", "row", "person", "exercise_id", "y"]].copy()
    reps["fold"] = -1
    for _, g in reps.groupby(["person", "exercise_id", "y"]):
        reps.loc[rng.permutation(g.index), "fold"] = (np.arange(len(g)) + rng.integers(k)) % k
    fold = meta.merge(reps[["dataset", "row", "fold"]], on=["dataset", "row"]).fold.values
    return [(np.flatnonzero(fold != i), np.flatnonzero(fold == i), f"fold {i}") for i in range(k)]


def run(name, kind, X, meta, folds, seeds=(0, 1, 2), config=None, **tags):
    """Train `kind` on every fold and seed. Returns one row per test sequence, fold and seed, with its probability."""
    from rehab26.train import TrainConfig, train_model      # imported here so reading results does not load Keras
    out = []
    for seed in seeds:
        for train, test, fold in folds:
            _, prob, _ = train_model(kind, X, meta, train, test, seed, config or TrainConfig(), ex_index=EX_INDEX)
            out.append(meta.iloc[test][["dataset", "clip_id", "row", "person", "exercise_id", "cam", "y"]].assign(
                condition=name, model=kind, seed=seed, fold=fold, prob=prob, **tags))
    return pd.concat(out, ignore_index=True)


def run_transfer(name, kind, X_train, meta_train, X_test, meta_test, seeds=(0, 1, 2), config=None, **tags):
    """Train on one set and test on another (for example, on another dataset)."""
    X = np.concatenate([X_train, X_test])
    meta = pd.concat([meta_train, meta_test], ignore_index=True)
    folds = [(np.arange(len(X_train)), np.arange(len(X_train), len(X)), "transfer")]
    return run(name, kind, X, meta, folds, seeds, config, **tags)


def balanced_accuracy(d):
    """Mean of the accuracy on correct and on incorrect repetitions, at a threshold of one half."""
    pred = d.prob.values > 0.5
    y = d.y.values == 1
    return (pred[y].mean() + (~pred[~y]).mean()) / 2


def score(preds, by=("condition", "model")):
    """Balanced accuracy per test person (averaged over seeds), then the mean and spread across people."""
    by = list(by)
    per = preds.groupby(by + ["person", "seed"]).apply(balanced_accuracy, include_groups=False)
    per = per.groupby(by + ["person"]).mean()
    out = per.groupby(by).agg(["mean", "std", "count"])
    return out.rename(columns={"mean": "balanced_accuracy", "std": "std_people", "count": "people"})
