"""Batching, augmentation, and the training / evaluation loop shared by all experiments (Keras)."""
import time
from dataclasses import dataclass, field

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

EX_INDEX = {1: 0, 6: 1, 7: 2}     # default: the three REHAB26 exercises
from .models import Augment, build_model, fit_scaler


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    model_kwargs: dict = field(default_factory=dict)


def make_inputs(seq, exercise_ids, y, ex_index=EX_INDEX):
    """Model inputs [sequences (N, T, F), one-hot exercise code] and labels (N, 1), as float32 arrays."""
    ex = np.eye(len(ex_index), dtype="float32")[[ex_index[e] for e in exercise_ids]]
    return [np.ascontiguousarray(seq, dtype="float32"), ex], np.asarray(y, "float32").reshape(-1, 1)


def train_model(kind, seq, meta, train_idx, val_idx, seed, config=None, augment=None, ex_index=EX_INDEX):
    """Train one model on one fold. Returns (per-epoch history, final validation probabilities, model).

    `augment` is a dict of Augment settings (time_warp, jitter, rotate, scale) or None.
    """
    config = config or TrainConfig()
    keras.utils.set_random_seed(seed)
    ex, y = meta.exercise_id.values, meta.y.values
    x_train, y_train = make_inputs(seq[train_idx], ex[train_idx], y[train_idx], ex_index)
    x_val, y_val = make_inputs(seq[val_idx], ex[val_idx], y[val_idx], ex_index)
    layer = None
    if augment:
        std = x_train[0].std(axis=(0, 1)) if augment.get("jitter") else None
        layer = Augment(**augment, feature_std=std, seed=seed)
    model = build_model(kind, seq.shape[2], seq.shape[1], n_ex=len(ex_index), augment=layer, **config.model_kwargs)
    fit_scaler(model, x_train[0])
    model.compile(optimizer=keras.optimizers.AdamW(config.lr, weight_decay=config.weight_decay),
                  loss=keras.losses.BinaryCrossentropy(from_logits=True),
                  metrics=[keras.metrics.BinaryAccuracy(name="acc", threshold=0.0)])
    fit = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=config.epochs,
                    batch_size=config.batch_size, shuffle=True, verbose=0)
    history = pd.DataFrame(dict(epoch=np.arange(1, config.epochs + 1), train_loss=fit.history["loss"],
                                val_loss=fit.history["val_loss"], val_acc=fit.history["val_acc"]))
    logits = model.predict(x_val, batch_size=512, verbose=0).ravel()
    return history, 1 / (1 + np.exp(-np.clip(logits, -50, 50))), model


def run_condition(name, kind, seq, meta, folds, seeds=(0, 1, 2), config=None, augment=None, verbose=True):
    """Train one (model, features) condition on every fold and seed.

    Returns (scores, predictions, histories) as DataFrames tagged with the condition name.
    """
    t0 = time.time()
    scores, preds, hists = [], [], []
    for seed in seeds:
        for train_idx, val_idx, val_person in folds:
            hist, prob, _ = train_model(kind, seq, meta, train_idx, val_idx, seed, config, augment)
            y = meta.y.values[val_idx]
            pred = (prob > 0.5).astype(int)
            scores.append(dict(condition=name, seed=seed, val_person=val_person,
                               acc=accuracy_score(y, pred), f1=f1_score(y, pred), auc=roc_auc_score(y, prob),
                               recall=pred[y == 1].mean(), specificity=1 - pred[y == 0].mean(),
                               train_loss=hist.train_loss.iloc[-1], val_loss=hist.val_loss.iloc[-1],
                               best_epoch_acc=hist.val_acc.max()))
            preds.append(meta.iloc[val_idx].assign(condition=name, seed=seed, prob=prob, pred=pred))
            hists.append(hist.assign(condition=name, seed=seed, val_person=val_person))
    scores = pd.DataFrame(scores)
    if verbose:
        print(f"{name:40s} val acc {scores.acc.mean():.3f}  ({time.time() - t0:.0f}s)")
    return scores, pd.concat(preds), pd.concat(hists)


def summarize_scores(scores, order=None):
    """One row per condition: means over folds and seeds, plus spread across participants and seeds."""
    g = scores.groupby("condition")
    out = g[["acc", "f1", "auc", "recall", "specificity", "train_loss", "val_loss", "best_epoch_acc"]].mean()
    out.insert(1, "acc_std_folds", scores.groupby(["condition", "val_person"]).acc.mean().unstack().std(axis=1))
    out.insert(2, "acc_std_seeds", scores.groupby(["condition", "seed"]).acc.mean().unstack().std(axis=1))
    return out.reindex(order) if order is not None else out
