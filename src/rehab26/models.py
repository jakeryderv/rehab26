"""Models, in Keras. Every model takes a sequence batch of shape (B, T, F) and a one-hot exercise code (B, n_ex),
and returns one logit per repetition, shape (B, 1).

Each model standardizes its own input with statistics fitted on the training fold (`fit_scaler`), so
augmentation can be applied to unstandardized sequences before the model sees them.
"""
import math

import keras
import numpy as np
from keras import layers, ops


def summarize_np(x):
    """(N, T, F) -> (N, 4F): mean, min, max, range of every feature over time."""
    mn, mx = x.min(axis=1), x.max(axis=1)
    return np.concatenate([x.mean(axis=1), mn, mx, mx - mn], axis=1)


class Summarize(layers.Layer):
    """(B, T, F) -> (B, 4F): mean, min, max, range of every feature over time."""

    def call(self, x):
        mn, mx = ops.min(x, axis=1), ops.max(x, axis=1)
        return ops.concatenate([ops.mean(x, axis=1), mn, mx, mx - mn], axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 4 * input_shape[2])


class AttentionPool(layers.Layer):
    """Weighted sum over time, with weights from a small scoring network. Returns (pooled, weights)."""

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.score_hidden = layers.Dense(units, activation="tanh")
        self.score = layers.Dense(1)

    def call(self, h):
        w = ops.softmax(ops.squeeze(self.score(self.score_hidden(h)), axis=-1), axis=1)
        return ops.sum(h * ops.expand_dims(w, -1), axis=1), w

    def get_config(self):
        return {**super().get_config(), "units": self.units}


class Augment(layers.Layer):
    """Random training-time perturbations of a batch of unstandardized sequences (B, T, F). Inactive at inference.

    time_warp: strength of a smooth random speed-up / slow-down within the repetition (0 disables).
    jitter:    Gaussian noise, as a fraction of each feature's standard deviation (`feature_std`, length F).
    rotate:    maximum rotation about the vertical axis in degrees. Only valid for coordinate features,
               which are laid out as joint-major (x, y, z) triples.
    scale:     maximum relative change in overall size. Coordinate features only.
    """

    def __init__(self, time_warp=0.0, jitter=0.0, rotate=0.0, scale=0.0, feature_std=None, seed=None, **kwargs):
        super().__init__(**kwargs)
        self.time_warp, self.jitter, self.rotate, self.scale = time_warp, jitter, rotate, scale
        if jitter and feature_std is None:
            raise ValueError("jitter needs feature_std")
        self.feature_std = None if feature_std is None else np.asarray(feature_std, "float32")
        self.seed = seed
        self.rng = keras.random.SeedGenerator(seed)

    def call(self, x, training=False):
        if not training:
            return x
        b, t, f = ops.shape(x)[0], x.shape[1], x.shape[2]
        uniform = lambda shape: keras.random.uniform(shape, seed=self.rng)
        if self.rotate or self.scale:
            p = ops.reshape(x, (b, t, f // 3, 3))
            theta = (uniform((b, 1, 1)) * 2 - 1) * math.radians(self.rotate)
            s = 1 + (uniform((b, 1, 1)) * 2 - 1) * self.scale
            c, sn = ops.cos(theta), ops.sin(theta)
            px, py, pz = p[..., 0], p[..., 1], p[..., 2]
            x = ops.reshape(ops.stack([(c * px + sn * pz) * s, py * s, (-sn * px + c * pz) * s], axis=-1), (b, t, f))
        if self.time_warp:
            grid = ops.expand_dims(ops.linspace(0.0, 1.0, t), 0)
            amp = uniform((b, 1)) * self.time_warp
            phase = uniform((b, 1))
            # monotonic for amp < 1: derivative is 1 + amp * cos(...)
            pos = grid + amp * (ops.sin(2 * math.pi * (grid + phase)) - ops.sin(2 * math.pi * phase)) / (2 * math.pi)
            pos = ops.clip(pos, 0.0, 1.0) * (t - 1)
            lo = ops.minimum(ops.cast(ops.floor(pos), "int32"), t - 1)
            hi = ops.minimum(lo + 1, t - 1)
            w = ops.expand_dims(pos - ops.cast(lo, x.dtype), -1)
            at = lambda idx: ops.take_along_axis(x, ops.broadcast_to(ops.expand_dims(idx, -1), (b, t, f)), axis=1)
            x = at(lo) * (1 - w) + at(hi) * w
        if self.jitter:
            x = x + keras.random.normal(ops.shape(x), seed=self.rng) * self.jitter * self.feature_std
        return x

    def get_config(self):
        std = None if self.feature_std is None else self.feature_std.tolist()
        return {**super().get_config(), "time_warp": self.time_warp, "jitter": self.jitter, "rotate": self.rotate,
                "scale": self.scale, "feature_std": std, "seed": self.seed}


def _head(h, dropout):
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(64, activation="relu")(h)
    h = layers.Dropout(dropout)(h)
    return layers.Dense(1, name="logit")(h)


def summary_mlp(x, ex, hidden=(128, 64), dropout=0.3):
    """MLP on per-repetition summary statistics. Sees how far things moved, not in what order."""
    z = layers.Normalization(name="scaler")(Summarize(name="summary")(x))
    h = layers.Concatenate()([z, ex])
    for units in hidden:
        h = layers.Dropout(dropout)(layers.Dense(units, activation="relu")(h))
    return layers.Dense(1, name="logit")(h)


def cnn1d(x, ex, widths=(64, 128, 128), kernel=5, dropout=0.3):
    """Three 1D convolution blocks over time, then global average and max pooling."""
    h = layers.Normalization(name="scaler")(x)
    for i, width in enumerate(widths):
        h = layers.Conv1D(width, kernel, padding="same")(h)
        h = layers.ReLU()(layers.BatchNormalization()(h))
        if i < len(widths) - 1:
            h = layers.MaxPooling1D(2)(h)
    h = layers.Concatenate()([layers.GlobalAveragePooling1D()(h), layers.GlobalMaxPooling1D()(h), ex])
    return _head(h, dropout)


def bigru_attention(x, ex, hidden=64, n_layers=2, dropout=0.3):
    """Bidirectional GRU with attention pooling over time."""
    h = layers.Normalization(name="scaler")(x)
    h = layers.Dropout(dropout)(layers.Dense(hidden, activation="relu")(h))
    for i in range(n_layers):
        h = layers.Bidirectional(layers.GRU(hidden, return_sequences=True))(h)
        if i < n_layers - 1:
            h = layers.Dropout(dropout)(h)
    pooled, _ = AttentionPool(64, name="attention")(h)
    return _head(layers.Concatenate()([pooled, ex]), dropout)


MODELS = {"mlp": summary_mlp, "cnn": cnn1d, "bigru": bigru_attention}


def build_model(kind, n_feat, n_steps=64, n_ex=3, augment=None, **kwargs):
    """A Keras model with inputs (sequence, exercise one-hot). `augment` is an Augment layer or None."""
    seq = keras.Input((n_steps, n_feat), name="sequence")
    ex = keras.Input((n_ex,), name="exercise")
    x = augment(seq) if augment is not None else seq
    return keras.Model([seq, ex], MODELS[kind](x, ex, **kwargs), name=kind)


def fit_scaler(model, x_train):
    """Fit the model's input standardization on training sequences (N, T, F)."""
    x_train = np.asarray(x_train, "float32")
    model.get_layer("scaler").adapt(summarize_np(x_train) if model.name == "mlp" else x_train)


def attention_weights(model, seq, ex, batch_size=512):
    """Attention over time, (N, T), for a `bigru` model."""
    probe = keras.Model(model.inputs, model.get_layer("attention").output[1])
    return probe.predict([seq, ex], batch_size=batch_size, verbose=0)
