import numpy as np
import pandas as pd

from rehab26.clips import FIELDS, build_clips, write_clips
from rehab26.data import participant_folds, resample
from rehab26.features import (L_SH, R_SH, biomech_features, canonicalize_rotation, normalize_by_group,
                              relative_to_start, shoulder_yaw)
from rehab26.models import MODELS, Augment, attention_weights, build_model, fit_scaler
from rehab26.train import TrainConfig, train_model


def random_pose(n=6, t=64, seed=0):
    return np.random.default_rng(seed).normal(size=(n, t, 33, 3)).astype(np.float32)


def test_resample_keeps_endpoints_and_is_linear():
    seq = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    out = resample(seq, 19)
    assert out.shape == (19, 3)
    np.testing.assert_allclose(out[[0, -1], 0], [0, 9])
    np.testing.assert_allclose(np.diff(out[:, 0]), 0.5)


def test_rotation_alignment_removes_yaw():
    P = random_pose() * 0.01
    P[:, :, L_SH] += [0.2, 0, 0.1]
    P[:, :, R_SH] -= [0.2, 0, 0.1]
    assert np.abs(shoulder_yaw(P)).mean() > 10
    assert np.abs(shoulder_yaw(canonicalize_rotation(P))).mean() < 5


def test_biomech_is_invariant_to_rotation_about_vertical():
    P = random_pose()
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    np.testing.assert_allclose(biomech_features(P)[0], biomech_features(P @ R.T)[0], atol=1e-3)


def test_group_normalization_and_start_relative():
    seq = np.random.default_rng(0).normal(3, 2, size=(8, 16, 5)).astype(np.float32)
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    z = normalize_by_group(seq, groups)
    np.testing.assert_allclose(z[groups == 1].mean(axis=(0, 1)), 0, atol=1e-4)
    np.testing.assert_allclose(z[groups == 1].std(axis=(0, 1)), 1, atol=1e-3)
    np.testing.assert_allclose(relative_to_start(seq, 0.1)[:, 0], 0, atol=1e-6)


def test_folds_never_share_a_participant_or_touch_the_test_person():
    meta = pd.DataFrame({"person": list("AABBCCDDEE")})
    folds = participant_folds(meta, test_person="E")
    assert [v for _, _, v in folds] == list("ABCD")
    for train, val, _ in folds:
        assert not set(meta.person[train]) & set(meta.person[val])
        assert "E" not in set(meta.person[train]) | set(meta.person[val])


def test_models_and_augmentation_shapes():
    rng = np.random.default_rng(0)
    x, ex = rng.normal(size=(4, 64, 99)).astype("float32"), np.eye(3, dtype="float32")[[0, 1, 2, 0]]
    aug = Augment(time_warp=0.5, jitter=0.05, rotate=20, scale=0.1, feature_std=np.ones(99), seed=0)
    assert tuple(aug(x, training=True).shape) == x.shape
    np.testing.assert_array_equal(np.asarray(aug(x)), x)  # inactive outside training
    for kind in MODELS:
        model = build_model(kind, 99, augment=Augment(time_warp=0.5, rotate=20, seed=0))
        fit_scaler(model, x)
        assert tuple(model([x, ex], training=True).shape) == (4, 1)
    assert attention_weights(build_model("bigru", 99), x, ex).shape == (4, 64)


def test_rotation_augmentation_preserves_joint_distances():
    x = np.random.default_rng(0).normal(size=(2, 8, 99)).astype("float32")
    out = np.asarray(Augment(rotate=45, seed=0)(x, training=True))
    d = lambda a: np.linalg.norm(a.reshape(2, 8, 33, 3)[:, :, 0] - a.reshape(2, 8, 33, 3)[:, :, 1], axis=-1)
    assert not np.allclose(out, x)
    np.testing.assert_allclose(d(x), d(out), atol=1e-4, rtol=1e-4)


def test_time_warp_keeps_endpoints_and_stays_within_range():
    x = np.tile(np.linspace(0, 1, 32, dtype="float32")[None, :, None], (3, 1, 6))
    out = np.asarray(Augment(time_warp=0.8, seed=1)(x, training=True))
    np.testing.assert_allclose(out[:, [0, -1]], x[:, [0, -1]], atol=1e-5)
    assert (np.diff(out, axis=1) >= -1e-6).all()  # a monotonic ramp stays monotonic


def test_training_learns_a_separable_toy_problem():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 40)
    seq = rng.normal(size=(80, 16, 6)).astype("float32") + y[:, None, None] * 2.0
    meta = pd.DataFrame({"exercise_id": np.tile([1, 6, 7, 1], 20), "y": y})
    idx = np.arange(80)
    hist, prob, _ = train_model("cnn", seq, meta, idx[:60], idx[60:], seed=0, config=TrainConfig(epochs=5),
                                augment=dict(jitter=0.05))
    assert list(hist.columns) == ["epoch", "train_loss", "val_loss", "val_acc"] and len(hist) == 5
    assert ((prob > 0.5) == y[60:]).mean() > 0.9


def test_clips_index_both_datasets(tmp_path):
    def dataset(folder, header, rows, videos):
        (tmp_path / folder / "raw").mkdir(parents=True)
        (tmp_path / folder / "raw" / "Segmentation.csv").write_text("\n".join([header, *rows]) + "\n")
        for v in videos:
            (tmp_path / folder / "extracted" / "videos" / v).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / "extracted" / "videos" / v).touch()

    dataset("rehab26-viewangles", "video_id;exercise_id;person;repetition_number;first_frame;last_frame;correctness_score",
            ["ex1_A;1;A;1;8;20;1", "ex1_A;1;A;1;30;45;5"], [f"ex1/ex1_A_cam{c}.mp4" for c in (1, 2, 3)])
    dataset("rehab24-6", "video_id;repetition_number;exercise_id;person_id;first_frame;last_frame;correctness",
            ["PM_000;1;6;3;1;90;0"], ["Ex6/PM_000-Camera17-30fps.mp4", "Ex6/PM_000-Camera18-30fps-transposed.mp4"])

    r26, r24 = build_clips("rehab26", tmp_path), build_clips("rehab24", tmp_path)
    assert len(r26) == 6 and len(r24) == 2
    assert len({c["clip_id"] for c in r26}) == 6  # a repeated repetition number still gets its own clips
    assert [c["correct"] for c in r26] == [1, 1, 1, 0, 0, 0] and r24[0]["correct"] == 0
    assert r24[1]["video"] == "extracted/videos/Ex6/PM_000-Camera18-30fps-transposed.mp4" and r24[1]["cam"] == 18
    write_clips(r26 + r24, tmp_path / "clips.csv")
    assert pd.read_csv(tmp_path / "clips.csv").columns.tolist() == FIELDS
