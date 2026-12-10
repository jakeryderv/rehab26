"""Error of a pose model against motion capture, one row per clip.

Three kinds of error are measured, because each answers a different question:

- 2D position: is the joint in the right place in the image? Reported as a share of the person's height.
- 3D position: is the body the right shape and pose? The model and the motion capture use different coordinate
  frames, so the model's pose is first fitted onto the reference. Two fits are used. `frame` fits every frame
  separately (the usual "Procrustes-aligned" error), which forgives any error a rotation or rescaling of that
  frame can absorb. `clip` fits one rotation, scale and offset for the whole repetition, so an error in how a
  limb moves in depth over the repetition is kept.
- Joint angle: is the elbow, shoulder, hip or knee bent the right amount? Needs no fitting.
"""
import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from rehab26.poses import ANGLES, JOINTS, Mocap, joint_angles, load_pose, read_clips


def _centre(p):
    return p - p.mean(axis=-2, keepdims=True)


def fit_similarity(src, ref):
    """Best rotation R and scale s so that s * src @ R.T is closest to ref. Both (N,3), already centred."""
    h = src.T @ ref
    u, sv, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    fix = np.diag([1.0, 1.0, d])
    r = vt.T @ fix @ u.T
    s = (sv * np.diag(fix)).sum() / (src ** 2).sum()
    return r, s


def align_frames(est, ref):
    """Fit each frame of est (T,J,3) onto ref separately. Returns the fitted est."""
    out = np.full_like(est, np.nan)
    for t in range(len(est)):
        if np.isnan(est[t]).any():
            continue
        e, g = _centre(est[t]), _centre(ref[t])
        r, s = fit_similarity(e, g)
        out[t] = s * e @ r.T + ref[t].mean(axis=0)
    return out


def align_clip(est, ref):
    """Fit est (T,J,3) onto ref with one rotation and scale for the whole clip, after centring each frame."""
    ok = ~np.isnan(est).any(axis=(1, 2))
    e, g = _centre(est), _centre(ref)
    out = np.full_like(est, np.nan)
    if ok.sum():
        r, s = fit_similarity(e[ok].reshape(-1, 3), g[ok].reshape(-1, 3))
        out[ok] = s * e[ok] @ r.T + ref[ok].mean(axis=1, keepdims=True)
    return out


def clip_errors(est, ref):
    """Errors for one clip. est and ref are dicts from rehab26.poses with the same frames.

    Returns a flat dict: the overall figures, then one figure per joint and per angle.
    """
    seen = ~np.isnan(est["xyz"]).any(axis=(1, 2))
    row = {"n_frames": len(seen), "missing": float(1 - seen.mean())}
    if not seen.any():
        return row
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        e2d = np.linalg.norm(est["xy"] - ref["xy"], axis=-1) / ref["height"] * 100      # % of body height
        e_frame = np.linalg.norm(align_frames(est["xyz"], ref["xyz"]) - ref["xyz"], axis=-1) * 1000   # mm
        e_clip = np.linalg.norm(align_clip(est["xyz"], ref["xyz"]) - ref["xyz"], axis=-1) * 1000
        row.update(e2d=np.nanmean(e2d), frame_mm=np.nanmean(e_frame), clip_mm=np.nanmean(e_clip))
        for j, name in enumerate(JOINTS):
            row[f"e2d:{name}"] = np.nanmean(e2d[:, j])
            row[f"frame_mm:{name}"] = np.nanmean(e_frame[:, j])
            row[f"clip_mm:{name}"] = np.nanmean(e_clip[:, j])
        a_est, a_ref = joint_angles(est["xyz"]), joint_angles(ref["xyz"])
        angle_abs = []
        for name in ANGLES:
            diff = a_est[name] - a_ref[name]
            row[f"angle:{name}"] = np.nanmean(np.abs(diff))
            row[f"bias:{name}"] = np.nanmean(diff)
            # Range of motion over the repetition: what a rule on "how far did the arm go" would read.
            row[f"rom_est:{name}"] = np.nanpercentile(a_est[name], 95) - np.nanpercentile(a_est[name], 5)
            row[f"rom_ref:{name}"] = np.nanpercentile(a_ref[name], 95) - np.nanpercentile(a_ref[name], 5)
            angle_abs.append(row[f"angle:{name}"])
        row["angle"] = float(np.mean(angle_abs))
    return row


def accuracy_table(poses_root, rehab24_root, sources=("mediapipe", "instanthmr"), cache=None):
    """One row per REHAB24-6 clip and pose model: the recording conditions and the errors from clip_errors.

    `rehab24_root` holds raw/Segmentation.csv and extracted/{2d_joints,3d_joints}. With `cache`, the table is
    read from that file if it exists and written there otherwise.
    """
    if cache is not None and Path(cache).exists():
        return pd.read_csv(cache)
    rehab24_root = Path(rehab24_root)
    with open(rehab24_root / "raw" / "Segmentation.csv", newline="") as f:
        seg = list(csv.DictReader(f, delimiter=";"))
    mocap = Mocap(rehab24_root / "extracted")
    # Camera 18 stands at a right angle to camera 17, so it sees the person from the complementary side.
    other_view = {"front": "profile", "half-profile": "half-profile", "profile": "front", "side": "front"}
    rows = []
    for clip in read_clips(poses_root, "rehab24"):
        s = seg[clip["row"]]
        view = s["cam17_orientation"].replace("side", "profile")
        meta = {k: clip[k] for k in ("clip_id", "video_id", "exercise_id", "person", "cam", "correct")}
        meta.update(view=view if clip["cam"] == 17 else other_view[view], lights_on=s["lights_on"] == "1",
                    mocap_erroneous=s["mocap_erroneous"] == "1",
                    extra_person=int(s[f"extra_person_in_cam{clip['cam']}"]), subtype=s["exercise_subtype"])
        for source in sources:
            est = load_pose(poses_root, clip, source)
            rows.append({**meta, "source": source, **clip_errors(est, mocap.load(clip, est["frames"]))})
    table = pd.DataFrame(rows)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache, index=False)
    return table


def by_person(table, by, value):
    """Mean and spread across people of each person's median `value`, for every level of `by` and pose model.

    People, not clips, are the unit: clips from one person are not independent, and there are only ten people.
    """
    keys = [by] if isinstance(by, str) else list(by)
    per = table.groupby(keys + ["source", "person"])[value].median()
    out = per.groupby(keys + ["source"]).agg(["mean", "std", "count"])
    return out.reset_index()
