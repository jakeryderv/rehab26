"""Read poses from any source into one 12-joint layout.

Sources are the two pose models (files written by scripts/extract_poses.py) and, for REHAB24-6, the motion
capture that ships with the dataset. Every source is reduced to the joints all three have.
"""
import csv
from pathlib import Path

import numpy as np

JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
J = {name: i for i, name in enumerate(JOINTS)}

# Index of each of the 12 joints in the source's own layout.
LAYOUT = {
    "mediapipe": [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],      # of 33 landmarks
    "instanthmr": [5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14],          # of 70 MHR keypoints
    "mocap": [7, 12, 8, 13, 9, 14, 16, 21, 17, 22, 18, 23],             # of 26 REHAB24-6 joints
}
SOURCE_LABEL = {"mediapipe": "MediaPipe Pose", "instanthmr": "InstantHMR", "mocap": "Motion capture"}

# Angle name -> (a, b, c): the angle at joint b between the segments b->a and b->c.
ANGLES = {
    f"{side}_{name}": tuple(J[f"{side}_{part}"] for part in parts)
    for name, parts in {"elbow": ("shoulder", "elbow", "wrist"), "shoulder": ("elbow", "shoulder", "hip"),
                        "hip": ("shoulder", "hip", "knee"), "knee": ("hip", "knee", "ankle")}.items()
    for side in ("l", "r")
}


def read_clips(poses_root, dataset):
    """The clip index written next to the pose files, with numeric fields converted."""
    with open(Path(poses_root) / dataset / "clips.csv", newline="") as f:
        clips = list(csv.DictReader(f))
    for c in clips:
        for k in ("row", "rep", "exercise_id", "cam", "first_frame", "last_frame"):
            c[k] = int(c[k])
        c["correct"] = c["correct"] in ("1", "True", "true")
    return clips


def load_pose(poses_root, clip, source):
    """One clip from a pose model: frames (T,), xyz (T,12,3) in metres, xy (T,12,2) in pixels.

    Frames where the model found nobody are NaN. xyz is in the model's own frame: hip-centred for MediaPipe,
    camera-centred for InstantHMR.
    """
    d = np.load(Path(poses_root) / clip["dataset"] / source / f"{clip['clip_id']}.npz")
    idx = LAYOUT[source]
    if source == "mediapipe":
        xyz = d["world"][:, idx, :3]
        xy = d["image"][:, idx, :2] * d["size"]
    else:
        xyz, xy = d["kp3d"][:, idx], d["kp2d"][:, idx]
    return {"frames": d["frames"], "xyz": xyz.astype(np.float64), "xy": xy.astype(np.float64)}


class Mocap:
    """REHAB24-6 motion capture at 30 frames a second, cached per recording."""

    def __init__(self, extracted_root):
        self.root = Path(extracted_root)
        self._cache = {}

    def _array(self, kind, exercise_id, name):
        key = (kind, exercise_id, name)
        if key not in self._cache:
            self._cache[key] = np.load(self.root / kind / f"Ex{exercise_id}" / name)
        return self._cache[key]

    def load(self, clip, frames=None):
        """Same fields as load_pose. xyz is in the room's frame (y up); xy is projected into the clip's camera.

        The last label of a few recordings runs past the video, so `frames` should be the frames a pose model
        actually read. Also returns `height`: the person's median vertical extent in the image, in pixels.
        """
        if frames is None:
            frames = np.arange(clip["first_frame"], clip["last_frame"] + 1)
        xyz_all = self._array("3d_joints", clip["exercise_id"], f"{clip['video_id']}-30fps.npy")
        xy_all = self._array("2d_joints", clip["exercise_id"], f"{clip['video_id']}-c{clip['cam']}-30fps.npy")
        frames = frames[frames < len(xyz_all)]
        idx = LAYOUT["mocap"]
        xy_full = xy_all[frames]
        height = float(np.median(np.ptp(xy_full[..., 1], axis=1)))
        return {"frames": frames, "xyz": xyz_all[frames][:, idx, :3], "xy": xy_full[:, idx], "height": height}


# InstantHMR keypoint for each of MediaPipe's 33 landmarks. Face and finger points borrow the nearest keypoint.
_MP_FROM_MHR = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 4, 9: 0, 10: 0, 11: 5, 12: 6, 13: 7, 14: 8,
                15: 62, 16: 41, 17: 58, 18: 37, 19: 46, 20: 25, 21: 42, 22: 21, 23: 9, 24: 10, 25: 11, 26: 12,
                27: 13, 28: 14, 29: 17, 30: 20, 31: 15, 32: 18}
MHR_AS_MEDIAPIPE = [_MP_FROM_MHR[i] for i in range(33)]


def load_pose33(poses_root, clip, source):
    """One clip in MediaPipe's 33-landmark layout, which also has the head, heels and toes.

    Returns xy (T,33,2) in pixels and xyz (T,33,3) in the camera's axes: x across the image, y down, z away.
    """
    d = np.load(Path(poses_root) / clip["dataset"] / source / f"{clip['clip_id']}.npz")
    if source == "mediapipe":
        return {"xy": d["image"][:, :, :2] * d["size"], "xyz": d["world"][:, :, :3].astype(np.float64)}
    return {"xy": d["kp2d"][:, MHR_AS_MEDIAPIPE].astype(np.float64),
            "xyz": d["kp3d"][:, MHR_AS_MEDIAPIPE].astype(np.float64)}


def joint_angles(xyz):
    """(T,12,3) -> dict of angle name -> (T,) degrees. Angles do not depend on the coordinate frame."""
    out = {}
    for name, (a, b, c) in ANGLES.items():
        u, v = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b]
        cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
        out[name] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return out
