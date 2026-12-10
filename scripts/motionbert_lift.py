"""Lift RTMPose 2D keypoints to 3D with MotionBERT.

Run this with the project environment after scripts/rtmpose_extract.py:

    uv run python scripts/motionbert_lift.py data/rtmpose/ex1 data/motionbert/ex1

The model source is expected at data/third_party/MotionBERT, with the checkpoint its in-the-wild script uses
(FT_MB_lite_MB_ft_h36m_global_lite) under checkpoint/pose3d/. Each repetition is lifted as one clip, following
that script: the 26 RTMPose keypoints are reduced to the 17-joint Human3.6M skeleton, scaled to [-1, 1] over
the clip, and the prediction is averaged with that of the mirrored clip. One .npz is written per input file:
frames and kp3d (frames, 17, 3), in the model's normalized units with x to the right, y down and z depth.
The skeleton has no feet. Existing files are skipped.
"""
import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
CLIP = 243                                   # the longest clip the model accepts
LEFT, RIGHT = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
# Human3.6M joints: 0 pelvis, 1-3 right hip/knee/ankle, 4-6 left hip/knee/ankle, 7 spine, 8 neck, 9 nose,
# 10 head, 11-13 left shoulder/elbow/wrist, 14-16 right shoulder/elbow/wrist


def halpe_to_h36m(x):
    y = np.zeros((len(x), 17, x.shape[-1]), np.float32)
    for h36m, halpe in enumerate([19, 12, 14, 16, 11, 13, 15, None, 18, 0, 17, 5, 7, 9, 6, 8, 10]):
        y[:, h36m] = (x[:, 18] + x[:, 19]) / 2 if halpe is None else x[:, halpe]
    return y


def scale_clip(motion):
    # Centre the clip's 2D points on their bounding square and scale them to [-1, 1].
    xy = motion[..., :2].reshape(-1, 2)
    lo, hi = xy.min(0), xy.max(0)
    scale = (hi - lo).max()
    out = motion.copy()
    out[..., :2] = ((motion[..., :2] - (lo + hi - scale) / 2) / scale - 0.5) * 2
    return np.clip(out, -1, 1)


def flip(data):
    out = data.clone()
    out[..., 0] *= -1
    out[..., LEFT + RIGHT, :] = out[..., RIGHT + LEFT, :]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=REPO / "data/third_party/MotionBERT")
    args = ap.parse_args()

    sys.path.insert(0, str(args.source))
    from lib.model.DSTformer import DSTformer
    model = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4,
                      norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), maxlen=CLIP, num_joints=17)
    ckpt = torch.load(args.source / "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin",
                      map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model_pos"].items()}, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.src.glob("rep*_cam*.npz"))
    todo = [f for f in files if not (args.out / f.name).exists()]
    print(f"{len(files)} clips, lifting {len(todo)}", flush=True)
    for f in todo:
        d = np.load(f)
        motion = scale_clip(halpe_to_h36m(np.concatenate([d["kp2d"], d["score"][..., None]], -1)))
        parts = []
        with torch.no_grad():
            for i in range(0, len(motion), CLIP):
                x = torch.from_numpy(motion[i:i + CLIP])[None].to(device)
                y = (model(x) + flip(model(flip(x)))) / 2
                parts.append(y[0].cpu().numpy())
        tmp = (args.out / f.name).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, frames=d["frames"], kp3d=np.concatenate(parts).astype(np.float32))
        tmp.rename(args.out / f.name)
    print("done", flush=True)


if __name__ == "__main__":
    main()
