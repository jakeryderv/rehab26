"""Run InstantHMR on REHAB26 repetitions.

Run this with the InstantHMR environment (numpy, opencv, huggingface_hub, onnxruntime-gpu[cuda,cudnn]); the
model source is expected at data/third_party/InstantHMR and the weights download on first use:

    data/envs/instanthmr/bin/python scripts/instanthmr_extract.py data/sam3d/ex1/jobs.csv data/instanthmr/ex1

jobs.csv has one row per repetition x camera: rep_id, video_id, exercise_id, cam, first_frame, last_frame.
One .npz is written per row: frames, kp3d (body-centred, camera axes, metres), kp2d (pixels), the body model's
pose and shape parameters, the camera translation, the focal length assumed, and the person box. The 70
keypoints are in the same order as SAM 3D Body's. Every frame of the repetition is processed, each on its own
(no pose filter). Existing files are skipped, so the run can be stopped and resumed.

The person box is the box around the repetition's MediaPipe 2D landmarks with no margin, since the model
expects a tight box and enlarges it itself.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from sam3d_pilot import REPO, person_box, probe_size, read_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--fit", type=int, default=2, help="kinematic fit on 2 crops (the model's default), 1 crop, or 0")
    ap.add_argument("--margin", type=float, default=0.0, help="margin added to the person box")
    ap.add_argument("--source", type=Path, default=REPO / "data/third_party/InstantHMR")
    ap.add_argument("--data", type=Path, default=REPO / "data")
    args = ap.parse_args()

    sys.path.insert(0, str(args.source))
    from instanthmr import InstantHMR, resolve_model

    jobs = list(csv.DictReader(args.jobs.open()))
    name = lambda j: args.out / f"rep{int(j['rep_id']):04d}_cam{j['cam']}.npz"
    todo = [j for j in jobs if not name(j).exists()]
    print(f"{len(jobs)} jobs, running {len(todo)}", flush=True)
    if not todo:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    hmr = InstantHMR(resolve_model(args.model, fit=args.fit), device="cuda")
    hmr.warmup()
    sizes, started, n_frames = {}, time.perf_counter(), 0
    for k, j in enumerate(todo):
        ex, vid, cam = j["exercise_id"], j["video_id"], j["cam"]
        first, last = int(j["first_frame"]), int(j["last_frame"])
        video = args.data / f"videos/ex{ex}/{vid}_cam{cam}.mp4"
        size = sizes.setdefault(video, probe_size(video))
        mp2d = np.load(args.data / f"mediapipe/ex{ex}/{vid}_cam{cam}_2d.npy", mmap_mode="r")[first:last + 1]
        box = person_box(np.asarray(mp2d), size, args.margin)
        count = last - first + 1
        out = {key: [] for key in ("kp3d", "kp2d", "mhr_params", "shape_params", "cam_trans")}
        for frame in read_frames(video, first, count, size):
            p = hmr.predict(frame, [box])[0]
            out["kp3d"].append(p.joints_3d_local)
            out["kp2d"].append(p.joints_2d)
            out["mhr_params"].append(p.mhr_params)
            out["shape_params"].append(p.shape_params)
            out["cam_trans"].append(p.cam_trans)
            focal = p.focal_length
        n_frames += count
        tmp = name(j).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, frames=np.arange(first, last + 1), bbox=box, focal=np.float32(focal),
                            **{key: np.stack(v).astype(np.float32) for key, v in out.items()})
        tmp.rename(name(j))
        if k % 50 == 0 or k == len(todo) - 1:
            elapsed = time.perf_counter() - started
            print(f"[{k + 1}/{len(todo)}] {vid} cam{cam} rep {j['rep_id']}: {elapsed / n_frames * 1000:.1f} ms/frame overall, "
                  f"eta {elapsed / (k + 1) * (len(todo) - k - 1) / 60:.0f} min", flush=True)
    print(f"done: {n_frames} frames in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
