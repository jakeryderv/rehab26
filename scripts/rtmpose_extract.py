"""Run RTMPose (body with feet, 26 keypoints) on REHAB26 repetitions.

Run this with the pose environment, which holds rtmlib and onnxruntime:

    data/envs/pose/bin/python scripts/rtmpose_extract.py data/sam3d/ex1/jobs.csv data/rtmpose/ex1

The environment needs rtmlib and onnxruntime-gpu[cuda,cudnn]. On the CPU, run one process at a time.

jobs.csv has one row per repetition x camera: rep_id, video_id, exercise_id, cam, first_frame, last_frame.
One .npz is written per row (frames, kp2d, score, bbox). Every frame of the repetition is processed, so the
output can also feed a 2D-to-3D lifter. Existing files are skipped, so the run can be stopped and resumed.
The person box is the same one given to SAM 3D Body: the box around the repetition's MediaPipe 2D landmarks.
Use --shard i/n to split the jobs across n processes.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from sam3d_pilot import REPO, person_box, probe_size, read_frames

# RTMPose-m trained on Halpe26: the 17 COCO joints, then head, neck, hip centre, big toes, small toes, heels.
MODEL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
         "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip")
INPUT_SIZE = (192, 256)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: run the i-th of n interleaved slices of the jobs")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--data", type=Path, default=REPO / "data")
    args = ap.parse_args()

    from rtmlib import RTMPose
    if args.device == "cuda":
        import onnxruntime
        onnxruntime.preload_dlls()          # load the CUDA and cuDNN libraries installed with onnxruntime-gpu
    i, n = map(int, args.shard.split("/"))
    jobs = list(csv.DictReader(args.jobs.open()))[i::n]
    name = lambda j: args.out / f"rep{int(j['rep_id']):04d}_cam{j['cam']}.npz"
    todo = [j for j in jobs if not name(j).exists()]
    print(f"shard {args.shard}: {len(jobs)} jobs, running {len(todo)}", flush=True)
    if not todo:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    pose = RTMPose(MODEL, model_input_size=INPUT_SIZE, backend="onnxruntime", device=args.device)
    sizes, started, n_frames = {}, time.perf_counter(), 0
    for k, j in enumerate(todo):
        ex, vid, cam = j["exercise_id"], j["video_id"], j["cam"]
        first, last = int(j["first_frame"]), int(j["last_frame"])
        video = args.data / f"videos/ex{ex}/{vid}_cam{cam}.mp4"
        size = sizes.setdefault(video, probe_size(video))
        mp2d = np.load(args.data / f"mediapipe/ex{ex}/{vid}_cam{cam}_2d.npy", mmap_mode="r")[first:last + 1]
        box = person_box(np.asarray(mp2d), size)
        count = last - first + 1
        kp2d, score = [], []
        for frame in read_frames(video, first, count, size):
            k2, s = pose(frame[..., ::-1], bboxes=[box.tolist()])        # the model expects BGR
            kp2d.append(k2[0].astype(np.float32))
            score.append(s[0].astype(np.float32))
        n_frames += count
        tmp = name(j).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, frames=np.arange(first, last + 1), kp2d=np.stack(kp2d), score=np.stack(score), bbox=box)
        tmp.rename(name(j))
        if k % 50 == 0 or k == len(todo) - 1:
            elapsed = time.perf_counter() - started
            print(f"[{k + 1}/{len(todo)}] {vid} cam{cam} rep {j['rep_id']}: {elapsed / n_frames * 1000:.1f} ms/frame overall, "
                  f"eta {elapsed / (k + 1) * (len(todo) - k - 1) / 60:.0f} min", flush=True)
    print(f"done: {n_frames} frames in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
