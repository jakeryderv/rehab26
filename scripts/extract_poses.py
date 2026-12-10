"""Run one pose model over every labeled repetition of one dataset.

    python scripts/extract_poses.py rehab24 mediapipe  --data /workspace/datasets --out /workspace/poses
    python scripts/extract_poses.py rehab24 instanthmr --data /workspace/datasets --out /workspace/poses

Datasets: rehab24 (REHAB24-6), rehab26 (REHAB26-ViewAngles). Models: mediapipe, instanthmr. Each model runs in
its own environment (see scripts/pod_setup.sh); this script needs only numpy, ffmpeg on the path, and the
model's own package.

Output, under <out>/<dataset>/:
    clips.csv             one row per clip (a repetition seen by one camera); the same for every model
    <model>/<clip>.npz    the poses of one clip
    <model>/run.json      the settings of the run

Every clip is processed on its own, with the same frames for every model: frames first_frame, first_frame +
stride, ... up to last_frame. Existing files are skipped, so a run can be stopped and resumed, and split over
several processes with --shard.

Person box. InstantHMR needs a box around the person. It is the box around the MediaPipe landmarks of the same
clip over all its frames, so run mediapipe first. A clip where MediaPipe found nobody gets the whole frame.

mediapipe .npz: frames, image (T, 33, 4: x, y as fractions of the frame, z, visibility), world (T, 33, 4: x, y,
    z in metres from the hip midpoint, visibility), size (width, height). Undetected frames are NaN.
instanthmr .npz: frames, kp3d (T, 70, 3: body-centred, camera axes, metres), kp2d (T, 70, 2: pixels),
    mhr_params, shape_params, cam_trans, focal, bbox, box_from_mediapipe, size.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rehab26.clips import DATASETS, FPS, build_clips, write_clips  # noqa: E402

MEDIAPIPE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                       "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task")


# --- video -----------------------------------------------------------------------------------------------------

def probe_size(video):
    """(width, height) of the frames ffmpeg will output, which are rotated if the file carries a rotation."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json",
                          str(video)], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rotation = [d["rotation"] for d in s.get("side_data_list", []) if "rotation" in d]
    rotation = float(rotation[0]) if rotation else float(s.get("tags", {}).get("rotate", 0))
    return (h, w) if round(abs(rotation)) % 180 == 90 else (w, h)


def read_frames(video, first, count, size):
    """Yield up to `count` consecutive RGB frames starting at frame index `first` (frame-accurate seek).

    Stops early if the video ends first: a few REHAB24-6 labels run one frame past the end of the video.
    """
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-threads", os.environ.get("FFMPEG_THREADS", "0"), "-ss", f"{max(0.0, (first - 0.5) / FPS):.6f}", "-i", str(video),
           "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        for _ in range(count):
            buf = proc.stdout.read(w * h * 3)
            if len(buf) != w * h * 3:
                return
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def clip_frames(video, clip, size, stride):
    """Yield (frame index, RGB frame) for every stride-th frame of the clip."""
    first, count = clip["first_frame"], clip["last_frame"] - clip["first_frame"] + 1
    for offset, frame in enumerate(read_frames(video, first, count, size)):
        if offset % stride == 0:
            yield first + offset, frame


# --- models ----------------------------------------------------------------------------------------------------

class MediaPipePose:
    """MediaPipe Pose Landmarker in video mode, restarted for every clip so no tracking carries over."""

    def __init__(self, args):
        import mediapipe as mp
        self.mp = mp
        model = args.models / f"pose_landmarker_{args.variant}.task"
        if not model.exists():
            model.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL.format(variant=args.variant), model)
        base = mp.tasks.BaseOptions
        self.options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(model),
                              delegate=base.Delegate.GPU if args.mediapipe_gpu else base.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
        self.settings = dict(variant=args.variant, running_mode="video", num_poses=1, gpu=args.mediapipe_gpu,
                             version=mp.__version__)

    def run(self, frames, clip, size, out_dir):
        mp, index, image, world = self.mp, [], [], []
        with mp.tasks.vision.PoseLandmarker.create_from_options(self.options) as landmarker:
            for i, frame in frames:
                picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                result = landmarker.detect_for_video(picture, round((i - clip["first_frame"]) * 1000 / FPS))
                index.append(i)
                if result.pose_landmarks:
                    image.append([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]])
                    world.append([[p.x, p.y, p.z, p.visibility] for p in result.pose_world_landmarks[0]])
                else:
                    image.append(np.full((33, 4), np.nan))
                    world.append(np.full((33, 4), np.nan))
        return dict(frames=np.array(index), image=np.array(image, np.float32), world=np.array(world, np.float32),
                    size=np.array(size))


def mediapipe_box(path, size):
    """Tight box (x0, y0, x1, y1, pixels) around a clip's MediaPipe landmarks, or None if nobody was found."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run mediapipe on this dataset first")
    xy = np.load(path)["image"][:, :, :2] * size
    if not np.isfinite(xy).any():
        return None
    w, h = size
    x0, y0 = np.nanmin(xy[..., 0]), np.nanmin(xy[..., 1])
    x1, y1 = np.nanmax(xy[..., 0]), np.nanmax(xy[..., 1])
    return np.array([max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)], np.float32)


class InstantHMRPose:
    """InstantHMR on each frame on its own (no pose filter), with one person box per clip."""

    KEYS = dict(kp3d="joints_3d_local", kp2d="joints_2d", mhr_params="mhr_params", shape_params="shape_params",
                cam_trans="cam_trans")

    def __init__(self, args):
        sys.path.insert(0, str(args.instanthmr_source))
        import instanthmr
        self.hmr = instanthmr.InstantHMR(instanthmr.resolve_model(args.instanthmr_model, fit=args.fit), device="cuda")
        self.hmr.warmup()
        self.settings = dict(size=args.instanthmr_model, fit=args.fit, version=instanthmr.__version__,
                             box="mediapipe landmarks of the clip, no margin")

    def run(self, frames, clip, size, out_dir):
        box = mediapipe_box(out_dir.parent / "mediapipe" / f"{clip['clip_id']}.npz", size)
        found = box is not None
        if not found:
            box = np.array([0, 0, size[0] - 1, size[1] - 1], np.float32)
        index, out, focal, shapes = [], {key: [] for key in self.KEYS}, np.nan, {}
        for i, frame in frames:
            people = self.hmr.predict(frame, [box])
            index.append(i)
            for key, attr in self.KEYS.items():
                value = np.asarray(getattr(people[0], attr), np.float32) if people else None
                if value is not None:
                    shapes[key] = value.shape
                out[key].append(value)
            if people:
                focal = people[0].focal_length
        if not shapes:
            raise RuntimeError(f"InstantHMR returned nothing for clip {clip['clip_id']}")
        arrays = {key: np.stack([np.full(shapes[key], np.nan, np.float32) if v is None else v for v in values])
                  for key, values in out.items()}
        return dict(frames=np.array(index), bbox=box, box_from_mediapipe=np.array(found), focal=np.float32(focal),
                    size=np.array(size), **arrays)


MODELS = {"mediapipe": MediaPipePose, "instanthmr": InstantHMRPose}


# --- driver ----------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--data", type=Path, default=REPO / "data/datasets", help="folder holding the dataset folders")
    ap.add_argument("--out", type=Path, default=REPO / "data/poses")
    ap.add_argument("--stride", type=int, default=1, help="process every n-th frame of each clip")
    ap.add_argument("--shard", default="0/1", help="K/N: process only clips whose position modulo N is K")
    ap.add_argument("--limit", type=int, help="stop after this many clips (for a quick check)")
    ap.add_argument("--exercises", type=lambda s: {int(e) for e in s.split(",")}, help="e.g. 1,6; default all")
    ap.add_argument("--models", type=Path, default=REPO / "data/models", help="where model files are kept")
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"],
                    help="MediaPipe model size; full is the closest match to the poses shipped with REHAB26")
    ap.add_argument("--mediapipe-gpu", action="store_true", help="run MediaPipe on the GPU delegate")
    ap.add_argument("--instanthmr-source", type=Path, default=REPO / "data/third_party/InstantHMR")
    ap.add_argument("--instanthmr-model", default="medium")
    ap.add_argument("--fit", type=int, default=2, help="InstantHMR kinematic fit: 2 crops (its default), 1, or 0")
    args = ap.parse_args()

    root = args.data / DATASETS[args.dataset]["folder"]
    clips = build_clips(args.dataset, args.data)
    write_clips(clips, args.out / args.dataset / "clips.csv")
    out_dir = args.out / args.dataset / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    k, n = map(int, args.shard.split("/"))
    todo = [c for i, c in enumerate(clips) if i % n == k
            and (not args.exercises or c["exercise_id"] in args.exercises)
            and not (out_dir / f"{c['clip_id']}.npz").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{args.dataset} {args.model}: {len(clips)} clips, running {len(todo)} (shard {args.shard})", flush=True)
    if not todo:
        return

    model = MODELS[args.model](args)
    settings = dict(dataset=args.dataset, model=args.model, stride=args.stride, fps=FPS, **model.settings)
    run_file = out_dir / "run.json"
    if run_file.exists() and json.loads(run_file.read_text()) != settings:
        sys.exit(f"{run_file} records different settings; use another --out or remove {out_dir}")
    tmp = run_file.with_suffix(f".{os.getpid()}.tmp")  # written whole, so shards starting together never read half
    tmp.write_text(json.dumps(settings, indent=1))
    os.replace(tmp, run_file)

    sizes, started, n_frames = {}, time.perf_counter(), 0
    for done, clip in enumerate(todo, 1):
        video = root / clip["video"]
        size = sizes.setdefault(video, probe_size(video))
        result = model.run(clip_frames(video, clip, size, args.stride), clip, size, out_dir)
        n_frames += len(result["frames"])
        expected = len(range(clip["first_frame"], clip["last_frame"] + 1, args.stride))
        if len(result["frames"]) != expected:
            if expected - len(result["frames"]) > 3 or not len(result["frames"]):
                sys.exit(f"{clip['clip_id']}: read {len(result['frames'])} of {expected} frames from {video}")
            print(f"{clip['clip_id']}: video ends {expected - len(result['frames'])} frame(s) early", flush=True)
        tmp = out_dir / f"{clip['clip_id']}.tmp.npz"
        np.savez_compressed(tmp, **result)
        tmp.rename(out_dir / f"{clip['clip_id']}.npz")
        if done % 50 == 1 or done == len(todo):
            elapsed = time.perf_counter() - started
            print(f"[{done}/{len(todo)}] {clip['clip_id']} {clip['video_id']}: {elapsed / n_frames * 1000:.1f} ms/frame, "
                  f"eta {elapsed / done * (len(todo) - done) / 60:.0f} min", flush=True)
    print(f"done: {n_frames} frames in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
