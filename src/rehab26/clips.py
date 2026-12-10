"""One index of clips for both datasets. A clip is one labeled repetition seen by one camera.

Standard library only, so the pose-extraction script can import it from any environment.
"""
import csv
import os
from pathlib import Path

FPS = 30
EXERCISE_NAME = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups", 4: "Leg abduction", 5: "Leg lunge", 6: "Squat",
                 7: "Shoulder extension"}
FIELDS = ["dataset", "clip_id", "row", "video_id", "rep", "exercise_id", "person", "cam", "first_frame", "last_frame",
          "correct", "video"]

# Exercises with the same id are the same exercise in both datasets (1 arm abduction, 6 squat).
DATASETS = {
    "rehab26": dict(
        folder="rehab26-viewangles",
        cams={1: "{video_id}_cam1.mp4", 2: "{video_id}_cam2.mp4", 3: "{video_id}_cam3.mp4"},
        person="person",
        correct=lambda row: int(row["correctness_score"] == "1"),  # 1 correct, 5 incorrect
    ),
    "rehab24": dict(
        folder="rehab24-6",
        cams={17: "{video_id}-Camera17-30fps.mp4", 18: "{video_id}-Camera18-30fps-transposed.mp4"},
        person="person_id",
        correct=lambda row: int(row["correctness"] == "1"),  # 1 correct, 0 incorrect
    ),
}


def read_segmentation(dataset_root):
    """Rows of the dataset's Segmentation.csv as dicts of strings."""
    with open(Path(dataset_root) / "raw" / "Segmentation.csv", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def build_clips(dataset, data_root):
    """All clips of one dataset, in segmentation order, as dicts with the keys in FIELDS.

    `row` is the repetition's row number in Segmentation.csv, which identifies it; `rep` is the dataset's own
    repetition number, which REHAB26 reuses within a video. `video` is the video's path relative to the
    dataset folder. Frame numbers are inclusive and index the 30 fps video.
    """
    spec = DATASETS[dataset]
    root = Path(data_root) / spec["folder"]
    videos = {p.name: p.relative_to(root).as_posix() for p in root.rglob("*.mp4")}
    clips = []
    for i, row in enumerate(read_segmentation(root)):
        for cam, pattern in spec["cams"].items():
            name = pattern.format(video_id=row["video_id"])
            if name not in videos:
                raise FileNotFoundError(f"{name} not found under {root}")
            clips.append(dict(dataset=dataset, clip_id=f"r{i:04d}_c{cam}", row=i, video_id=row["video_id"],
                              rep=int(row["repetition_number"]), exercise_id=int(row["exercise_id"]),
                              person=row[spec["person"]], cam=cam, first_frame=int(row["first_frame"]),
                              last_frame=int(row["last_frame"]), correct=spec["correct"](row), video=videos[name]))
    return clips


def write_clips(clips, path):
    """Write the index in one step, so processes that start together never see or leave half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(clips)
    os.replace(tmp, path)
