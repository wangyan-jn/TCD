"""Read the paper's evaluation splits from prepared frames or local videos."""

import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np


ASSETS = Path(__file__).resolve().parent
INPUT_HELP = """Dataset directory contents (existing evaluation frames and split files also work):
  msrvtt      test_videodatainfo.json and videos/<id>.mp4
  activitynet activity_net.v1-3.min.json and TestVideoframes-30/<id>/*.jpg
              (the temporally cropped clips used in the paper)
  ssv2        test-answers.csv, labels.json and videos/<id>.webm
              (or the official 20bn-something-something-v2 video directory)
Reading MP4/WebM files requires opencv-python-headless==4.11.0.86."""

# Each archived split used its own line endings. Hash both supplied and
# regenerated metadata before accepting any labels for evaluation.
SPLITS = {
    "msrvtt": (
        ("test_list.txt", "\n", "e033df45731e025a1b7b4731ee3eddc400b6040c93fffd4ab3eb45a551f0526e"),
        ("id_test_msrvtt_labels.txt", "\r\n", "9f5a9b436cb65131683f8ebb8faaed6493447cf67c3474d178bf49f345b75b4d"),
    ),
    "activitynet": (
        ("activitynet_testlist.txt", "\n", "0372f46bedc1b98faac60ca1a9d51a5242833764f7a94da65e25b7266d0b7515"),
        ("activitynet_test_id_labels.txt", "\r\n", "45284fc7f3d006053074bfe675beac0885d361d862c0a505e354a916eb912d73"),
    ),
    "ssv2": (
        ("testlist.txt", "\r\n", "8b3f1e9ac1eea1a6b143ca32a0e20fffd121da2ec4d6abd8e293eed862837573"),
        ("testlabels.txt", "\n", "18f77b1fc7b2a4faff10e8e7d0f680bac029c9f509354c242aaecef86fa1f88a"),
    ),
}
FRAME_DIRS = {
    "msrvtt": "KF-TestVideoframes",
    "activitynet": "TestVideoframes-30",
    "ssv2": "testset",
}
EIGHT_OF_THIRTY = (0, 4, 8, 12, 16, 20, 24, 29)


def _official_labels(dataset, root, video_ids):
    if dataset == "msrvtt":
        with (root / "test_videodatainfo.json").open() as source:
            labels = {row["video_id"]: int(row["category"]) for row in json.load(source)["videos"]}
    elif dataset == "activitynet":
        classes = (ASSETS / "activitynet_classes.txt").read_text().splitlines()
        indices = {label: i for i, label in enumerate(classes)}
        with (root / "activity_net.v1-3.min.json").open() as source:
            rows = json.load(source)["database"]
        labels = {
            "v_" + key: indices[row["annotations"][0]["label"]]
            for key, row in rows.items() if row["subset"] == "validation" and row["annotations"]
        }
    else:
        with (root / "labels.json").open() as source:
            indices = json.load(source)
        with (root / "test-answers.csv").open(newline="") as source:
            labels = {key: int(indices[name]) for key, name in csv.reader(source, delimiter=";")}
    try:
        return [labels[key] for key in video_ids]
    except KeyError as exc:
        raise ValueError(f"Missing {dataset} test label for video {exc}") from exc


def _split_lines(root, spec, generate):
    name, separator, expected_hash = spec
    path = root / name
    if path.exists():
        data = path.read_bytes()
    else:
        data = (separator.join(map(str, generate())) + separator).encode("ascii")
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{name} differs from the paper's test protocol. Check the supplied annotations.")
    return data.decode("ascii").splitlines()


class _RawClip(NamedTuple):
    path: Path
    indices: tuple


def _prepared_frames(directory, numbers, positions):
    files = [name for name in os.listdir(directory) if not name.startswith(".")]
    files.sort(key=lambda name: int(re.search(r"\d+", name).group()))
    if numbers is not None:
        actual = [int(re.search(r"\d+", name).group()) for name in files]
        if actual != numbers.tolist():
            raise ValueError(f"{directory} has different frame numbers from the paper's evaluation.")
    elif len(files) < 30:
        raise ValueError(f"{directory} has {len(files)} frames. Expected 30 from the temporally cropped clip.")
    return [directory / files[i] for i in positions]


def load_inputs(dataset, root, track_cache):
    """Return ordered IDs, integer labels, eight-frame references and matching boxes."""
    with np.load(track_cache, allow_pickle=False) as archive:
        track_ids = archive["video_ids"].astype(str).tolist()
        boxes = archive["boxes"]
    id_spec, label_spec = SPLITS[dataset]
    ids = _split_lines(root, id_spec, lambda: track_ids)
    labels = _split_lines(root, label_spec, lambda: _official_labels(dataset, root, ids))
    tracks = 9 if dataset == "ssv2" else 4
    if track_ids != ids or boxes.shape != (len(ids), tracks, 8, 4):
        raise ValueError(f"Trajectory cache does not match the {dataset} test protocol.")

    frame_root = root / FRAME_DIRS[dataset]
    if not frame_root.is_dir() and dataset == "activitynet":
        raise FileNotFoundError(f"ActivityNet requires the paper's temporally cropped frames in {frame_root}.")
    prepared_ids = set(os.listdir(frame_root)) if frame_root.is_dir() else set()
    video_root = root / "videos"
    if dataset == "ssv2" and not video_root.is_dir():
        video_root = root / "20bn-something-something-v2"

    if dataset != "activitynet":
        with np.load(ASSETS / "frame_numbers.npz", allow_pickle=False) as archive:
            counts = archive[dataset + "_counts"]
            all_numbers = archive[dataset + "_numbers"]
        offsets = np.r_[0, counts.cumsum(dtype=np.int64)]
        if len(counts) != len(ids) or offsets[-1] != len(all_numbers):
            raise ValueError(f"Frame index does not match the {dataset} test protocol.")

    clips = []
    for i, video_id in enumerate(ids):
        positions = EIGHT_OF_THIRTY
        numbers = None
        if dataset != "activitynet":
            numbers = all_numbers[offsets[i]:offsets[i + 1]]
            if dataset == "ssv2":
                positions = np.linspace(0, len(numbers) - 1, 8).astype(np.int64)
        if video_id in prepared_ids:
            clips.append(_prepared_frames(frame_root / video_id, numbers, positions))
        elif dataset == "activitynet":
            raise FileNotFoundError(f"Missing temporally cropped frames for {video_id} in {frame_root}.")
        else:
            suffix = ".webm" if dataset == "ssv2" else ".mp4"
            path = video_root / (video_id + suffix)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path} and prepared frames for {video_id}.")
            # MSR-VTT frame numbers start at one. SSv2 starts at zero.
            base = 1 if dataset == "msrvtt" else 0
            clips.append(_RawClip(path, tuple(int(numbers[j]) - base for j in positions)))
    return ids, np.asarray(labels, dtype=np.int64), clips, boxes


def decode_frames(clip):
    """Yield the eight JPEG paths or equivalent in-memory JPEGs in temporal order."""
    if not isinstance(clip, _RawClip):
        yield from clip
        return
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install opencv-python-headless==4.11.0.86 to evaluate raw videos.") from exc
    capture = cv2.VideoCapture(str(clip.path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {clip.path}")
        previous = -1
        for index in clip.indices:
            if index != previous:
                for _ in range(index - previous):
                    if not capture.grab():
                        raise OSError(f"Cannot decode frame {index} of {clip.path}")
                ok, image = capture.retrieve()
                if not ok:
                    raise OSError(f"Cannot read frame {index} of {clip.path}")
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise OSError(f"Cannot encode frame {index} of {clip.path}")
                previous = index
            yield io.BytesIO(jpeg.tobytes())
    finally:
        capture.release()
