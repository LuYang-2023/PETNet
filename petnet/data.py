"""THUMOS'14 feature loading and targets for both stages of PETNet."""

from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import ANCHORS, make_window


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_records(manifest, feature_dir):
    """Open only the videos named in a single split manifest. Times are in seconds."""
    spec = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict) or not {"labels", "database"}.issubset(spec):
        raise ValueError("Expected a manifest containing labels and database")
    labels, database = spec["labels"], spec["database"]
    if (not isinstance(labels, list) or len(labels) != 20
            or not all(isinstance(x, str) and x.strip() for x in labels)
            or labels != sorted(set(labels))):
        raise ValueError("Expected 20 sorted, unique foreground labels")
    if not isinstance(database, dict) or not database:
        raise ValueError("Expected a nonempty database keyed by video ID")

    root = Path(feature_dir).resolve(strict=True)
    records = {}
    for name, video in database.items():
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid video ID: {name!r}")
        path = (root / f"{name}.npy").resolve()
        if path.parent != root:
            raise ValueError(f"Feature path escapes feature directory: {name}")
        if not isinstance(video, dict):
            raise ValueError(f"{name}: expected a video record")
        duration = video.get("duration")
        if not _number(duration) or duration <= 0:
            raise ValueError(f"{name}: expected a positive duration in seconds")
        annotations = video.get("annotations")
        if annotations is not None:
            if not isinstance(annotations, list):
                raise ValueError(f"{name}: expected an annotation list")
            for item in annotations:
                if not isinstance(item, dict) or item.get("label") not in labels:
                    raise ValueError(f"{name}: missing or unknown foreground class")
                segment = item.get("segment")
                if (not isinstance(segment, list) or len(segment) != 2
                        or not all(map(_number, segment))
                        or not 0 <= segment[0] < segment[1] <= duration):
                    raise ValueError(f"{name}: invalid segment {segment!r}")
        # Copy-on-write mapping lets PyTorch share the array without changing the file.
        x = np.load(path, mmap_mode="c", allow_pickle=False)
        if (not isinstance(x, np.ndarray) or x.dtype != np.float32
                or x.ndim != 2 or x.shape[1] != 4096 or not len(x)):
            raise ValueError(f"{path}: expected float32 features of shape [T, 4096], T > 0")
        records[name] = dict(features=torch.from_numpy(x), duration=float(duration),
                             annotations=annotations)
    return labels, records


def _timeline(record, classes):
    """Index annotated instances in time order, breaking ties by class index."""
    length = len(record["features"])
    scale = length / record["duration"]
    grid = np.full((length, len(classes)), -1, dtype=np.int32)
    boxes = []
    for idx, item in enumerate(record["annotations"]):
        start, end = (x * scale for x in item["segment"])
        label = classes[item["label"]]
        grid[int(start):int(end) + 1, label] = idx
        boxes.append((end, end - start, label))
    active = grid >= 0
    states = np.column_stack((active, ~active.any(axis=1))).astype(np.float32)
    offsets = np.concatenate(([0], active.sum(axis=1).cumsum()))
    return boxes, grid[active].tolist(), offsets, states


def _targets(t, boxes, ids, offsets, states):
    classes = np.zeros((len(ANCHORS), states.shape[1]), dtype=np.float32)
    regression = np.zeros((len(ANCHORS), 2), dtype=np.float32)
    regression[:, 1] = -1000.0  # Background anchors have no regression target.
    for i, width in enumerate(ANCHORS):
        left = t - width
        # The OAT assignment rule keeps all matching classes and regresses
        # the last match in order of first appearance within the anchor.
        visible = ids[offsets[max(0, left + 1)]:offsets[t + 1]]
        for idx in dict.fromkeys(visible):
            end, span, label = boxes[idx]
            start = end - span
            overlap = min(t, end) - max(left, start)
            envelope = max(t, end) - min(left, start)
            contained = ((i == 0 and left < start and end < t)
                         or (i == len(ANCHORS) - 1 and start < left and t < end))
            if contained or overlap >= 0.5 * max(1, envelope):
                classes[i, label] = 1
                regression[i] = (end - t) / width, math.log(max(1, span) / width)
    classes[:, -1] = ~classes[:, :-1].any(axis=1)
    tail = states[max(0, t - 15):t + 1]
    target = np.zeros((16, states.shape[1]), dtype=np.float32)
    target[-len(tail):] = tail
    valid = np.arange(16) >= 16 - len(tail)
    return tuple(map(torch.from_numpy, (classes, regression, target, valid)))


class TrainingWindows(Dataset):
    """One sample for every observed feature step, including the first 63 steps."""

    def __init__(self, labels, records):
        classes = {label: i for i, label in enumerate(labels)}
        self.videos = []
        self.starts = [0]
        for name, record in records.items():
            if record["annotations"] is None:
                raise ValueError(f"{name}: training requires annotations")
            features = record["features"]
            self.videos.append((features, _timeline(record, classes)))
            self.starts.append(self.starts[-1] + len(features))

    def __len__(self):
        return self.starts[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        video = bisect_right(self.starts, index) - 1
        t = index - self.starts[video]
        features, timeline = self.videos[video]
        return (make_window(features, t), *_targets(t, *timeline))


def match_candidates(rows, annotations, dt):
    """Build CABR targets in feature steps from pre-NMS predictions in seconds."""
    if not math.isfinite(dt) or dt <= 0 or annotations is None:
        raise ValueError("CABR training requires annotations and positive seconds per step")
    by_class = defaultdict(list)
    for item in annotations:
        by_class[item["label"]].append(item["segment"])

    coarse, targets, frames, positives = [], [], [], []
    for row in rows:
        start, end = row["segment"]
        now = row["frame"] * dt
        if end > now:
            continue
        best, target = 0.0, (start, end)
        for a, b in by_class[row["label"]]:
            if b > now:
                continue
            intersection = min(b, end) - max(a, start)
            if intersection <= 0:
                continue
            tiou = intersection / (max(b, end) - min(a, start))
            if tiou > best:
                best, target = tiou, (a, b)
        coarse.append((start, end))
        targets.append(target if best >= 0.30 else (start, end))
        frames.append(row["frame"])
        positives.append(best >= 0.30)

    def in_steps(pairs):
        values = np.asarray(pairs, dtype=np.float64).reshape(-1, 2) / dt
        return torch.from_numpy(values.astype(np.float32))

    return (in_steps(coarse), in_steps(targets), torch.tensor(frames, dtype=torch.long),
            torch.tensor(positives, dtype=torch.bool))
