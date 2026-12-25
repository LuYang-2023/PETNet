"""Feature-step decoding, causal refinement and irreversible online suppression."""
import math

import numpy as np
import torch
from torch.utils.data import default_collate

from .model import ANCHORS, make_window


def decode(probabilities, offsets, labels, t, dt):
    """Decode all foreground hypotheses above the score threshold, before NMS."""
    if not np.isfinite(probabilities).all() or not np.isfinite(offsets).all():
        raise ValueError("Nonfinite detector output.")
    rows = []
    for i, width in enumerate(ANCHORS):
        end = t + width * offsets[i, 0]
        start = end - width * np.exp(offsets[i, 1])
        for label in np.flatnonzero(probabilities[i, :-1] > 0.1):
            segment = [float(x * (100 * dt) / 100) for x in (start, end)]
            if not all(map(math.isfinite, segment)) or segment[1] <= segment[0]:
                raise ValueError("Degenerate interval from detector.")
            rows.append(dict(segment=segment, score=float(probabilities[i, label]),
                             label=labels[label], frame=t, gentime=t * (100 * dt) / 100))
    return rows


@torch.no_grad()
def detect(model, features, labels, dt, batch_size=1):
    """Yield the current projection and coarse proposals in chronological order."""
    if model.training or batch_size < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Use eval mode and positive batch size and step duration.")
    device = next(model.parameters()).device
    for first in range(0, len(features), batch_size):
        times = range(first, min(first + batch_size, len(features)))
        inputs = default_collate([make_window(features, t) for t in times])
        inputs = {k: v.to(device) for k, v in inputs.items()}
        projected = model.core.project(inputs["current"][:, -1]).half()
        scores, offsets = model(inputs)
        probabilities = scores.softmax(-1).cpu().numpy()
        offsets = offsets.cpu().numpy()
        for i, t in enumerate(times):
            yield projected[i], decode(probabilities[i], offsets[i], labels, t, dt)


def refine(head, projected, rows, dt):
    """Only refine already ended proposals having observed samples on both sides."""
    if not rows:
        return []
    dev = projected.device
    frames = torch.tensor([r["frame"] for r in rows], device=dev)
    coarse = torch.tensor([[v / dt for v in r["segment"]] for r in rows],
                          dtype=torch.float32, device=dev)
    out = head(projected, coarse, frames)
    result = []
    for row, (a, b), usable in zip(rows, out["refined"].tolist(), out["has_context"].tolist()):
        start = max(0., a * dt)
        end = min(b * dt, row["gentime"], row["frame"] * dt)
        if (usable and row["frame"] > 0 and start < end
                and row["segment"][1] <= row["gentime"]):
            row = dict(row, segment=[start, end])
        result.append(row)
    return result


def duplicate(candidate, previous):
    # Keep the baseline's one-second floor for short intervals.
    s, e = candidate["segment"]
    for old in previous:
        if old["label"] == candidate["label"]:
            a, b = old["segment"]
            overlap = (min(b, e) - max(a, s)) / max(1., max(b, e) - min(a, s))
            if overlap > 0.3:
                return True
    return False


class OnlineNMS:
    """MATR-style same-step NMS, end gate and suppression against prior outputs."""
    def __init__(self):
        self._accepted = []
        self._last = -math.inf

    def step(self, rows, now):
        if not math.isfinite(now) or now <= self._last:
            raise ValueError("Use strictly increasing timestamps and a fresh state per video.")
        self._last = now
        kept, emitted = [], []
        for row in sorted(rows, key=lambda x: x["score"], reverse=True):
            if duplicate(row, kept):
                continue
            kept.append(row)
            if row["segment"][1] > now or duplicate(row, self._accepted):
                continue
            item = dict(label=row["label"], score=row["score"],
                        segment=list(row["segment"]), gentime=now)
            self._accepted.append(dict(item, segment=item["segment"].copy()))
            emitted.append(item)
        return emitted


@torch.inference_mode()
def stream(model, head, features, labels, dt):
    """Yield only newly submitted results at each step of one video."""
    if head.training:
        raise ValueError("Set CABR to eval mode before inference.")
    state = OnlineNMS()
    memory = next(model.parameters()).new_empty(len(features), model.core.decoder_token.size(-1))
    for t, (projection, coarse) in enumerate(detect(model, features, labels, dt)):
        memory[t].copy_(projection)
        rows = refine(head, memory[:t + 1], coarse, dt)
        yield state.step(rows, t * dt)
