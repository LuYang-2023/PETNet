"""Fixed-duration, two-stage PETNet training on a train-only feature manifest."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from petnet import CABR, PETNet, restore
from petnet.cabr import cabr_loss
from petnet.data import TrainingWindows, load_records, match_candidates
from petnet.model import detector_loss
from petnet.online import detect


def train_detector(labels, records, epochs, device):
    model = PETNet(with_csp=True).to(device).train()
    dataset = TrainingWindows(labels, records)
    groups = [
        {"params": [p for p in model.parameters()
                    if bool(getattr(p, "_no_weight_decay", False)) == skip],
         "weight_decay": 0.0 if skip else 1e-4}
        for skip in (False, True)
    ]
    opt = torch.optim.Adam(groups, lr=1e-4)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.1)
    for epoch in range(epochs):
        rng = torch.Generator().manual_seed(52 + epoch)
        order = torch.randperm(len(dataset), generator=rng).tolist()
        batches = DataLoader(dataset, sampler=order, batch_size=32, pin_memory=True)
        opt.zero_grad(set_to_none=True)
        seen = 0
        total = 0.
        for inputs, *targets in batches:
            size = len(targets[0])
            # Accumulate groups of 128, including the final partial group.
            if seen % 128 == 0:
                group_size = min(128, len(dataset) - seen)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(inputs, return_aux=True)
            loss = detector_loss(outputs, *(v.to(device) for v in targets))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite detector loss.")
            (loss * (size / group_size)).backward()
            seen += size
            total += loss.item() * size
            if seen % 128 == 0 or seen == len(dataset):
                opt.step()
                opt.zero_grad(set_to_none=True)
        schedule.step()
        print(f"Detector epoch {epoch + 1} | loss {total / seen:.5f}", flush=True)
    # The deployment checkpoint deliberately omits the training-only CSP branch.
    return {k: v.cpu() for k, v in model.state_dict().items() if k.startswith("core.")}


@torch.no_grad()
def cache_candidates(detector, records, labels, scratch):
    count = 0
    for i, name in enumerate(sorted(records)):
        rec = records[name]
        x = rec["features"]
        dt = rec["duration"] / len(x)
        projections, proposals = [], []
        for vector, rows in detect(detector, x, labels, dt, batch_size=32):
            projections.append(vector)
            proposals.extend(rows)
        targets = match_candidates(proposals, rec["annotations"], dt)
        count += len(targets[0])
        torch.save((torch.stack(projections).cpu(), *targets), scratch / f"{i}.pt")
    if not count:
        raise ValueError("The detector produced no eligible training proposals.")


def train_cabr(labels, records, epochs, device, checkpoint, scratch):
    detector = restore(PETNet(), checkpoint, labels).to(device).requires_grad_(False)
    cache_candidates(detector, records, labels, scratch)
    del detector
    torch.manual_seed(52)
    head = CABR().to(device).train()
    opt = torch.optim.Adam(head.parameters(), lr=3e-4, weight_decay=1e-4)
    for epoch in range(epochs):
        total, seen = 0., 0
        for i in np.random.default_rng(52 + epoch).permutation(len(records)):
            saved = torch.load(scratch / f"{i}.pt", weights_only=True, map_location=device)
            features, boxes, truth, frames, positive = saved
            if not len(boxes):
                continue
            features = features.float()
            rng = torch.Generator().manual_seed(53 + epoch + int(i))
            for indices in torch.randperm(len(boxes), generator=rng).split(128):
                idx = indices.to(device)
                opt.zero_grad(set_to_none=True)
                output = head(features, boxes[idx], frames[idx])
                loss = cabr_loss(output, boxes[idx], truth[idx], positive[idx], head)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite CABR loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += loss.item() * len(idx)
                seen += len(idx)
        print(f"CABR epoch {epoch + 1} | loss {total / seen:.5f}", flush=True)
    return head.cpu().state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["detector", "cabr"])
    for name in ("manifest", "features", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--detector", type=Path, help="Frozen weights required for CABR.")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive epoch count and a new output path.")
    if (args.stage == "cabr") != (args.detector is not None):
        parser.error("Pass --detector only for CABR training.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA and the native Mamba-2 dependencies.")
    torch.manual_seed(52)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    labels, records = load_records(args.manifest, args.features)
    if any(rec["annotations"] is None for rec in records.values()):
        parser.error("All training videos require annotations.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "detector":
        weights = train_detector(labels, records, args.epochs, "cuda")
    else:
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            weights = train_cabr(labels, records, args.epochs, "cuda", args.detector, Path(tmp))
    with args.output.open("xb") as f:
        torch.save({"labels": labels, "state_dict": weights}, f)


if __name__ == "__main__":
    main()
