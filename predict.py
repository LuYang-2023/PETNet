"""Run PETNet on one manifest of pre-extracted, ordered feature sequences."""
import argparse
import json
from pathlib import Path

from petnet import CABR, PETNet, restore
from petnet.data import load_records
from petnet.online import stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "features", "detector", "cabr", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", action="store_true", help="Run the PyTorch CPU path.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    device = "cpu" if args.reference else "cuda"
    labels, records = load_records(args.manifest, args.features)
    model = restore(PETNet(reference=args.reference), args.detector, labels).to(device)
    head = restore(CABR(), args.cabr, labels).to(device)
    results = {}
    for name, rec in records.items():
        x = rec["features"]
        steps = stream(model, head, x, labels, rec["duration"] / len(x))
        results[name] = [row for submitted in steps for row in submitted]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump({"version": "VERSION 1.3", "results": results, "external_data": {}},
                  f, allow_nan=False)


if __name__ == "__main__":
    main()
