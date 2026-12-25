"""Prediction-Enhanced Temporal Network."""
import torch

from .model import PETNet, make_window
from .cabr import CABR

__all__ = ["PETNet", "CABR", "make_window", "restore"]


def restore(module, path, labels):
    """Verify class ordering before loading a deployment state dictionary."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["labels"] != labels:
        raise ValueError("Checkpoint and manifest use different class orders.")
    module.load_state_dict(payload["state_dict"], strict=True)
    return module.eval()
