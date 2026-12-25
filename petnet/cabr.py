"""Causal asymmetric boundary refinement in feature-step coordinates."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CABR(nn.Module):
    """Predict start and end offsets from separate local neighborhoods."""

    def __init__(self, feature_dim=1024, sigma=0.15):
        super().__init__()
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        self.sigma = float(sigma)

        def encoder():
            return nn.Sequential(
                nn.Linear(feature_dim + 1, 128),
                nn.GELU(),
                nn.Linear(128, 128),
                nn.GELU(),
            )

        self.start_encoder = encoder()
        self.end_encoder = encoder()
        self.start_logits = nn.Linear(129, 17)
        self.end_logits = nn.Linear(129, 17)
        self.register_buffer("sample_offsets", torch.linspace(-1.0, 1.0, 9))
        self.register_buffer("offset_bins", torch.linspace(-1.0, 1.0, 17))

    def forward(self, features, coarse, frames):
        """Refine N intervals [N, 2] from one video's projected features [T, D].

        frames is a length-N integer tensor of zero-based generation steps.
        Each proposal may read features only up to its own generation step.
        """
        if features.ndim != 2 or len(features) == 0:
            raise ValueError("Expected nonempty features of shape [T, D]")
        if coarse.ndim != 2 or coarse.shape[1] != 2 or frames.shape != coarse.shape[:1]:
            raise ValueError("Expected coarse [N, 2] and frames [N]")
        if ((frames < 0) | (frames >= len(features))).any():
            raise ValueError("Generation step outside the video")

        duration = (coarse[:, 1] - coarse[:, 0]).clamp_min(1.0)
        radius = (0.25 * duration).clamp(2.0, 16.0)
        positions = coarse[..., None] + radius[:, None, None] * self.sample_offsets
        cutoff = frames[:, None, None]
        valid = (positions >= 0) & (positions <= cutoff) & (positions < len(features))
        # Bound the indices before gathering, including those that will be masked.
        indices = positions.round().long().clamp(0, len(features) - 1)
        sampled = features[torch.minimum(indices, cutoff)].masked_fill(~valid[..., None], 0)

        relative = self.sample_offsets.expand(len(coarse), -1)
        encoded = []
        for side, encoder in enumerate((self.start_encoder, self.end_encoder)):
            local = torch.cat((sampled[:, side], relative[..., None]), dim=-1)
            mask = valid[:, side, :, None]
            pooled = (encoder(local) * mask).sum(1) / mask.sum(1).clamp_min(1)
            encoded.append(torch.cat((pooled, torch.log1p(radius)[:, None]), dim=-1))

        logits = (self.start_logits(encoded[0]), self.end_logits(encoded[1]))
        probabilities = torch.stack([x.softmax(-1) for x in logits], dim=1)
        shifts = (probabilities * self.offset_bins).sum(-1)
        refined = coarse + shifts * radius[:, None]
        end = torch.minimum(refined[:, 1], frames.float()).clamp_min(0.0)
        start = torch.maximum(refined[:, 0], torch.zeros_like(end))
        start = torch.minimum(start, end - 0.01).clamp_min(0.0)
        return {
            "refined": torch.stack((start, end), dim=-1),
            "has_context": valid.any(-1).all(-1),
            "logits": logits,
            "radius": radius,
            "sample_valid": valid,
        }


def cabr_loss(output, coarse, target, positive, head):
    """Use Gaussian offset targets and tIoU for positives, uniform targets otherwise.

    coarse and target have shape [N, 2]. The boolean mask positive has shape [N].
    """
    logits = output["logits"]
    loss = output["refined"].sum() * 0.0
    if positive.any():
        truth = target[positive]
        radius = output["radius"][positive, None]
        offset = ((truth - coarse[positive]) / radius).clamp(-1.0, 1.0)
        distance = (head.offset_bins - offset[..., None]) / head.sigma
        labels = F.softmax(-0.5 * distance.square(), dim=-1)
        ce = sum(
            -(labels[:, side] * F.log_softmax(x[positive], dim=-1)).sum(-1).mean()
            for side, x in enumerate(logits)
        ) / 2
        predicted = output["refined"][positive]
        intersection = (
            torch.minimum(predicted[:, 1], truth[:, 1])
            - torch.maximum(predicted[:, 0], truth[:, 0])
        ).clamp_min(0)
        union = (
            (predicted[:, 1] - predicted[:, 0]).clamp_min(0)
            + (truth[:, 1] - truth[:, 0]).clamp_min(0)
            - intersection
        )
        loss = ce + (1.0 - intersection / union.clamp_min(1e-6)).mean()
    negative = ~positive
    if negative.any():
        neutral = sum(-F.log_softmax(x[negative], dim=-1).mean() for x in logits) / 2
        loss = loss + 0.5 * neutral
    return loss
