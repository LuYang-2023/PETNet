"""PETNet for pre-extracted THUMOS'14 RGB and flow features."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import RecentEncoder


ANCHORS = (4, 8, 16, 32, 48, 64)
HISTORY, RECENT, PREFIX = 256, 64, 48
CLASSES = 21  # final channel is background
FEATURE_DIM = 4096


def make_window(features, t):
    """One zero-padded window ending at the inclusive, zero-based feature step t."""
    if features.ndim != 2 or not 0 <= t < len(features):
        raise ValueError("Expected a [T, D] sequence and an observed step t.")
    size = HISTORY + RECENT
    x = features[max(0, t + 1 - size):t + 1]
    pad = size - len(x)
    missing = torch.arange(size, device=x.device) < pad
    if pad:
        x = F.pad(x, (0, 0, pad, 0))
    return {"long": x[:HISTORY], "long_padding": missing[:HISTORY],
            "current": x[HISTORY:], "current_padding": missing[HISTORY:]}


def positions(start, stop, width):
    freq = torch.arange(0, width, 2) * (-math.log(10000.) / width)
    angles = torch.arange(start, stop)[:, None] * freq.exp()
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


def safe_padding(mask):
    """Avoid entirely masked attention rows. Their outputs are discarded."""
    valid_mask = mask.clone()
    valid_mask[:, 0] &= ~mask.all(dim=1)
    return valid_mask


class PositionEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("pos_embedding", positions(0, 400, dim)[:, None])
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        return self.dropout(x + self.pos_embedding[:x.size(1), 0])


class HistoryCompressor(nn.TransformerDecoder):
    def __init__(self, dim):
        block = nn.TransformerDecoderLayer(dim, 8, dim * 2, 0.3, "gelu", batch_first=True)
        super().__init__(block, 3, norm=nn.LayerNorm(dim))
        self.queries = nn.Parameter(torch.empty(16, dim))
        nn.init.normal_(self.queries, std=0.02)

    def forward(self, history, padding):
        queries = self.queries.expand(len(history), -1, -1)
        absent = padding.all(dim=1, keepdim=True).expand(-1, 16)
        summary = super().forward(
            queries, history, tgt_key_padding_mask=safe_padding(absent),
            memory_key_padding_mask=safe_padding(padding)
        )
        return summary.masked_fill(absent[..., None], 0), absent


class Detector(nn.Module):
    def __init__(self, dim, reference):
        super().__init__()
        self.feature_reduction_rgb = nn.Linear(FEATURE_DIM // 2, dim // 2)
        self.feature_reduction_flow = nn.Linear(FEATURE_DIM // 2, dim // 2)
        self.positional_encoding = PositionEncoding(dim)
        self.encoder = RecentEncoder(dim, reference)
        self.decoder_token = nn.Parameter(torch.zeros(len(ANCHORS), 1, dim))
        layer = nn.TransformerDecoderLayer(dim, 4, 2 * dim, 0.3, "gelu")
        self.decoder = nn.TransformerDecoder(layer, 5, norm=nn.LayerNorm(dim))
        self.register_buffer("long_positions", positions(-HISTORY, 0, dim))
        self.long_dropout = nn.Dropout(0.3)
        self.context_decoder = HistoryCompressor(dim)
        self.history_attention = nn.MultiheadAttention(dim, 4, dropout=0.3, batch_first=True)
        self.fusion_norm1 = nn.LayerNorm(dim)
        self.fusion_norm2 = nn.LayerNorm(dim)
        self.fusion_ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(),
                                        nn.Dropout(0.3), nn.Linear(2 * dim, dim))
        self.fusion_dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, CLASSES))
        self.regressor = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 2))

    def project(self, features):
        rgb, flow = features.chunk(2, dim=-1)
        return torch.cat([self.feature_reduction_rgb(rgb), self.feature_reduction_flow(flow)], -1)

    def encode(self, recent):
        return self.encoder(self.positional_encoding(self.project(recent)))

    def forward(self, batch):
        history = self.long_dropout(self.project(batch["long"]) + self.long_positions)
        mask = batch["long_padding"]
        summary, absent = self.context_decoder(history.masked_fill(mask[..., None], 0), mask)
        encoded = self.encode(batch["current"])
        tokens = self.decoder_token.expand(-1, len(encoded), -1)
        anchors = self.decoder(tokens, encoded.transpose(0, 1)).transpose(0, 1)
        delta, _ = self.history_attention(anchors, summary, summary,
                                           key_padding_mask=safe_padding(absent),
                                           need_weights=False)
        fused = self.fusion_norm1(anchors + self.fusion_dropout(delta))
        fused = self.fusion_norm2(fused + self.fusion_dropout(self.fusion_ffn(fused)))
        anchors = torch.where(absent[:, :1, None], anchors, fused)
        return self.classifier(anchors), self.regressor(anchors), summary, absent


class StatePredictor(nn.Module):
    """Predict steps 49 through 64 using history and a separately encoded prefix."""
    def __init__(self, dim):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(16, dim))
        self.sources = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.sources, std=0.02)
        self.register_buffer("target_positions", positions(PREFIX + 1, RECENT + 1, dim))
        layer = nn.TransformerDecoderLayer(dim, 8, 2 * dim, 0.1, "gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, 1, norm=nn.LayerNorm(dim))

    def forward(self, summary, absent, prefix, missing):
        memory = torch.cat([summary + self.sources[0], prefix + self.sources[1]], dim=1)
        mask = torch.cat([absent, missing], dim=1)
        query = (self.queries + self.target_positions).expand(len(memory), -1, -1)
        return self.decoder(query, memory.masked_fill(mask[..., None], 0),
                            memory_key_padding_mask=safe_padding(mask))


class PETNet(nn.Module):
    """The deployed detector excludes the entire training-only CSP branch."""
    def __init__(self, *, with_csp=False, reference=False, dim=1024):
        super().__init__()
        self.core = Detector(dim, reference)
        self.with_csp = with_csp
        if with_csp:
            self.aux_classifier = nn.Sequential(nn.Linear(dim, 256), nn.GELU(),
                                                nn.Linear(256, CLASSES))
            self.generator = StatePredictor(dim)

    def forward(self, batch, *, return_aux=False):
        scores, offsets, summary, absent = self.core(batch)
        if not return_aux:
            return scores, offsets
        if not self.with_csp:
            raise ValueError("Construct PETNet with with_csp=True for training.")
        # Keep auxiliary dropout independent of the next detector pass.
        devices = [scores.device.index] if scores.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            prefix = self.core.encode(batch["current"][:, :PREFIX])
            state = self.generator(summary, absent, prefix, batch["current_padding"][:, :PREFIX])
            return scores, offsets, self.aux_classifier(state)


def detector_loss(outputs, classes, boxes, states, valid, weight=0.20):
    """Normalized multi-label cross entropy, foreground L1 and masked CSP BCE."""
    scores, offsets, logits = outputs
    soft = classes / classes.sum(-1, keepdim=True).clamp_min(1)
    classification = -(scores.log_softmax(-1) * soft).sum(-1).mean()
    foreground = boxes[..., 1] >= -100
    regression = (offsets - boxes).abs().mean(-1)
    regression = (regression * foreground).sum() / foreground.sum().clamp_min(1)
    aux = F.binary_cross_entropy_with_logits(logits, states, reduction="none").mean(-1)
    return classification + regression + weight * (aux * valid).sum() / valid.sum().clamp_min(1)
