"""Three Mamba-2 blocks. The recurrent state is local to each observed window."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class ReferenceMixer(nn.Module):
    """Small PyTorch reference for checking Mamba-2 weights without CUDA kernels.

    The one-group SSD recurrence is expanded into a lower triangular time matrix.
    This implementation trades memory for portability on short test sequences.
    """

    def __init__(self, dim):
        super().__init__()
        self.width = 2 * dim
        heads = self.width // 64
        channels = self.width + 2 * 128
        self.in_proj = nn.Linear(dim, self.width + channels + heads, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, 4, padding=3, groups=channels)
        step = torch.empty(heads).uniform_(0.001, 0.1)
        self.dt_bias = nn.Parameter(torch.expm1(step).log())
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.width))
        for param in (self.A_log, self.D, self.dt_bias):
            param._no_weight_decay = True
        self.norm = nn.RMSNorm(self.width, eps=1e-5)
        self.out_proj = nn.Linear(self.width, dim, bias=False)

    def forward(self, sequence):
        length = sequence.size(1)
        gate, signal, delta = self.in_proj(sequence).split(
            [self.width, self.width + 256, self.width // 64], dim=-1
        )
        signal = self.conv1d(signal.transpose(1, 2))[..., :length].transpose(1, 2)
        x, write, read = F.silu(signal).split([self.width, 128, 128], dim=-1)
        dt = F.softplus(delta + self.dt_bias).transpose(1, 2)
        decay = (-self.A_log.exp()[:, None] * dt).cumsum(-1)
        log_weights = decay.unsqueeze(-1) - decay.unsqueeze(-2)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        weights = log_weights.masked_fill(future, -torch.inf).exp()
        weights = weights * (read @ write.transpose(-1, -2))[:, None]
        values = x.unflatten(-1, (-1, 64)).transpose(1, 2)
        state = (weights @ (values * dt[..., None])).transpose(1, 2).flatten(2)
        return self.out_proj(self.norm((state + self.D * x) * F.silu(gate)))


class Layer(nn.Module):
    def __init__(self, dim, index, reference):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        if reference:
            self.mixer = ReferenceMixer(dim)
        else:
            try:
                from mamba_ssm.modules.mamba2 import Mamba2
            except ImportError as exc:
                raise ImportError("Install the CUDA dependencies in requirements.txt "
                                  "or explicitly select the PyTorch reference.") from exc
            self.mixer = Mamba2(
                d_model=dim, d_state=128, d_conv=4, expand=2, headdim=64,
                ngroups=1, chunk_size=64, D_has_hdim=True,
                use_mem_eff_path=True, layer_idx=index,
            )

    def forward(self, x):
        return self.mixer(self.norm(x))


class RecentEncoder(nn.Module):
    def __init__(self, dim, reference):
        super().__init__()
        self.layers = nn.ModuleList(Layer(dim, i, reference) for i in range(3))
        self.dropout = nn.Dropout(0.3)
        self.final_norm = nn.LayerNorm(dim)
        if not reference:
            from mamba_ssm.models.mixer_seq_simple import _init_weights
            self.apply(partial(_init_weights, n_layer=3, n_residuals_per_layer=1,
                               rescale_prenorm_residual=True))

    def forward(self, x):
        for layer in self.layers:
            x = x + self.dropout(layer(x.contiguous()).float())
        return self.final_norm(x)
