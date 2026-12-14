"""High-frequency paths in the four-frame motion codec."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import BODY, FPS, LATENT, PATCH, WIDTH


def _residual_head(channels, outputs):
    layer = nn.Linear(channels, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _phase(reference):
    return torch.eye(PATCH, device=reference.device, dtype=reference.dtype).repeat(
        reference.size(1), 1
    )[None].expand(reference.size(0), -1, -1)


def hold_last(x, valid):
    """Extend the last valid sample so padding cannot create a velocity spike."""
    i = torch.arange(x.size(1), device=x.device)
    i = torch.minimum(i[None], valid.sum(1, keepdim=True) - 1)
    return x.gather(1, i[..., None].expand_as(x))


class MotionBandAdapter(nn.Module):
    """Three non-DC cosine bands plus mean velocity and acceleration."""

    def __init__(self):
        super().__init__()
        n = torch.arange(PATCH, dtype=torch.float32)
        k = torch.arange(1, PATCH, dtype=torch.float32)
        basis = math.sqrt(0.5) * torch.cos(math.pi / PATCH * (n[:, None] + 0.5) * k[None])
        self.register_buffer("basis", basis, persistent=False)
        self.norm = nn.LayerNorm(5 * BODY)
        self.input = nn.Linear(5 * BODY, 256)
        self.output = _residual_head(256, WIDTH)

    def forward(self, body, valid):
        held = hold_last(body, valid)
        delta = torch.diff(held, dim=1, prepend=held[:, :1]) * valid[..., None]
        accel = torch.diff(delta, dim=1, prepend=torch.zeros_like(delta[:, :1])) * valid[..., None]
        patches = held.unflatten(1, (-1, PATCH))
        high = torch.einsum("btfd,fk->btkd", patches, self.basis.to(body.dtype)).flatten(-2)
        velocity = delta.unflatten(1, (-1, PATCH)).mean(2)
        acceleration = accel.unflatten(1, (-1, PATCH)).mean(2)
        features = torch.cat((high, velocity, acceleration), -1)
        return self.output(F.silu(self.input(self.norm(features)))) * valid.unflatten(1, (-1, PATCH)).any(-1, keepdim=True)


class FrameRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(WIDTH + LATENT + 8, 128), nn.SiLU())
        self.temporal = nn.Conv1d(128, 128, 5, groups=128)
        self.output = _residual_head(128, BODY)

    def forward(self, hidden, z, dynamics, valid):
        parts = (hidden.repeat_interleave(PATCH, 1), z.repeat_interleave(PATCH, 1), dynamics, _phase(z))
        x = self.input(torch.cat(parts, -1)) * valid[..., None]
        conv = self.temporal(F.pad(x.transpose(1, 2), (4, 0))).transpose(1, 2)
        return self.output(F.silu(x + conv)) * valid[..., None]


class FastMotionDetail(nn.Module):
    """Causal, dilated temporal filters and a gated rotation vector per joint."""

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(WIDTH + 2 * LATENT + 12, 256)
        self.filters = nn.ModuleList(nn.Conv1d(256, 256, 3, dilation=d, groups=256) for d in (1, 2, 4))
        self.mix = nn.Linear(3 * 256, 256)
        self.gates = nn.Linear(256, 30)
        self.output = _residual_head(256, 90)

    def forward(self, hidden, z, dynamics, contacts, valid):
        dz = torch.diff(z, dim=1, prepend=z[:, :1]) * (FPS / PATCH)
        features = torch.cat((
            hidden.repeat_interleave(PATCH, 1), z.repeat_interleave(PATCH, 1),
            dz.tanh().repeat_interleave(PATCH, 1), dynamics, contacts, _phase(z),
        ), -1)
        x = F.silu(self.input(features)) * valid[..., None]
        scales = [conv(F.pad(x.transpose(1, 2), (2 * conv.dilation[0], 0))) for conv in self.filters]
        detail = F.silu(x + self.mix(torch.cat(scales, 1).transpose(1, 2)))
        gates = self.gates(detail).sigmoid()
        delta = math.radians(15) / math.sqrt(3) * self.output(detail).tanh().unflatten(-1, (30, 3))
        return delta * gates[..., None] * valid[..., None, None], gates


def refine_rotations(raw, delta):
    """Orthonormalize the 6D columns and compose a local Rodrigues correction."""
    first, second = raw.unflatten(-1, (30, 6)).chunk(2, -1)
    first = F.normalize(first, dim=-1, eps=1e-8)
    second = second - (first * second).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1, eps=1e-8)
    base = torch.stack((first, second, torch.cross(first, second, dim=-1)), -1)

    x, y, z = delta.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    angle = delta.norm(dim=-1, keepdim=True)[..., None]
    a = torch.sinc(angle / math.pi)
    b = 0.5 * torch.sinc(angle / (2 * math.pi)).square()
    eye = torch.eye(3, device=delta.device, dtype=delta.dtype)
    matrix = base @ (eye + a * skew + b * (skew @ skew))
    return torch.cat((matrix[..., 0], matrix[..., 1]), -1).flatten(-2)
