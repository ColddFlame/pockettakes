"""Shared tensor conventions and conditioning layers for PocketTAKE."""

import math

import torch
from torch import nn

WIDTH = 512
HEADS = 8
PATCH = 4
FPS = 20
ROOT = 5
BODY = 30 * 6 + 4
LATENT = 196
HYBRID = PATCH * ROOT + LATENT
DYNAMIC_SCALE = (math.pi, 3.0, 3.0, 1.0)


def sinusoid(position, width, dtype):
    indices = torch.arange(0, width, 2, device=position.device, dtype=torch.float32)
    angles = position.float()[..., None] * torch.exp(indices * (-math.log(10000.0) / width))
    return torch.stack((angles.sin(), angles.cos()), -1).flatten(-2).to(dtype)


def root_dynamics(root, previous=None):
    """Convert (x, y, z, cos yaw, sin yaw) to (yaw rate, vx, vz, height)."""
    first = root[:, :1] if previous is None else previous[:, None]
    prev = torch.cat((first, root[:, :-1]), dim=1)
    angle = torch.atan2(root[..., 4], root[..., 3]) - torch.atan2(prev[..., 4], prev[..., 3])
    turn = torch.atan2(angle.sin(), angle.cos()) * FPS
    speed = (root[..., [0, 2]] - prev[..., [0, 2]]) * FPS
    return torch.cat((turn[..., None], speed, root[..., 1:2]), dim=-1)


def frame_mask(reference, frames, valid):
    """Each clip is a nonempty prefix of the padded frame sequence."""
    size = (reference.size(0), frames)
    if valid is None:
        return torch.ones(size, device=reference.device, dtype=torch.bool)
    if valid.shape != size or valid.dtype != torch.bool or valid.device != reference.device:
        raise ValueError(f"Expected a boolean valid mask of shape {size} on {reference.device}")
    if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Each valid mask must start with True and use right padding only")
    return valid


class LayerConditions(nn.Module):
    """A shared low-rank projection predicts scale and shift for each block."""

    def __init__(self, channels, layers):
        super().__init__()
        self.layers = layers
        self.net = nn.Sequential(nn.Linear(channels, 64), nn.SiLU(), nn.Linear(64, layers * 2 * WIDTH))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, condition):
        params = self.net(condition).unflatten(-1, (self.layers, 2 * WIDTH))
        scale, shift = params.chunk(2, -1)
        return 0.1 * scale.tanh(), 0.1 * shift

    @staticmethod
    def modulate(x, params, index):
        scale, shift = params
        return torch.addcmul(x, x, scale[..., index, :]) + shift[..., index, :]
