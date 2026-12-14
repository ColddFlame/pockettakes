"""Causal four-frame codec. The explicit pelvis channels bypass quantization."""

import math
from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F

from .detail import FastMotionDetail, FrameRefiner, MotionBandAdapter, hold_last, refine_rotations
from .layers import (
    BODY, DYNAMIC_SCALE, HEADS, LATENT, PATCH, ROOT, WIDTH,
    LayerConditions, frame_mask, root_dynamics, sinusoid,
)


class CausalBlock(nn.Module):
    """Windowed attention over patches. Only the extra refinement blocks use RoPE."""

    def __init__(self, refinement=False):
        super().__init__()
        self.window = 96 if refinement else 64
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        if refinement:
            self.residual_scale = nn.Parameter(torch.zeros(2))
            head_dim = WIDTH // HEADS
            idx = torch.arange(0, head_dim, 2, dtype=torch.float32)
            self.register_buffer("frequency", torch.exp(idx * (-math.log(10000.0) / head_dim)), persistent=False)

    def _rotate(self, x, positions):
        phase = positions.float()[:, None] * self.frequency
        even, odd = x[..., ::2], x[..., 1::2]
        pair = (even * phase.cos() - odd * phase.sin(), even * phase.sin() + odd * phase.cos())
        return torch.stack(pair, -1).flatten(-2).to(x.dtype)

    def forward(self, x, valid, positions):
        qkv = self.qkv(self.norm1(x)).unflatten(-1, (3, HEADS, WIDTH // HEADS))
        q, k, v = qkv.transpose(1, 3).unbind(2)
        attention_gain, ff_gain = 1.0, 1.0
        if hasattr(self, "residual_scale"):
            q, k = self._rotate(q, positions), self._rotate(k, positions)
            attention_gain, ff_gain = self.residual_scale.tanh()
        lag = positions[:, None] - positions[None, :]
        allowed = ((lag >= 0) & (lag < self.window)) & valid[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + attention_gain * self.out(attended.transpose(1, 2).flatten(2))
        return (x + ff_gain * self.ff(self.norm2(x))) * valid[..., None]


class BodyCodec(nn.Module):
    """[B, F, 189] -> [B, ceil(F/4), 196] -> padded [B, 4*ceil(F/4), 189].

    Physical channels: pelvis XYZ and heading pair, 30 global 6D rotations,
    four contact probabilities. The returned valid mask excludes right padding.
    """

    def __init__(self):
        super().__init__()
        from vector_quantize_pytorch import FSQ

        self.encoder_input = nn.Linear(PATCH * (BODY + 1), WIDTH)
        self.encoder = nn.ModuleList(CausalBlock() for _ in range(8))
        self.encoder_output = nn.Linear(WIDTH, LATENT)
        self.encoder_motion_band = MotionBandAdapter()
        # Each channel has an independent 64-level code, not one 64**196 index.
        self.quantizer = FSQ(levels=[64], dim=LATENT, num_codebooks=LATENT, return_indices=False)
        self.decoder_input = nn.Linear(LATENT, WIDTH)
        self.decoder_root_condition = nn.Sequential(nn.Linear(WIDTH + 16, WIDTH), nn.ReLU())
        self.decoder = nn.ModuleList(CausalBlock() for _ in range(8))
        self.decoder_refinement = nn.ModuleList(CausalBlock(refinement=True) for _ in range(4))
        self.decoder_root_adapters = LayerConditions(16, len(self.decoder) + len(self.decoder_refinement))
        self.decoder_output = nn.Linear(WIDTH, PATCH * BODY)
        self.decoder_frame_refiner = FrameRefiner()
        self.decoder_fast_detail = FastMotionDetail()
        self.decoder_joint_position = nn.Linear(WIDTH, PATCH * 29 * 3)
        self.decoder_joint_velocity = nn.Linear(WIDTH, PATCH * 30 * 3)
        self.register_buffer("root_dynamics_mean", torch.zeros(4))
        self.register_buffer("root_dynamics_std", torch.tensor(DYNAMIC_SCALE))
        self.register_buffer("local_root_scale", torch.tensor(DYNAMIC_SCALE))
        self.register_buffer("body_input_mean", torch.zeros(BODY))
        self.register_buffer("body_input_std", torch.ones(BODY))
        self.register_buffer("latent_mean", torch.zeros(LATENT))
        self.register_buffer("latent_std", torch.ones(LATENT))
        nn.init.normal_(self.decoder_output.weight, std=0.005)
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(30)
        with torch.no_grad():
            self.decoder_output.bias.copy_(torch.cat((identity, torch.zeros(4))).repeat(PATCH))

    def encode(self, motion, valid):
        """Encode right-padded four-frame patches into normalized scalar codes."""
        batch, frames, _ = motion.shape
        tokens = frames // PATCH
        keep = valid.reshape(batch, tokens, PATCH).any(-1)
        body = (motion[..., ROOT:] - self.body_input_mean) / self.body_input_std.clamp_min(0.05)
        features = torch.cat((torch.where(valid[..., None], body, 0.0), valid[..., None].to(body.dtype)), -1)
        x = self.encoder_input(features.reshape(batch, tokens, -1)) + self.encoder_motion_band(body, valid)
        positions = torch.arange(tokens, device=x.device)
        x = x + sinusoid(positions, WIDTH, x.dtype)
        for layer in self.encoder:
            x = layer(x, keep, positions)
        z, _ = self.quantizer(self.encoder_output(x))
        return ((z - self.latent_mean) / self.latent_std.clamp_min(1e-4)) * keep[..., None]

    def decode(self, latent, root, valid):
        """Decode normalized codes with an explicit, already padded pelvis sequence."""
        batch, tokens, _ = latent.shape
        frames = tokens * PATCH
        keep = valid.reshape(batch, tokens, PATCH).any(-1)
        dynamics = root_dynamics(hold_last(root, valid))
        local = torch.where(valid[..., None], dynamics / self.local_root_scale, 0.0)
        normalized = (dynamics - self.root_dynamics_mean) / self.root_dynamics_std.clamp_min(0.05)
        normalized = torch.where(valid[..., None], normalized, 0.0).reshape(batch, tokens, 16)

        # Restore the quantization grid without applying the encoder's bounding function twice.
        z = (latent * self.latent_std + self.latent_mean).clamp(-1, 31 / 32)
        z = z + ((z * 32).round() / 32 - z).detach()
        x = self.decoder_root_condition(torch.cat((self.decoder_input(z), normalized), -1))
        positions = torch.arange(tokens, device=x.device)
        x = x + sinusoid(positions, WIDTH, x.dtype)
        params = self.decoder_root_adapters(local.reshape(batch, tokens, 16))
        for i, layer in enumerate(chain(self.decoder, self.decoder_refinement)):
            x = layer(self.decoder_root_adapters.modulate(x, params, i), keep, positions)

        raw = self.decoder_output(x).reshape(batch, frames, BODY)
        raw = raw + self.decoder_frame_refiner(x, z, local, valid)
        contacts = raw[..., -4:].sigmoid()
        delta, gates = self.decoder_fast_detail(x, z, local, contacts, valid)
        rotations = refine_rotations(raw[..., :-4], delta)
        return {
            "motion": torch.cat((root, rotations, contacts), -1) * valid[..., None],
            "valid": valid,
            "raw_body": raw,
            "contact_logits": raw[..., -4:],
            "fast_rotation_vector": delta,
            "fast_joint_gate": gates,
            "joint_position_aux": self.decoder_joint_position(x).reshape(batch, frames, 29, 3),
            "joint_velocity_aux": self.decoder_joint_velocity(x).reshape(batch, frames, 30, 3),
        }

    def forward(self, motion, valid=None):
        if motion.ndim != 3 or motion.size(-1) != ROOT + BODY or motion.size(1) == 0:
            raise ValueError("Expected motion [B, F, 189] with at least one frame")
        valid = frame_mask(motion, motion.size(1), valid)
        extra = (-motion.size(1)) % PATCH
        motion = F.pad(torch.where(valid[..., None], motion, 0.0), (0, 0, 0, extra))
        valid = F.pad(valid, (0, extra), value=False)
        latent = self.encode(motion, valid)
        output = self.decode(latent, motion[..., :ROOT], valid)
        output["latent"] = latent
        return output
