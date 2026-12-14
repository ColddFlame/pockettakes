"""One bidirectional clean-motion prediction, not a diffusion sampler."""

import torch
from torch import nn

from .layers import (
    BODY, DYNAMIC_SCALE, FPS, HEADS, HYBRID, LATENT, PATCH, ROOT, WIDTH,
    LayerConditions, frame_mask, root_dynamics, sinusoid,
)

TEXT = 2560
GOAL = ROOT + BODY + 30 * 3
DEPTH = 16
INTENTS = ("stationary", "forward", "backward", "+x", "-x", "turn", "mixed")


def _transformer():
    block = nn.TransformerEncoderLayer(
        WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(block, DEPTH, enable_nested_tensor=False)


class RootBodyDenoiser(nn.Module):
    """Two 16-layer stacks. Four explicit pelvis frames share one body latent.

    noisy: [B, N, 216], normalized root first, followed by the body code.
    t: normalized noise level, scalar or [B]. text: [B, 2560], zero for null text.
    valid: [B, 4*N] frame mask. goals and goal_mask: [B, 4*N, 279], in physical
    units: 189 motion channels followed by 30 world XYZ targets. An optional
    extra four frames provide a look-ahead token. No mask is inferred from values.
    Returns [B, N, 216] in the same normalized coordinates as noisy.
    """

    def __init__(self):
        super().__init__()
        # Per frame: all target values except the five explicit roots, plus every mask bit.
        controls = PATCH * (2 * GOAL - ROOT)
        self.root_history_proj = nn.Linear(HYBRID, WIDTH)
        self.body_history_proj = nn.Linear(LATENT + 16, WIDTH)
        self.root_goal_proj = nn.Linear(HYBRID + controls, WIDTH)
        self.body_goal_proj = nn.Linear(LATENT + 16 + controls, WIDTH)
        self.future_proj = nn.Linear(2 * PATCH * GOAL, WIDTH)
        self.text_proj = nn.Linear(TEXT, WIDTH)
        self.time_proj = nn.Sequential(nn.Linear(128, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.duration_proj = nn.Sequential(nn.Linear(4, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.heading_proj = nn.Linear(2, WIDTH)
        self.null_text = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.frame_valid_proj = nn.Linear(PATCH, WIDTH, bias=False)
        self.motion_progress_proj = nn.Linear(8, WIDTH)
        self.root_network = _transformer()
        self.body_network = _transformer()
        self.root_output = nn.Linear(WIDTH, PATCH * ROOT)
        self.body_output = nn.Linear(WIDTH, LATENT)
        self.root_conditioners = LayerConditions(WIDTH, DEPTH)
        self.body_conditioners = LayerConditions(WIDTH, DEPTH)
        self.register_buffer("root_mean", torch.tensor([0.0, 0.9, 0.0, 0.0, 0.0]))
        self.register_buffer("root_std", torch.ones(ROOT))
        self.register_buffer("local_root_scale", torch.tensor(DYNAMIC_SCALE))
        self.intent = nn.ModuleDict({
            "norm": nn.LayerNorm(TEXT),
            "head": nn.Sequential(nn.Linear(TEXT + 1, 256), nn.SiLU(), nn.Linear(256, len(INTENTS) + 4)),
            "fuse": nn.Linear(len(INTENTS) + 4, WIDTH, bias=False),
        })
        nn.init.zeros_(self.intent["fuse"].weight)

    def _prefix(self, text, t, duration, elapsed, heading):
        batch = text.size(0)
        duration_log = duration.log1p()
        hints = self.intent["head"](torch.cat((self.intent["norm"](text), duration_log[:, None]), -1))
        logits, physical = hints.split((len(INTENTS), 4), -1)
        hint = self.intent["fuse"](torch.cat((logits.softmax(-1), physical.tanh()), -1))
        embedding = self.text_proj(text) + hint
        embedding = torch.where((text == 0).all(-1, keepdim=True), self.null_text[:, 0], embedding)
        step = self.time_proj(sinusoid(t * 1000, 128, text.dtype))
        clock = torch.stack((
            duration_log, elapsed.log1p(), (duration - elapsed).clamp_min(0).log1p(),
            elapsed / duration.clamp_min(1e-6),
        ), -1)
        if heading is None:
            heading = text.new_tensor([1.0, 0.0]).expand(batch, -1)
        return torch.stack((embedding, step, self.duration_proj(clock), self.heading_proj(heading)), 1)

    def _positions(self, duration, start, history_size, frame_bits):
        batch, tokens, _ = frame_bits.shape
        positions = torch.arange(start - history_size, start + tokens, device=duration.device)
        pos = sinusoid(positions, WIDTH, duration.dtype)[None].expand(batch, -1, -1)
        center = ((positions[history_size:].to(duration.dtype) + 0.5) / (FPS / PATCH))[None].expand(batch, -1)
        seconds = duration[:, None].expand_as(center)
        remaining = (seconds - center).clamp_min(0)
        features = torch.stack((
            seconds.log1p(), center.log1p(), remaining.log1p(),
            (center / seconds.clamp_min(0.05)).clamp(0, 1), remaining * FPS / 300,
            torch.full_like(center, float(start == 0)),
            ((start + tokens) * PATCH >= seconds * FPS - 1e-6).to(center.dtype),
            frame_bits.mean(-1),
        ), -1)
        return torch.cat((pos[:, :history_size], pos[:, history_size:] + self.motion_progress_proj(features)), 1)

    def _goals(self, x, valid, goals, mask):
        batch, frames = valid.shape
        if (goals is None) != (mask is None):
            raise ValueError("Provide both goals and goal_mask, or neither")
        if goals is None:
            goals = x.new_zeros(batch, frames, GOAL)
            mask = torch.zeros_like(goals, dtype=torch.bool)
        if (goals.shape not in ((batch, frames, GOAL), (batch, frames + PATCH, GOAL))
                or mask.shape != goals.shape or mask.dtype != torch.bool):
            raise ValueError("Invalid physical goal shape or non-boolean goal_mask")
        root = (goals[..., :ROOT] - self.root_mean) / self.root_std.clamp_min(0.05)
        goals = torch.cat((root, goals[..., ROOT:]), -1)
        goals = torch.where(mask, goals, 0.0)
        future = x.new_empty(batch, 0, WIDTH)
        future_valid = valid[:, :0]
        if goals.size(1) > frames and mask[:, frames:].any():
            future_mask = mask[:, frames:].flatten(1)
            future_valid = future_mask.any(1, keepdim=True)
            pair = torch.cat((goals[:, frames:].flatten(1), future_mask.to(x.dtype)), -1)
            future = self.future_proj(pair)[:, None]
        return (torch.where(valid[..., None], goals[:, :frames], 0.0),
                mask[:, :frames] & valid[..., None], future, future_valid)

    @staticmethod
    def _stack(network, conditioners, prefix, past, current, positions, future, padding):
        sequence = torch.cat((past, current), 1) + positions
        x = torch.cat((prefix, sequence, future), 1)
        params = conditioners(prefix.mean(1, keepdim=True))
        for i, layer in enumerate(network.layers):
            x = layer(x, src_key_padding_mask=padding)
            x = conditioners.modulate(x, params, i)
        return x.narrow(1, prefix.size(1) + past.size(1), current.size(1))

    def forward(self, noisy, t, text, *, valid=None, goals=None, goal_mask=None,
                heading=None, history=None, start_frame=0, duration=None):
        if noisy.ndim != 3 or noisy.size(-1) != HYBRID or not 1 <= noisy.size(1) <= 75:
            raise ValueError("Expected noisy [B, N, 216] with 1 to 75 patches")
        batch, tokens, _ = noisy.shape
        if text.shape != (batch, TEXT):
            raise ValueError("Expected [B, 2560] Qwen + LoRA embeddings")
        if start_frame < 0 or start_frame % PATCH:
            raise ValueError("start_frame must be a nonnegative multiple of four")
        if heading is not None and heading.shape != (batch, 2):
            raise ValueError("Expected [B, 2] heading pairs")
        if history is None:
            history = noisy[:, :0]
        if history.ndim != 3 or history.size(0) != batch or history.size(-1) != HYBRID:
            raise ValueError("History must contain normalized [B, H, 216] patches")
        history = history[:, -64:]
        start = start_frame // PATCH
        valid = frame_mask(noisy, tokens * PATCH, valid)
        frames = valid.reshape(batch, tokens, PATCH)
        frame_bits = frames.to(noisy.dtype)
        frame_embedding = self.frame_valid_proj(frame_bits)
        t = torch.as_tensor(t, device=noisy.device, dtype=noisy.dtype).expand(batch)
        if duration is None:
            duration = (valid.sum(1) + start_frame) / FPS
        duration = torch.as_tensor(duration, device=noisy.device, dtype=noisy.dtype).expand(batch)
        prefix = self._prefix(text, t, duration, duration.new_full((batch,), start_frame / FPS), heading)
        positions = self._positions(duration, start, history.size(1), frame_bits)

        values, mask, future, future_valid = self._goals(noisy, valid, goals, goal_mask)
        if future.size(1):
            future = future + sinusoid(t.new_tensor([start + tokens]), WIDTH, noisy.dtype)
        prefix_valid = valid.new_ones(batch, prefix.size(1) + history.size(1))
        keep = torch.cat((prefix_valid, frames.any(-1), future_valid), dim=1)
        padding = noisy.new_zeros(keep.shape).masked_fill(~keep, float("-inf"))

        root, z = noisy.split((PATCH * ROOT, LATENT), -1)
        root_mask, target = mask[..., :ROOT], values[..., :ROOT]
        root = torch.where(root_mask, target, root.reshape(batch, -1, ROOT))
        root = torch.where(valid[..., None], root, 0.0)
        body_goals = values[..., ROOT:].reshape(batch, tokens, -1)
        bits = mask.reshape(batch, tokens, -1).to(noisy.dtype)
        root_inputs = torch.cat((z, root.reshape(batch, tokens, -1), body_goals, bits), -1)
        root_hidden = self._stack(
            self.root_network, self.root_conditioners, prefix, self.root_history_proj(history),
            self.root_goal_proj(root_inputs) + frame_embedding, positions, future, padding,
        )
        root_pred = self.root_output(root_hidden)

        # Pins affect the body condition, not the unprojected root prediction returned below.
        clean = torch.where(root_mask, target, root_pred.reshape(batch, -1, ROOT))
        physical = (clean.detach() if self.training else clean) * self.root_std + self.root_mean
        past_root = history[..., :PATCH * ROOT].reshape(batch, -1, ROOT) * self.root_std + self.root_mean
        previous = past_root[:, -1] if history.size(1) else None
        dynamics = root_dynamics(physical, previous) / self.local_root_scale
        dynamics = torch.where(valid[..., None], dynamics, 0.0).reshape(batch, tokens, 16)
        past = root_dynamics(past_root) / self.local_root_scale
        past = torch.cat((history[..., PATCH * ROOT:], past.reshape(batch, history.size(1), 16)), -1)
        body_inputs = torch.cat((z, dynamics, body_goals, bits), -1)
        body_hidden = self._stack(
            self.body_network, self.body_conditioners, prefix, self.body_history_proj(past),
            self.body_goal_proj(body_inputs) + frame_embedding, positions, future, padding,
        )
        return torch.cat((root_pred, self.body_output(body_hidden)), -1)
