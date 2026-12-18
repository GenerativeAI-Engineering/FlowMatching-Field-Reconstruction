"""Time-conditioned DiT backbones for scalar-field reconstruction."""

import math

import torch
from timm.layers import Mlp, PatchEmbed
from timm.models.vision_transformer import Attention
from torch import nn


# Each model size specifies the embedding width, block count, and attention head count.
MODEL_SIZES = {
    "S": (384, 12, 6),
    "B": (768, 12, 12),
    "L": (1024, 24, 16),
    "XL": (1152, 28, 16),
}
MODEL_NAMES = tuple(f"{prefix}-{size}/{patch}" for prefix in ("DiT", "ST-DiT")
                    for size in MODEL_SIZES for patch in (2, 4, 8))


def sinusoidal(positions, width, *, cosine_first=False):
    half = width // 2
    frequencies = torch.exp(torch.arange(half, dtype=positions.dtype, device=positions.device)
                            * (-math.log(10000) / half))
    phases = positions.reshape(-1, 1) * frequencies
    pairs = (phases.cos(), phases.sin()) if cosine_first else (phases.sin(), phases.cos())
    return torch.cat(pairs, dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, times):
        return self.mlp(sinusoidal(times.float(), 256, cosine_first=True))


def modulate(tokens, shift, scale):
    return tokens * (1 + scale[:, None]) + shift[:, None]


class TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(width, num_heads=heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(width, 4 * width, act_layer=lambda: nn.GELU(approximate="tanh"))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, tokens, time_embedding):
        # Flow time conditions the normalization and residual gates of both sublayers.
        shift_attention, scale_attention, gate_attention, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(time_embedding).chunk(6, dim=-1)
        )
        tokens = tokens + gate_attention[:, None] * self.attn(
            modulate(self.norm1(tokens), shift_attention, scale_attention)
        )
        return tokens + gate_mlp[:, None] * self.mlp(modulate(self.norm2(tokens), shift_mlp, scale_mlp))


class PatchProjection(nn.Module):
    def __init__(self, width, patch, channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, patch**2 * channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, tokens, time_embedding):
        shift, scale = self.adaLN_modulation(time_embedding).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(tokens), shift, scale))


class ReconstructionDiT(nn.Module):
    """Apply attention to one frame or to all space-time tokens in a window."""

    def __init__(self, name, image_size, channels, frames):
        super().__init__()
        kind, patch = name.split("/")
        width, depth, heads = MODEL_SIZES[kind.rsplit("-", 1)[-1]]
        self.framewise = kind.startswith("DiT-")
        self.patch = int(patch)
        if image_size < self.patch or image_size % self.patch or channels < 1 or frames < 1:
            raise ValueError("The patch size must divide the latent size, and channels and frames must be positive.")
        self.grid = image_size // self.patch
        self.frames = 1 if self.framewise else frames
        self.channels = channels
        self.x_embedder = PatchEmbed(image_size, self.patch, channels, width)
        self.t_embedder = TimeEmbedding(width)
        self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(depth))
        self.final_layer = PatchProjection(width, self.patch, channels)
        grid = torch.arange(self.grid, dtype=torch.float64)
        rows, columns = torch.meshgrid(grid, grid, indexing="ij")
        positions = torch.cat((sinusoidal(columns, width // 2), sinusoidal(rows, width // 2)), dim=-1)
        # Joint attention uses spatial patch positions and physical frame positions.
        if not self.framewise:
            temporal = sinusoidal(torch.arange(frames, dtype=torch.float64), width)
            positions = (positions[None] + temporal[:, None]).reshape(-1, width)
        self.register_buffer("pos_embed", positions.float().unsqueeze(0))
        if self.framewise:
            self.frame_embedding = nn.Parameter(torch.empty(1, width))
            nn.init.normal_(self.frame_embedding, std=0.02)
        self.initialize_weights()

    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.x_embedder.proj.weight.flatten(1))
        nn.init.zeros_(self.x_embedder.proj.bias)
        for layer in (self.t_embedder.mlp[0], self.t_embedder.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        # Start with zero residual gates and a zero predicted velocity.
        for layer in [block.adaLN_modulation[-1] for block in self.blocks] + [
            self.final_layer.adaLN_modulation[-1], self.final_layer.linear
        ]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, state, time):
        batch, frames, channels, height, width = state.shape
        if frames != self.frames:
            raise ValueError(f"The backbone expects {self.frames} frames, got {frames}.")
        tokens = self.x_embedder(state.reshape(batch * frames, channels, height, width))
        tokens = tokens.reshape(batch, -1, tokens.shape[-1]) + self.pos_embed
        embedding = self.t_embedder(time)
        if self.framewise:
            embedding = embedding + self.frame_embedding
        for block in self.blocks:
            tokens = block(tokens, embedding)
        # Assemble the predicted velocity patches on the latent grid.
        patches = self.final_layer(tokens, embedding)
        patches = patches.reshape(batch, frames, self.grid, self.grid, self.patch, self.patch, self.channels)
        return patches.permute(0, 1, 6, 2, 4, 3, 5).reshape(batch, frames, self.channels, height, width)
