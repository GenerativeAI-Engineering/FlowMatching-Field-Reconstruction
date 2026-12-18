"""Diffusers-compatible scalar-field normalization and latent conversion."""

import json
import math
from pathlib import Path

import torch
from diffusers import AutoencoderKL


def export_directory(path):
    directory = Path(path)
    return directory if (directory / "config.json").is_file() else directory / "diffusers_model"


class FieldCodec:
    def __init__(self, directory, case, device):
        directory = export_directory(directory)
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"A fine-tuned VAE export is required at {directory}.")
        stats_path = directory / ("pressure_stats.json" if case == "acoustics" else "stress_stats.json")
        # Accept the legacy statistics filename for acoustic exports.
        if not stats_path.is_file() and case == "acoustics":
            stats_path = directory / "stress_stats.json"
        with stats_path.open(encoding="utf-8") as stream:
            stats = json.load(stream)
        if stats.get("case", case) != case:
            raise ValueError("The supplied VAE was exported for a different physical field.")
        self.minimum = float(stats["data_min"])
        self.maximum = float(stats["data_max"])
        self.scale = float(stats.get("latent_scale", 1.0))
        if not all(map(math.isfinite, (self.minimum, self.maximum, self.scale))):
            raise ValueError("The VAE statistics must be finite.")
        self.value_range = self.maximum - self.minimum
        if self.value_range <= 0 or self.scale <= 0:
            raise ValueError("The VAE data range and latent scale must be positive.")
        self.model = AutoencoderKL.from_pretrained(str(directory), local_files_only=True)
        if self.model.config.in_channels != 1 or self.model.config.out_channels != 1:
            raise ValueError("The reconstruction VAE must have one input channel and one output channel.")
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.channels = self.model.config.latent_channels
        self.downsampling_factor = 2 ** (len(self.model.config.block_out_channels) - 1)

    @torch.no_grad()
    def encode(self, field, mode):
        batch, frames, height, width = field.shape
        # Normalize with the exported bounds and encode each frame independently.
        normalized = (field.reshape(batch * frames, 1, height, width) - self.minimum)
        normalized = 2 * normalized / self.value_range - 1
        posterior = self.model.encode(normalized).latent_dist
        latent = posterior.mode() if mode == "mode" else posterior.sample()
        return (latent * self.scale).reshape(batch, frames, *latent.shape[1:])

    @torch.no_grad()
    def decode(self, latent):
        batch, frames = latent.shape[:2]
        # Reverse the latent scaling and recover the original physical units.
        field = self.model.decode(latent.flatten(0, 1) / self.scale).sample
        field = (field + 1) * (self.value_range / 2) + self.minimum
        return field.reshape(batch, frames, *field.shape[-2:])
