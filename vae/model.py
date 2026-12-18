"""Channel adaptation and single-channel export for AutoencoderKL."""

import torch
from diffusers import AutoencoderKL
from torch import nn


class ScalarAutoencoder(nn.Module):
    def __init__(self, backbone, latent_scale):
        super().__init__()
        self.backbone = backbone
        self.rgb = backbone.config.in_channels == backbone.config.out_channels == 3
        if not self.rgb and (backbone.config.in_channels != 1 or backbone.config.out_channels != 1):
            raise ValueError("The base VAE must have matching RGB or single-channel inputs and outputs.")
        self.backbone.register_to_config(scaling_factor=latent_scale)
        if self.rgb:
            # Zero encoder-adapter bias permits exact folding at zero-padded boundaries.
            self.input_adapter = nn.Conv2d(1, 3, 1, bias=False)
            self.output_adapter = nn.Conv2d(3, 1, 1)
            nn.init.ones_(self.input_adapter.weight)
            nn.init.constant_(self.output_adapter.weight, 1 / 3)
            nn.init.zeros_(self.output_adapter.bias)
        else:
            self.input_adapter = nn.Identity()
            self.output_adapter = nn.Identity()

    def forward(self, field):
        posterior = self.backbone.encode(self.input_adapter(field)).latent_dist
        decoded = self.backbone.decode(posterior.sample()).sample
        return self.output_adapter(decoded), posterior

    @torch.no_grad()
    def export(self, directory):
        if not self.rgb:
            self.backbone.save_pretrained(directory, safe_serialization=True)
            return
        config = dict(self.backbone.config)
        config.update(in_channels=1, out_channels=1)
        single_channel = AutoencoderKL.from_config(config)
        state = self.backbone.state_dict()
        # Fold the learned channel projections into the encoder and decoder convolutions.
        input_mix = self.input_adapter.weight[:, 0, 0, 0]
        output_mix = self.output_adapter.weight[0, :, 0, 0]
        state["encoder.conv_in.weight"] = torch.einsum("ochw,c->ohw", state["encoder.conv_in.weight"], input_mix)[:, None]
        state["decoder.conv_out.weight"] = torch.einsum("ochw,o->chw", state["decoder.conv_out.weight"], output_mix)[None]
        state["decoder.conv_out.bias"] = (state["decoder.conv_out.bias"] @ output_mix).reshape(1) + self.output_adapter.bias
        single_channel.load_state_dict(state)
        single_channel.save_pretrained(directory, safe_serialization=True)
