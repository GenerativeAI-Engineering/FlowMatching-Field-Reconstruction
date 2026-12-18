"""Latent flow-matching training and reconstruction."""

import torch

if __package__:
    from .solver import integrate
else:
    from solver import integrate


def linear_path(source, target, time):
    """Return the interpolated state and its constant velocity."""
    weights = time.reshape((-1,) + (1,) * (source.ndim - 1))
    return torch.lerp(source, target, weights), target - source


def compute_loss(model, source, target, args):
    # Share one flow time across the physical frames of each training window.
    time = torch.rand(source.shape[0], device=source.device)
    state, expected = linear_path(source, target, time)
    with torch.autocast(source.device.type, dtype=torch.bfloat16,
                        enabled=args.mixed_precision and source.device.type == "cuda"):
        output = model(state, time)
    frame_error = (output.float() - expected).square().mean(dim=(2, 3, 4))
    return frame_error.mean()


@torch.no_grad()
def sample_latents(model, source, *, steps=1, mixed_precision=False):
    """Integrate the learned velocity to reconstruct the latent field."""
    def velocity(time, state):
        with torch.autocast(state.device.type, dtype=torch.bfloat16,
                            enabled=mixed_precision and state.device.type == "cuda"):
            return model(state, time.expand(state.shape[0])).float()

    # The encoded low-fidelity observation is the initial state of the flow.
    return integrate(velocity, source, steps=steps)
