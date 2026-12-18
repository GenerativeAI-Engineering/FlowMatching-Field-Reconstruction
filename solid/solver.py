"""Forward Euler integration on the unit flow interval."""

import torch


@torch.no_grad()
def integrate(velocity, initial, *, steps=1):
    """Return the state at time one for a velocity callable (time, state)."""
    if not initial.is_floating_point() or not initial.numel():
        raise ValueError("The initial ODE state must be a nonempty floating-point tensor.")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("The number of Euler steps must be a positive integer.")
    # Advance over the normalized flow interval with a uniform step size.
    state = initial
    step = 1 / steps
    for index in range(steps):
        time = state.new_tensor(index * step)
        state = state + step * velocity(time, state)
    return state
