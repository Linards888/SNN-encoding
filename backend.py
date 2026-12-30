"""Where the number crunching runs: on the graphics card (GPU) if there is one.

Making spikes and simulating the neurons is done with PyTorch, which can run
the same maths on a GPU (NVIDIA, through CUDA) or on the CPU. Everything else
(pictures, saving, plots) stays plain NumPy; these helpers move arrays across.

Which one is used is set by DEVICE in settings.py.
"""

import numpy as np
import torch

import settings


def _pick_device():
    if settings.DEVICE != "auto":
        return torch.device(settings.DEVICE)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = _pick_device()
FLOAT = torch.float32      # GPUs are much faster with 32-bit numbers than with 64-bit


def describe():
    """Short name of where the work runs, for the screen."""
    if DEVICE.type == "cuda":
        return f"GPU ({torch.cuda.get_device_name(DEVICE)})"
    return "CPU"


def tensor(x):
    """NumPy array (or tensor) -> float tensor on DEVICE. A tensor already there is not copied."""
    return torch.as_tensor(x, dtype=FLOAT, device=DEVICE)


def numpy(x):
    """Tensor (or array) -> NumPy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def generator(rng):
    """Random numbers on DEVICE, seeded from a NumPy random generator.

    Takes a NumPy Generator (it draws one number from it for the seed) or a
    torch Generator (returned as it is), so callers can pass either.
    """
    if isinstance(rng, torch.Generator):
        return rng
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(int(rng.integers(2 ** 62)))
    return gen


def rand(gen, shape):
    """Uniform random numbers in [0, 1) of this shape, on DEVICE."""
    return torch.rand(tuple(shape), generator=gen, device=DEVICE, dtype=FLOAT)


def arange(n):
    return torch.arange(n, device=DEVICE)
