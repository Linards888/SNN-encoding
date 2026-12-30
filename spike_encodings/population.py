"""Population coding: every pixel has POP_NEURONS neurons, each tuned to a darkness.

The neurons have bell-shaped tuning curves: one likes white, one black and the
rest something in between. The closer the pixel's darkness is to what a
neuron likes, the more often it fires.

Inputs are laid out pixel by pixel: [p0n0, p0n1, p0n2, p0n3, p1n0, ...].
"""

import numpy as np
import torch

import backend
import settings
from .common import Encoding

POP_NEURONS = 4
POP_CENTRES = np.linspace(0.0, 1.0, POP_NEURONS)   # darkness each one likes best
POP_WIDTH = 0.6 / (POP_NEURONS - 1)


def _centres(cache=[]):
    """POP_CENTRES on backend.DEVICE, sent there once (sending it every batch makes the GPU wait)."""
    if not cache:
        cache.append(backend.tensor(POP_CENTRES))
    return cache[0]


def encode(darkness, steps, gen):
    d = darkness
    centres = _centres()
    tuning = torch.exp(-((d[..., None] - centres) ** 2) / (2 * POP_WIDTH ** 2))
    tuning = tuning.reshape(d.shape[0], -1)
    total = tuning.sum(dim=1, keepdim=True)
    r = (tuning * settings.SPIKE_BUDGET * POP_NEURONS / total).clamp(0.0, 1.0)
    return (backend.rand(gen, (steps,) + r.shape) < r).float()


def fold(weights):
    """One value per pixel: how much the dark-liking neurons count minus the white-liking ones."""
    w = weights.reshape(weights.shape[0], -1, POP_NEURONS)
    return w @ (POP_CENTRES - POP_CENTRES.mean())


ENCODING = Encoding("population", "population", POP_NEURONS, 0.5,
                    f"{POP_NEURONS} neurons per pixel, each tuned to a darkness", encode, fold)
