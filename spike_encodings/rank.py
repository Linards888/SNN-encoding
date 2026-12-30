"""Rank order coding: one spike per pixel, pixels take turns, darkest first.

Only the order matters, not the exact darkness: the spikes are spread evenly
over all the steps (pixels that are equally dark go in random order).
"""

import torch

import backend
import settings
from .common import Encoding


def encode(darkness, steps, gen):
    d = darkness
    active = d > settings.ACTIVE
    key = torch.where(active, -d + backend.rand(gen, d.shape) * 1e-6, torch.inf)
    rank = key.argsort(dim=1).argsort(dim=1)
    n_active = active.sum(dim=1, keepdim=True).clamp_min(1)
    when = rank * steps // n_active
    # a spike at step t wherever t is that pixel's turn (and the pixel is dark enough)
    return ((backend.arange(steps)[:, None, None] == when) & active).float()


ENCODING = Encoding("rank", "temporal", 1, 0.2,
                    "one spike; pixels take turns, darkest first (rank order)", encode)
