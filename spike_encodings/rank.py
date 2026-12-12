"""Rank order coding: one spike per pixel, pixels take turns, darkest first.

Only the order matters, not the exact darkness: the spikes are spread evenly
over all the steps (pixels that are equally dark go in random order).
"""

import numpy as np

import settings
from .common import Encoding


def encode(darkness, steps, rng):
    d = np.atleast_2d(darkness)
    spikes = np.zeros((steps,) + d.shape, dtype=np.float32)
    active = d > settings.ACTIVE
    key = np.where(active, -d + rng.random(d.shape) * 1e-6, np.inf)
    rank = np.argsort(np.argsort(key, axis=1), axis=1)
    n_active = np.maximum(active.sum(axis=1, keepdims=True), 1)
    when = rank * steps // n_active
    b, i = np.nonzero(active)
    spikes[when[b, i], b, i] = 1.0
    return spikes


ENCODING = Encoding("rank", "temporal", 1, 0.2,
                    "one spike; pixels take turns, darkest first (rank order)", encode)
