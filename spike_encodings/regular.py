"""Regular rate coding: same firing rates as `rate`, but evenly spaced, no randomness.

Each pixel adds its rate to a counter every step and fires whenever the
counter passes a whole number. Pixels start at different points (golden ratio
spacing) so they don't all fire on the same step.
"""

import torch

import backend
from .common import Encoding, intensities

GOLDEN = 0.6180339887


def encode(darkness, steps, gen):
    r = intensities(darkness)
    start = (backend.arange(r.shape[1]) * GOLDEN) % 1.0
    t = backend.arange(steps + 1)[:, None, None]
    counter = torch.floor(t * r + start)
    return (counter[1:] > counter[:-1]).float()


ENCODING = Encoding("regular", "rate", 1, 0.5,
                    "fires like a clock, faster the darker it is", encode)
