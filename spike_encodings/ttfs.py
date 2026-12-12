"""Time to first spike (TTFS, latency coding): one spike per pixel, darker = sooner.

A black pixel fires at step 0, a pixel at darkness ACTIVE fires near the end,
and lighter pixels never fire.
"""

import numpy as np

import settings
from .common import Encoding


def encode(darkness, steps, rng):
    d = np.atleast_2d(darkness)
    spikes = np.zeros((steps,) + d.shape, dtype=np.float32)
    active = d > settings.ACTIVE
    when = np.round((1.0 - d) / (1.0 - settings.ACTIVE) * (steps - 1)).astype(int)
    b, i = np.nonzero(active)
    spikes[when[b, i], b, i] = 1.0
    return spikes


ENCODING = Encoding("ttfs", "temporal", 1, 0.0,
                    "one spike; the darker, the sooner (time to first spike)", encode)
