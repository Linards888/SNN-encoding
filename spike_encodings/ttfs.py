"""Time to first spike (TTFS, latency coding): one spike per pixel, darker = sooner.

A black pixel fires at step 0, a pixel at darkness ACTIVE fires near the end,
and lighter pixels never fire.
"""

import torch

import backend
import settings
from .common import Encoding


def encode(darkness, steps, gen):
    d = darkness
    active = d > settings.ACTIVE
    when = torch.round((1.0 - d) / (1.0 - settings.ACTIVE) * (steps - 1)).long()
    # a spike at step t wherever t is that pixel's firing time (and the pixel is dark enough)
    return ((backend.arange(steps)[:, None, None] == when) & active).float()


ENCODING = Encoding("ttfs", "temporal", 1, 0.0,
                    "one spike; the darker, the sooner (time to first spike)", encode)
