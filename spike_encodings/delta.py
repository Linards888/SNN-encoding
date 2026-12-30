"""Delta / temporal-contrast coding, the way an event camera works.

A still picture never changes, so the picture is jiggled around a little
square, one pixel per step. An ON neuron fires when its pixel got darker by
more than DELTA_THRESHOLD since the last step and an OFF neuron when it got
lighter. So only edges make spikes.

Inputs: first all the ON neurons, then all the OFF neurons.
"""

import numpy as np
import torch

import backend
from .common import Encoding

DELTA_THRESHOLD = 0.1
DELTA_PATH = [(0, 1), (1, 0), (0, -1), (-1, 0)]   # right, down, left, up, repeat


def encode(darkness, steps, gen):
    d = darkness
    size = int(round(d.shape[1] ** 0.5))
    frame = d.reshape(-1, size, size)
    # the path ends where it started, so the changes repeat every len(DELTA_PATH)
    # steps: work out one round and repeat it
    pos, previous, changes = (0, 0), frame, []
    for dy, dx in DELTA_PATH:
        pos = (pos[0] + dy, pos[1] + dx)
        current = torch.roll(frame, shifts=pos, dims=(1, 2))
        changes.append((current - previous).reshape(d.shape[0], -1))
        previous = current
    change = torch.stack(changes)[backend.arange(steps) % len(DELTA_PATH)]
    return torch.cat([change > DELTA_THRESHOLD, change < -DELTA_THRESHOLD], dim=2).float()


def fold(weights):
    """One value per pixel: ON weight + OFF weight."""
    on, off = np.split(weights, 2, axis=1)
    return on + off


ENCODING = Encoding("delta", "change", 2, 0.3,
                    "picture jiggles; ON/OFF neurons fire where it changes (event camera)",
                    encode, fold)
