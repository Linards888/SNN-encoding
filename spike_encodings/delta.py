"""Delta / temporal-contrast coding, the way an event camera works.

A still picture never changes, so the picture is jiggled around a little
square, one pixel per step. An ON neuron fires when its pixel got darker by
more than DELTA_THRESHOLD since the last step and an OFF neuron when it got
lighter. So only edges make spikes.

Inputs: first all the ON neurons, then all the OFF neurons.
"""

import numpy as np

from .common import Encoding

DELTA_THRESHOLD = 0.1
DELTA_PATH = [(0, 1), (1, 0), (0, -1), (-1, 0)]   # right, down, left, up, repeat


def encode(darkness, steps, rng):
    d = np.atleast_2d(darkness)
    size = int(round(np.sqrt(d.shape[1])))
    frame = d.reshape(-1, size, size)
    spikes = np.zeros((steps, d.shape[0], 2 * d.shape[1]), dtype=np.float32)
    pos = np.array([0, 0])
    previous = frame
    for t in range(steps):
        pos = pos + DELTA_PATH[t % len(DELTA_PATH)]
        current = np.roll(frame, tuple(pos), axis=(1, 2))
        change = (current - previous).reshape(d.shape[0], -1)
        spikes[t, :, :d.shape[1]] = change > DELTA_THRESHOLD
        spikes[t, :, d.shape[1]:] = change < -DELTA_THRESHOLD
        previous = current
    return spikes


def fold(weights):
    """One value per pixel: ON weight + OFF weight."""
    on, off = np.split(weights, 2, axis=1)
    return on + off


ENCODING = Encoding("delta", "change", 2, 0.3,
                    "picture jiggles; ON/OFF neurons fire where it changes (event camera)",
                    encode, fold)
