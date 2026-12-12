"""Burst coding: every BURST_PERIOD steps a pixel fires a burst of back-to-back spikes.

Burst length = intensity * BURST_PERIOD (rounded at random), so on average it
sends as many spikes as `rate`, just bunched together.
"""

import numpy as np

from .common import Encoding, intensities

BURST_PERIOD = 10      # steps from the start of one burst to the next


def encode(darkness, steps, rng):
    r = intensities(darkness)
    periods = -(-steps // BURST_PERIOD)
    length = np.floor(r * BURST_PERIOD + rng.random((periods,) + r.shape))
    t = np.arange(steps)
    in_burst = (t % BURST_PERIOD)[:, None, None] < length[t // BURST_PERIOD]
    return in_burst.astype(np.float32)


ENCODING = Encoding("burst", "rate", 1, 0.5,
                    f"fires bursts every {BURST_PERIOD} steps, longer when darker", encode)
