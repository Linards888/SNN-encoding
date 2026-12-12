"""Direct (current) coding: no input spikes at all.

The intensity is fed in as a steady current every step. Many SNNs use this
for their first layer, so it is a good baseline to compare the real spike
codes against.
"""

import numpy as np

from .common import Encoding, intensities


def encode(darkness, steps, rng):
    r = intensities(darkness).astype(np.float32)
    return np.broadcast_to(r, (steps,) + r.shape).copy()


ENCODING = Encoding("direct", "analog", 1, 0.5,
                    "no spikes: darkness fed in as a steady current every step", encode)
