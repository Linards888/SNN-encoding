"""Rate coding (Poisson): the information is in how many spikes a pixel sends.

Each step, each pixel fires with chance = its intensity, so darker pixels fire
more often, but exactly when is random.
"""

import numpy as np

from .common import Encoding, intensities


def encode(darkness, steps, rng):
    r = intensities(darkness)
    return (rng.random((steps,) + r.shape) < r).astype(np.float32)


ENCODING = Encoding("rate", "rate", 1, 0.5,
                    "fires at random, more often the darker it is (Poisson)", encode)
