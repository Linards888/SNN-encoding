"""Things every encoding shares."""

from collections import namedtuple

import numpy as np

import settings

# Every encoding file makes one of these, called ENCODING:
#   name         short name (shown in the stats and used by --run)
#   family       what kind of code it is (rate, temporal, ...)
#   channels     input neurons per pixel
#   target_rate  how often the right output neuron should fire while learning
#                (0 means "aim for a single spike")
#   summary      one line saying what a pixel does
#   encode       encode(darkness, steps, rng) -> spikes (steps, pictures, inputs)
#                darkness is (pictures, pixels), 0 = white and 1 = black
#   fold         fold(weights) -> one weight per pixel, for pictures of the
#                weights (leave out when there is one input per pixel)
Encoding = namedtuple("Encoding", "name family channels target_rate summary encode fold",
                      defaults=(None,))


def intensities(darkness):
    """Darkness scaled so every picture has the same total, clipped to [0, 1].

    Used as a firing chance per step. Without it a big filled shape would send
    many more spikes than a thin outline and one set of weights can't fit both.
    """
    darkness = np.atleast_2d(darkness)
    total = darkness.sum(axis=1, keepdims=True)
    return np.clip(darkness * settings.SPIKE_BUDGET / np.maximum(total, 1e-9), 0.0, 1.0)
