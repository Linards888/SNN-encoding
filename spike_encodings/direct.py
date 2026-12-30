"""Direct (current) coding: no input spikes at all.

The intensity is fed in as a steady current every step. Many SNNs use this
for their first layer, so it is a good baseline to compare the real spike
codes against.
"""

from .common import Encoding, intensities


def encode(darkness, steps, gen):
    r = intensities(darkness)
    return r.expand((steps,) + r.shape)       # the same values every step, without copying


ENCODING = Encoding("direct", "analog", 1, 0.5,
                    "no spikes: darkness fed in as a steady current every step", encode)
