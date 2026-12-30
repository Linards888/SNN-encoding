"""Phase coding (weighted spikes).

The intensity is written as a PHASE_BITS-bit binary number. Every PHASE_BITS
steps the pixel sends those bits one per step, biggest first, and a spike at
phase k is worth 2**-(k+1) of a full spike (times PHASE_BITS, so it drives as
hard as `rate`). The spikes are graded, not just 0 or 1.
"""

import torch

import backend
from .common import Encoding, intensities

PHASE_BITS = 8


def encode(darkness, steps, gen):
    r = intensities(darkness)
    level = torch.round(r * (2 ** PHASE_BITS - 1)).long()
    phase = backend.arange(steps) % PHASE_BITS
    bit = (level[None] >> (PHASE_BITS - 1 - phase)[:, None, None]) & 1
    worth = PHASE_BITS * 0.5 ** (phase + 1)
    return (bit * worth[:, None, None]).float()


ENCODING = Encoding("phase", "temporal", 1, 0.5,
                    f"{PHASE_BITS} binary digits of darkness per {PHASE_BITS} steps, "
                    "early digits worth more", encode)
