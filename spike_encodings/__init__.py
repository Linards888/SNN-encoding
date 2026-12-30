"""All the ways to turn a picture into spikes, one file per encoding.

A spiking network only understands spikes, so a picture's darkness values
have to be turned into spike trains first:

  rate.py        fires at random, more often the darker it is (Poisson)
  regular.py     fires like a clock, faster the darker it is
  burst.py       fires bursts every 10 steps, longer when darker
  phase.py       8 binary digits of darkness, early digits worth more
  ttfs.py        one spike; the darker, the sooner (time to first spike)
  rank.py        one spike; pixels take turns, darkest first (rank order)
  population.py  4 neurons per pixel, each tuned to a darkness
  delta.py       picture jiggles; ON/OFF neurons fire where it changes
  direct.py      no spikes: darkness fed in as a steady current

To add an encoding: copy one of these files, change it, and add it to the
list below.
"""

import backend
from . import burst, delta, direct, phase, population, rank, rate, regular, ttfs
from .common import Encoding, intensities

ENCODINGS = {m.ENCODING.name: m.ENCODING for m in
             (rate, regular, burst, phase, ttfs, rank, population, delta, direct)}


def encode(darkness, steps, rng, name):
    """Turn darkness values into input spikes shaped (steps, pictures, inputs).

    darkness: NumPy array or tensor. rng: a NumPy or torch random generator.
    The spikes come back as a tensor on backend.DEVICE (the GPU when there is one).
    """
    d = backend.tensor(darkness)
    if d.dim() == 1:
        d = d[None]
    return ENCODINGS[name].encode(d, steps, backend.generator(rng))


def pixel_view(name, weights):
    """Fold weights (outputs, inputs) back to one value per pixel for pictures."""
    fold = ENCODINGS[name].fold
    return fold(weights) if fold else weights


def describe():
    lines = [f"{'name':10s}  {'family':10s}  {'inputs/pixel':>12s}  what a pixel does"]
    for e in ENCODINGS.values():
        lines.append(f"{e.name:10s}  {e.family:10s}  {e.channels:12d}  {e.summary}")
    return "\n".join(lines)
