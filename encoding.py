"""YOUR PART: turn pixels into spikes.

simple_snn.py calls encode() for every batch of pictures and feeds whatever it
returns into the network. Write the inside of encode() below.

What you get
  darkness   NumPy array, shape (pictures, 16384), float32.
             One row per picture, one number per pixel:
             0.0 = white ... 1.0 = black.
             Pixel (x, y) of picture p is darkness[p, y * 128 + x],
             or use  darkness.reshape(-1, 128, 128)[p, y, x].
  steps      how many time steps the network runs for (50 unless you use --steps).
  rng        a NumPy random generator. Use it for anything random
             (rng.random(...), rng.integers(...), ...) instead of np.random,
             so the same --seed gives the same run.

What you give back
  spikes     NumPy array, shape (steps, pictures, 16384), only 0s and 1s.
             spikes[t, p, i] = 1 means input neuron i of picture p fires at
             time step t. A bool array (True/False) uses the least memory.

Tips
  - The network learns whatever your spikes look like, but a pixel that never
    spikes can't teach it anything.
  - Roughly 20 to 300 spikes per time step per picture works well. Far fewer
    and the output neurons hear almost nothing; far more is slow.
  - simple_snn.py checks what you return and tells you if the shape or the
    values are wrong.
"""

import numpy as np


def encode(darkness, steps, rng):
    raise NotImplementedError("write your encoder in encoding.py")
