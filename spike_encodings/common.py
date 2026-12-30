"""Things every encoding shares."""

from collections import namedtuple

import settings

# Every encoding file makes one of these, called ENCODING:
#   name         short name (shown in the stats and used by --run)
#   family       what kind of code it is (rate, temporal, ...)
#   channels     input neurons per pixel
#   target_rate  how often the right output neuron should fire while learning
#                (0 means "aim for a single spike")
#   summary      one line saying what a pixel does
#   encode       encode(darkness, steps, gen) -> spikes (steps, pictures, inputs)
#                darkness is (pictures, pixels), 0 = white and 1 = black, as a
#                PyTorch tensor on backend.DEVICE (the GPU when there is one);
#                gen makes the random numbers (backend.rand)
#   fold         fold(weights) -> one weight per pixel, for pictures of the
#                weights (leave out when there is one input per pixel)
Encoding = namedtuple("Encoding", "name family channels target_rate summary encode fold",
                      defaults=(None,))


def intensities(darkness):
    """Darkness scaled so every picture has the same total, clipped to [0, 1].

    Used as a firing chance per step. Without it a big filled shape would send
    many more spikes than a thin outline and one set of weights can't fit both.
    """
    total = darkness.sum(dim=1, keepdim=True)
    return (darkness * settings.SPIKE_BUDGET / total.clamp_min(1e-9)).clamp(0.0, 1.0)
