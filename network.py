"""The spiking neurons: one leaky integrate-and-fire (LIF) output neuron per shape.

Every output neuron has a membrane potential v. Each step v leaks a little
(v *= DECAY), then every input spike adds that connection's weight. When v
reaches THRESHOLD the neuron fires a spike and v resets to 0.

The answer is the neuron that fired the most spikes. A tie (common with
one-spike encodings) goes to the neuron whose potential got highest.
"""

import torch

import backend
import settings
from spike_encodings import encode


def run_network(weights, spikes, record=False):
    """Simulate the output neurons.

    weights: (outputs, inputs). spikes: (steps, pictures, inputs). Either can
    be a NumPy array or a tensor; the work runs on backend.DEVICE.
    Several networks at once: weights (copies, outputs, inputs) and spikes
    (steps, copies, pictures, inputs) give counts (copies, pictures, outputs).
    Returns spike counts (pictures, outputs) and the highest potential each
    neuron reached, plus the output spikes and potentials over time when
    record=True, all as tensors.
    """
    weights, spikes = backend.tensor(weights), backend.tensor(spikes)
    # the input never depends on the outputs, so the current every input
    # brings in can be worked out for all steps at once: one big multiply
    current = spikes @ weights.transpose(-1, -2)          # (steps, [copies,] pictures, outputs)
    v = torch.zeros_like(current[0])
    potentials, out_spikes = [], []
    # as few operations per step as possible: on a GPU every operation has a
    # fixed start-up cost, which is bigger than the work for these small arrays
    for t in range(len(current)):
        v = torch.add(current[t], v, alpha=settings.DECAY)    # leak, then add input
        fired = v >= settings.THRESHOLD
        potentials.append(v)
        out_spikes.append(fired)
        v = v.masked_fill(fired, 0.0)                      # reset neurons that fired
    potentials, out_spikes = torch.stack(potentials), torch.stack(out_spikes)
    counts = out_spikes.sum(dim=0, dtype=current.dtype)
    peak = potentials.amax(dim=0)                          # highest potential each neuron reached
    if record:
        return counts, peak, out_spikes, potentials
    return counts, peak


def score(counts, peak):
    """Most spikes wins; ties go to the neuron whose potential got highest."""
    return counts + 0.5 * torch.tanh(peak / settings.THRESHOLD)


def predict(weights, darkness, steps, rng, encoding):
    """Guess the shape of each picture. Returns (guesses, spike counts) as NumPy arrays."""
    weights, darkness = backend.tensor(weights), backend.tensor(darkness)
    if darkness.dim() == 1:
        darkness = darkness[None]
    gen = backend.generator(rng)
    counts = torch.zeros((len(darkness), weights.shape[0]), device=backend.DEVICE)
    scores = torch.zeros_like(counts)
    for start in range(0, len(darkness), settings.CHUNK):
        part = slice(start, start + settings.CHUNK)
        c, peak = run_network(weights, encode(darkness[part], steps, gen, encoding))
        counts[part], scores[part] = c, score(c, peak)
    return backend.numpy(scores.argmax(dim=1)), backend.numpy(counts)


def accuracy(weights, pictures, labels, steps, rng, encoding):
    guesses, _ = predict(weights, pictures, steps, rng, encoding)
    return float((guesses == labels).mean())
