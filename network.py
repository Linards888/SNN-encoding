"""The spiking neurons: one leaky integrate-and-fire (LIF) output neuron per shape.

Every output neuron has a membrane potential v. Each step v leaks a little
(v *= DECAY), then every input spike adds that connection's weight. When v
reaches THRESHOLD the neuron fires a spike and v resets to 0.

The answer is the neuron that fired the most spikes. A tie (common with
one-spike encodings) goes to the neuron whose potential got highest.
"""

import numpy as np

import settings
from spike_encodings import encode


def run_network(weights, spikes, record=False):
    """Simulate the output neurons.

    weights: (outputs, inputs). spikes: (steps, pictures, inputs).
    Returns spike counts (pictures, outputs) and the highest potential each
    neuron reached, plus the output spikes and potentials over time when
    record=True.
    """
    steps, batch, _ = spikes.shape
    v = np.zeros((batch, weights.shape[0]))
    counts = np.zeros_like(v)
    peak = np.full_like(v, -np.inf)
    out_spikes, potentials = [], []
    for t in range(steps):
        v = v * settings.DECAY + spikes[t] @ weights.T     # leak, then add input
        np.maximum(peak, v, out=peak)
        fired = v >= settings.THRESHOLD
        counts += fired
        if record:
            potentials.append(v.copy())
            out_spikes.append(fired.copy())
        v[fired] = 0.0                                     # reset neurons that fired
    if record:
        return counts, peak, np.array(out_spikes), np.array(potentials)
    return counts, peak


def score(counts, peak):
    """Most spikes wins; ties go to the neuron whose potential got highest."""
    return counts + 0.5 * np.tanh(peak / settings.THRESHOLD)


def predict(weights, darkness, steps, rng, encoding):
    """Guess the shape of each picture. Returns (guesses, spike counts)."""
    darkness = np.atleast_2d(darkness)
    counts = np.zeros((len(darkness), weights.shape[0]))
    scores = np.zeros_like(counts)
    for start in range(0, len(darkness), settings.CHUNK):
        part = slice(start, start + settings.CHUNK)
        c, peak = run_network(weights, encode(darkness[part], steps, rng, encoding))
        counts[part], scores[part] = c, score(c, peak)
    return scores.argmax(axis=1), counts


def accuracy(weights, pictures, labels, steps, rng, encoding):
    guesses, _ = predict(weights, pictures, steps, rng, encoding)
    return float((guesses == labels).mean())
