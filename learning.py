"""Learning: nudging the weights after every batch of pictures.

The correct output neuron should fire the encoding's target number of spikes
and the others none. Each weight changes by

    learning rate * (wanted spikes - actual spikes) * (how much its input fired)

so inputs that were active get stronger links to the right neuron and weaker
links to neurons that fired by mistake.

A Learner is one network that learns one batch at a time, so many of them
(copies of the same network, or different encodings) can take turns and be
stopped whenever you like. See live.py.
"""

import time

import numpy as np

import settings
from network import run_network, score
from spike_encodings import ENCODINGS, encode


def wanted_spikes(encoding, steps):
    """How many spikes the correct output neuron should fire while learning."""
    return max(1.0, ENCODINGS[encoding].target_rate * steps)


class Learner:
    """One network learning on the training pictures, one batch per step()."""

    def __init__(self, encoding, train_xy, n_classes, rng, lr=settings.LR,
                 steps=settings.STEPS, noise=settings.START_NOISE, copy=1, copies=1):
        self.encoding, self.rng, self.lr, self.steps = encoding, rng, lr, steps
        self.copy, self.copies = copy, copies
        self.x, self.y = train_xy
        inputs = self.x.shape[1] * ENCODINGS[encoding].channels
        # every copy gets its own random starting weights, so they all start a bit differently
        self.weights = rng.normal(0.0, noise, (n_classes, inputs)) if noise > 0 \
            else np.zeros((n_classes, inputs))
        self.goal = wanted_spikes(encoding, steps)
        self.history = []           # one entry per finished epoch
        self.order = np.arange(0)
        self.pos = 0                # pictures done in this epoch
        self.seen = self.right = 0  # live accuracy on the pictures of this epoch
        self.seconds = 0.0          # time spent learning in this epoch
        self.run = None             # the saved run (results.save_run) once saved

    @property
    def name(self):
        return f"{self.encoding} #{self.copy}" if self.copies > 1 else self.encoding

    @property
    def epoch_done(self):
        return self.pos >= len(self.order)

    @property
    def progress(self):
        """How far through the current epoch, 0..1."""
        return self.pos / max(len(self.order), 1)

    @property
    def live_train(self):
        """Fraction of this epoch's pictures it guessed right just before learning from them."""
        return self.right / self.seen if self.seen else None

    def start_epoch(self):
        self.order = self.rng.permutation(len(self.x))
        self.pos = self.seen = self.right = 0
        self.seconds = 0.0

    def step(self):
        """Learn from one batch. Returns how many pictures it used."""
        started = time.time()
        idx = self.order[self.pos:self.pos + settings.BATCH]
        self.pos += len(idx)
        spikes = encode(self.x[idx], self.steps, self.rng, self.encoding)
        counts, peak = run_network(self.weights, spikes)
        self.right += int((score(counts, peak).argmax(axis=1) == self.y[idx]).sum())
        self.seen += len(idx)
        wanted = np.zeros_like(counts)
        wanted[np.arange(len(idx)), self.y[idx]] = self.goal
        error = (wanted - counts) / self.goal * 0.5
        # how much each input fired, scaled so every picture and every
        # encoding gives the same total (keeps one learning rate for all)
        drive = spikes.sum(axis=0)
        drive = drive / np.maximum(drive.sum(axis=1, keepdims=True), 1e-9) * settings.SPIKE_BUDGET
        self.weights += self.lr * error.T @ drive / len(idx)
        self.seconds += time.time() - started
        return len(idx)

    def finish_epoch(self, train_acc, test_acc):
        """Record a finished epoch with its measured accuracies."""
        entry = {"epoch": len(self.history) + 1, "seconds": self.seconds,
                 "train": train_acc, "test": test_acc, "live_train": self.live_train}
        self.history.append(entry)
        return entry
