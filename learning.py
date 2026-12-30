"""Learning: nudging the weights after every batch of pictures.

The correct output neuron should fire the encoding's target number of spikes
and the others none. Each weight changes by

    learning rate * (wanted spikes - actual spikes) * (how much its input fired)

so inputs that were active get stronger links to the right neuron and weaker
links to neurons that fired by mistake.

A Learner is one network. A CopyGroup is all the copies of one encoding:
they learn one batch at a time together, so the groups of the different
encodings can take turns and be stopped whenever you like. See live.py.
"""

import time

import numpy as np
import torch

import backend
import settings
from network import run_network, score
from spike_encodings import ENCODINGS, encode


def wanted_spikes(encoding, steps):
    """How many spikes the correct output neuron should fire while learning."""
    return max(1.0, ENCODINGS[encoding].target_rate * steps)


class Learner:
    """One network: its weights, its order of pictures and its progress.

    The learning itself is done by the CopyGroup it belongs to.
    """

    def __init__(self, encoding, train_xy, n_classes, rng, lr=settings.LR,
                 steps=settings.STEPS, noise=settings.START_NOISE, copy=1, copies=1):
        self.encoding, self.rng, self.lr, self.steps = encoding, rng, lr, steps
        self.copy, self.copies = copy, copies
        self.x, self.y = train_xy
        inputs = self.x.shape[1] * ENCODINGS[encoding].channels
        # every copy gets its own random starting weights, so they all start a bit differently
        # (a tensor on backend.DEVICE, the GPU when there is one)
        self.w = backend.tensor(rng.normal(0.0, noise, (n_classes, inputs)) if noise > 0
                                else np.zeros((n_classes, inputs)))
        self.goal = wanted_spikes(encoding, steps)
        self.history = []           # one entry per finished epoch
        self.order = np.arange(0)
        self.pos = 0                # pictures done in this epoch
        self.seen = self.right = 0  # live accuracy on the pictures of this epoch
        self.seconds = 0.0          # time spent learning in this epoch (its share of its group's)
        self.run = None             # the saved run (results.save_run) once saved

    @property
    def weights(self):
        """The weights as a NumPy array (outputs, inputs), for saving and pictures."""
        return backend.numpy(self.w)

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

    def finish_epoch(self, train_acc, test_acc):
        """Record a finished epoch with its measured accuracies."""
        entry = {"epoch": len(self.history) + 1, "seconds": self.seconds,
                 "train": train_acc, "test": test_acc, "live_train": self.live_train}
        self.history.append(entry)
        return entry


class CopyGroup:
    """All the copies of one encoding, learning side by side in one go.

    The copies share nothing but the work: each keeps its own weights, its own
    order of pictures and its own score. One copy is too small a job to keep a
    graphics card busy, so their batches are stacked and done together:
    weights (copies, outputs, inputs), spikes (steps, copies, pictures, inputs).
    """

    def __init__(self, learners):
        first = learners[0]
        self.learners, self.encoding = learners, first.encoding
        self.lr, self.steps, self.goal = first.lr, first.steps, first.goal
        self.x = backend.tensor(first.x)                       # shared by all copies
        self.y = torch.as_tensor(first.y, device=backend.DEVICE)
        self.w = torch.stack([l.w for l in learners])          # (copies, outputs, inputs)
        for i, l in enumerate(learners):
            l.w = self.w[i]             # each copy's weights are its slice of the stack
        self.gen = backend.generator(first.rng)                # random numbers for the spikes

        self.order = None               # every copy's order of pictures this epoch, on DEVICE
        # how many pictures each copy guessed right (row 0) and saw (row 1) this
        # epoch: counted on DEVICE and copied to the CPU without waiting, so the
        # live score on screen can be a few batches behind (both rows equally)
        self.right = torch.zeros((2, len(learners)), dtype=torch.long, device=backend.DEVICE)
        self.right_cpu = torch.zeros((2, len(learners)), dtype=torch.long,
                                     pin_memory=backend.DEVICE.type == "cuda")
        # on a GPU a full batch is recorded once as a CUDA graph and then
        # replayed: one command instead of hundreds of small ones (see step())
        self.use_graph = backend.DEVICE.type == "cuda"
        self.graph = None
        self.pos = torch.zeros((), dtype=torch.long, device=backend.DEVICE)  # pos, on DEVICE
        self.cols = backend.arange(settings.BATCH)

    @property
    def epoch_done(self):
        return all(l.epoch_done for l in self.learners)

    def step(self):
        """Every copy learns from its next batch. Returns how many pictures they used in all.

        It never waits for the GPU (except at the end of an epoch): Python
        queues the work and goes on to the next group while the GPU computes.
        Waiting would leave the GPU idle while Python prepares the next batch.
        """
        started = time.time()
        pos = self.learners[0].pos
        assert all(l.pos == pos for l in self.learners), "copies must start their epochs together"
        if pos == 0:                    # new epoch: send the copies' orders over once
            order = torch.as_tensor(np.stack([l.order for l in self.learners]),
                                    device=backend.DEVICE)
            if self.order is None or self.order.shape != order.shape:
                self.order, self.graph = order, None
            else:
                self.order.copy_(order)   # same place in memory, so a recorded graph still works
            self.right.zero_()
            self.pos.zero_()
        batch = min(settings.BATCH, len(self.learners[0].order) - pos)
        if batch == settings.BATCH and self.use_graph:
            if self.graph is None:
                self._record()
            self.graph.replay()          # the whole batch, all copies, in one go
        else:                           # the smaller last batch, or on the CPU
            self._learn_all(batch)
        for l in self.learners:
            l.pos += batch
        # the last batch of an epoch waits, so the epoch's score is complete
        self.right_cpu.copy_(self.right, non_blocking=not self.epoch_done)
        for l, right, seen in zip(self.learners, *self.right_cpu.tolist()):
            l.right, l.seen = right, seen
            l.seconds += (time.time() - started) / len(self.learners)
        return batch * len(self.learners)

    def _record(self):
        """Record one full batch as a CUDA graph (self.graph).

        A CUDA graph is a recording of GPU work that can be replayed with a
        single command. The recording uses the same tensors every time (the
        weights, the order, the position self.pos on the GPU), so replaying it
        learns from the next batch. The random numbers still change every time.
        This batch is first done the normal way, on a side stream, which sets
        everything up that the recording needs.
        """
        global _GRAPH_MEMORY
        w_before, right_before = self.w.clone(), self.right.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._learn_all(settings.BATCH)
            self.pos.sub_(settings.BATCH)      # undo the move: the recording does this batch again...
            self.w.copy_(w_before)             # ...so put the weights and score back too
            self.right.copy_(right_before)
        torch.cuda.current_stream().wait_stream(side)
        if _GRAPH_MEMORY is None:       # every group's recording shares one memory pool
            _GRAPH_MEMORY = torch.cuda.graph_pool_handle()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=_GRAPH_MEMORY, capture_error_mode="thread_local"):
            self._learn_all(settings.BATCH)

    def _learn_all(self, batch):
        """Every copy learns from the next `batch` pictures, then the position moves on."""
        # do that many copies at once that it fits in memory
        per_part = max(1, settings.CHUNK // settings.BATCH)
        for first in range(0, len(self.learners), per_part):
            self._learn(slice(first, first + per_part), batch)
        self.pos.add_(batch)
        self.right[1].add_(batch)

    def _learn(self, part, batch):
        """The copies in `part` (a slice) learn from the next `batch` pictures of their order."""
        idx = self.order[part][:, self.pos + self.cols[:batch]]   # (copies, batch)
        copies = idx.shape[0]
        y = self.y[idx]
        spikes = encode(self.x[idx.flatten()], self.steps, self.gen, self.encoding)
        spikes = spikes.reshape(self.steps, copies, batch, -1)
        w = self.w[part]                # a view: changing w changes the copies' weights
        counts, peak = run_network(w, spikes)                  # (copies, batch, outputs)
        self.right[0, part] += (score(counts, peak).argmax(dim=2) == y).sum(dim=1)
        wanted = torch.zeros_like(counts)
        wanted.scatter_(2, y[..., None], self.goal)            # the right neuron should fire goal times
        error = (wanted - counts) / self.goal * 0.5
        # how much each input fired, scaled so every picture and every
        # encoding gives the same total (keeps one learning rate for all)
        drive = spikes.sum(dim=0)
        drive = drive / drive.sum(dim=2, keepdim=True).clamp_min(1e-9) * settings.SPIKE_BUDGET
        w += self.lr * error.transpose(1, 2) @ drive / batch


_GRAPH_MEMORY = None


def make_groups(learners):
    """Put the learners of the same encoding together, in the order they first appear."""
    groups = {}
    for l in learners:
        groups.setdefault(l.encoding, []).append(l)
    return [CopyGroup(g) for g in groups.values()]
