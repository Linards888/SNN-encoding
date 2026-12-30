"""Picture files (PNG) of a trained network, made with matplotlib."""

import numpy as np

import backend
import settings
from network import run_network, score
from spike_encodings import encode, pixel_view


def plot_weights(weights, shapes, path, encoding):
    """What each output neuron listens for, one 32x32 map per shape."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    weights = pixel_view(encoding, weights)
    size = int(round(np.sqrt(weights.shape[1])))
    cols = min(4, len(shapes))
    rows = -(-len(shapes) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    limit = np.abs(weights).max()
    for ax, w, name in zip(axes.flat, weights, shapes):
        ax.imshow(w.reshape(size, size), cmap="bwr_r", vmin=-limit, vmax=limit)
        ax.set_title(name)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"What each output neuron listens for ({encoding} encoding)\n"
                 "(blue = excites it, red = calms it)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_raster(weights, darkness, label, shapes, steps, rng, path, encoding):
    """One picture going through the network: input spikes, output spikes, potentials."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spikes = encode(darkness, steps, rng, encoding)
    counts, peak, out_spikes, potentials = run_network(weights, spikes, record=True)
    guess = int(score(counts, peak)[0].argmax())
    spikes, counts, out_spikes, potentials = (backend.numpy(a) for a in
                                              (spikes, counts, out_spikes, potentials))
    size = int(round(np.sqrt(darkness.size)))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2),
                             gridspec_kw={"width_ratios": [1, 1.6, 1.6, 1.6]})
    axes[0].imshow(darkness.reshape(size, size), cmap="gray_r", vmin=0, vmax=1)
    axes[0].set_title(f"input: {shapes[label]}" if label is not None else "input")
    axes[0].axis("off")

    t, neuron = np.nonzero(spikes[:, 0, :])
    axes[1].scatter(t, neuron, s=2, c="k")
    axes[1].set(title=f"input spikes, {encoding} encoding", xlabel="time step",
                ylabel="input neuron", xlim=(-1, steps))

    t, neuron = np.nonzero(out_spikes[:, 0, :])
    axes[2].scatter(t, neuron, s=25, marker="|", c="tab:blue")
    axes[2].set_yticks(range(len(shapes)), [f"{s} ({int(c)})" for s, c in zip(shapes, counts[0])])
    axes[2].set(title=f"output spikes  ->  guess: {shapes[guess]}", xlabel="time step",
                xlim=(-1, steps), ylim=(-0.5, len(shapes) - 0.5))

    for i, name in enumerate(shapes):
        axes[3].plot(potentials[:, 0, i], lw=1.5 if i == guess else 0.8,
                     label=name, alpha=1.0 if i == guess else 0.5)
    axes[3].axhline(settings.THRESHOLD, color="k", ls="--", lw=0.8)
    axes[3].set(title="membrane potential (dashed = threshold)", xlabel="time step")
    axes[3].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return guess, counts[0]
