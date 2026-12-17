"""Population coding: several neurons per pixel, each likes a different darkness.

Each pixel gets one neuron for every value in CENTRES. A neuron fires most
(MAX_RATE) when the pixel's darkness is close to its favourite value, and
less the further away it is (a bell curve of width WIDTH). Together the
group says how dark the pixel is. Your skin and eyes use groups like this,
for example colour-sensitive cones.

The neuron that likes 0.0 fires for every white pixel, which is a LOT of
spikes on a mostly white picture, so SKIP_WHITE leaves it out.

Neurons: 16,384 per group, groups side by side. Neuron i of group k is
index k * 16384 + i.

encode(darkness, steps, rng)
  darkness  NumPy array (pictures, 16384): 0.0 = white ... 1.0 = black
  steps     number of time steps
  rng       NumPy random generator (use it for anything random)
  returns   spikes, (steps, pictures, 16384 * groups) of True/False

Run it on its own:
  python encodings/population.py                 a test picture
  python encodings/population.py triangle.png    your own picture
"""

import numpy as np

SIZE = 128   # pictures are SIZE x SIZE pixels
NAME = "Population coding"

CENTRES = np.linspace(0, 1, 5)   # favourite darkness of each neuron: 0, .25, .5, .75, 1
WIDTH = 0.08                     # how picky each neuron is (smaller = pickier)
MAX_RATE = 0.3                   # chance per step at its favourite darkness
SKIP_WHITE = True                # drop the neuron that likes white


def encode(darkness, steps, rng):
    centres = CENTRES[1:] if SKIP_WHITE else CENTRES
    d = np.clip(darkness, 0, 1)[:, None, :]                       # (pictures, 1, pixels)
    rates = MAX_RATE * np.exp(-((d - centres[None, :, None]) ** 2) / (2 * WIDTH ** 2))
    rates = rates.reshape(len(darkness), -1)                      # groups side by side
    return rng.random((steps,) + rates.shape, dtype=np.float32) < rates


# ---------- try it on its own ----------
STEPS = 50


def test_picture():
    """A disc that is black in the middle and fades to grey, with a thin black ring around it."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot(x - SIZE / 2, y - SIZE / 2)
    picture = np.where(r < 40, 1 - r / 55, 0.0)
    picture[np.abs(r - 50) < 1.5] = 1.0
    return picture.astype(np.float32).ravel()


def load_picture(path):
    from PIL import Image
    image = Image.open(path).convert("L").resize((SIZE, SIZE))
    return 1 - np.asarray(image, dtype=np.float32).ravel() / 255


def show(darkness, spikes, save_to=None):
    import matplotlib
    if save_to:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = spikes[:, 0, :]
    steps, n = s.shape
    groups = n // (SIZE * SIZE)
    fig, ax = plt.subplots(1, 4, figsize=(8 + 4 * groups, 4.8),
                           gridspec_kw={"width_ratios": [1, 1.3, groups, 1]})
    ax[0].imshow(darkness.reshape(SIZE, SIZE), cmap="gray_r", vmin=0, vmax=1)
    ax[0].set_title("the picture (darkness)")

    t, i = np.nonzero(s)
    if len(t) > 30000:                       # only draw 30,000 dots, it's just a picture
        keep = np.random.default_rng(0).choice(len(t), 30000, replace=False)
        t, i = t[keep], i[keep]
    ax[1].scatter(t, i, s=1, c="k", linewidths=0)
    ax[1].set(title="every spike", xlabel="time step", ylabel="input neuron",
              xlim=(-1, steps), ylim=(0, n))

    counts = s.sum(axis=0).reshape(groups, SIZE, SIZE)
    image = ax[2].imshow(np.hstack(list(counts)), cmap="viridis")
    fig.colorbar(image, ax=ax[2], shrink=0.75)
    ax[2].set_title("how many times each neuron fired" +
                    (f"\n({groups} groups of neurons side by side)" if groups > 1 else ""))

    first = np.where(s.any(axis=0), s.argmax(axis=0), np.nan).reshape(groups, SIZE, SIZE)
    image = ax[3].imshow(np.fmin.reduce(first, axis=0), cmap="plasma", vmin=0, vmax=steps - 1)
    fig.colorbar(image, ax=ax[3], shrink=0.75)
    ax[3].set_title("time step of each pixel's first spike\n(white = never fired)")

    for a in (ax[0], ax[2], ax[3]):
        a.set_xticks([])
        a.set_yticks([])
    for a in ax:
        a.title.set_fontsize(9)
    fig.suptitle(f"{NAME}: {n:,} input neurons, {int(s.sum()):,} spikes in {steps} steps")
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    save_to = args[args.index("--save") + 1] if "--save" in args else None
    pictures = [a for a in args if not a.startswith("--") and a != save_to]
    darkness = load_picture(pictures[0]) if pictures else test_picture()

    spikes = np.asarray(encode(darkness[None, :], STEPS, np.random.default_rng(0)))
    print(f"{NAME}: {spikes.shape[2]:,} input neurons, {int(spikes.sum()):,} spikes "
          f"in {STEPS} steps (about {spikes.sum() / STEPS:.0f} per step)")
    show(darkness, spikes, save_to)
