"""Making the data: shape pictures -> darkness numbers the network can use.

shape_seeds.py draws the pictures. This file cuts the shape out, shrinks it to
SIZE x SIZE and turns every pixel into a darkness value (0 = white, 1 = black).
"""

import numpy as np
from PIL import Image

import settings
import shape_seeds


def image_to_darkness(image, size=settings.SIZE):
    """PIL image -> flat array of darkness values in [0, 1].

    The shape is first cut out with a square box around it, so it ends up
    centred and the same size whatever its place and size in the picture.
    Without this one layer of weights can't cope with shapes moving around.
    """
    grey = image.convert("L")
    ys, xs = np.nonzero(np.asarray(grey) < 225)        # pixels that are not white
    if len(xs):
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 2
        grey = grey.crop((round(cx - half), round(cy - half),
                          round(cx + half), round(cy + half)))
    grey = grey.resize((size, size), Image.BOX)
    return 1.0 - np.asarray(grey, dtype=np.float64).ravel() / 255.0


def load_picture(path, size=settings.SIZE):
    """A picture file -> darkness values."""
    return image_to_darkness(Image.open(path).convert("RGBA"), size)


def make_dataset(master_seed, count, shapes, size=settings.SIZE):
    """`count` pictures with labels, cycling through `shapes` so classes are balanced.

    Returns (pictures, labels): pictures is (count, size*size), labels is
    (count,) with the index of each picture's shape in `shapes`.
    """
    pictures = np.empty((count, size * size))
    labels = np.empty(count, dtype=int)
    for i in range(count):
        label = i % len(shapes)
        seed = shape_seeds.child_seed(master_seed, i)
        image, _, _ = shape_seeds.render(seed, shape=shapes[label])
        pictures[i] = image_to_darkness(image, size)
        labels[i] = label
    return pictures, labels
