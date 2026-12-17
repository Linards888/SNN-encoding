"""Shape pictures for the spiking network: 20 shapes, plus "unknown" shapes
that are none of them.

Every picture comes from a 64-bit seed, using the same random generator as
shape_seeds.py, so the same seed always draws the same picture.

Run:
  python snn_shapes.py               open a window with examples of every shape
  python snn_shapes.py --seed 7      different examples

What changes from picture to picture
  shape          one of SHAPES, or an unknown shape (splat, blob or scribble)
  size           MIN_SIZE to MAX_SIZE pixels from the centre to the furthest point
  rotation       any angle
  position       anywhere the whole shape still fits
  proportions    how long a rectangle is, how pointy a kite is, star points, ...
  style          outline, filled, partly filled (from the bottom up), striped
  fill amount    0% (outline) to 100% (filled); partly filled is 15% to 85%
  fill shade     how dark the inside is (0 = black ... 170 = mid grey)
  outline        1 to 5 pixels wide, solid or dashed, shade 0 to 90
"""

import argparse
import math

from PIL import Image, ImageChops, ImageDraw

from shape_seeds import Xoroshiro128pp, child_seed, parse_seed

IMAGE_SIZE = 128
SHAPES = ["circle", "ellipse", "semicircle", "crescent",
          "triangle", "square", "rectangle", "parallelogram", "rhombus",
          "trapezoid", "kite", "pentagon", "hexagon", "heptagon",
          "octagon", "nonagon", "decagon", "star", "arrow", "cross"]
UNKNOWN = "unknown"
CLASSES = SHAPES + [UNKNOWN]          # one output neuron for each of these

STYLES = ["outline", "filled", "partly filled", "striped"]
STYLE_CHANCES = [35, 25, 20, 20]      # out of 100
MIN_SIZE, MAX_SIZE = 10, 60           # so shapes are 20 to 120 pixels across
DASHED_CHANCE = 0.2
POLYGON_SIDES = {"pentagon": 5, "hexagon": 6, "heptagon": 7,
                 "octagon": 8, "nonagon": 9, "decagon": 10}


# ---------- outlines (around 0, 0, before sizing and turning) ----------
def arc(n, rx, ry, start, end, cx=0.0, cy=0.0):
    """n + 1 points along an ellipse from angle `start` to angle `end`, both ends included."""
    return [(cx + rx * math.cos(start + (end - start) * i / n),
             cy + ry * math.sin(start + (end - start) * i / n)) for i in range(n + 1)]


def regular(n, turn=0.0):
    return [(math.cos(turn + 2 * math.pi * i / n), math.sin(turn + 2 * math.pi * i / n))
            for i in range(n)]


def normalise(points):
    """Centre the points on their bounding box and scale the furthest one to 1."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    far = max(math.hypot(x - cx, y - cy) for x, y in points) or 1.0
    return [((x - cx) / far, (y - cy) / far) for x, y in points]


def unit_outline(rng, name):
    """Return (points, closed, details) for one shape. closed=False is an open line."""
    details = {}
    closed = True
    if name == "circle":
        pts = regular(64)
    elif name == "ellipse":
        ry = rng.uniform(0.35, 0.75)
        pts = [(x, y * ry) for x, y in regular(64)]
        details["height/width"] = ry
    elif name == "semicircle":
        pts = arc(40, 1, 1, math.pi, 2 * math.pi)
    elif name == "crescent":
        r, d = rng.uniform(0.7, 0.9), rng.uniform(0.35, 0.6)   # inner circle size and shift
        x = (1 - r * r + d * d) / (2 * d)                      # where the two circles cross
        y = math.sqrt(1 - x * x)
        a, b = math.atan2(y, x), math.atan2(y, x - d)
        pts = arc(40, 1, 1, a, 2 * math.pi - a) + arc(30, r, r, 2 * math.pi - b, b, cx=d)[1:-1]
    elif name == "triangle":
        turn = rng.uniform(0, 2 * math.pi)
        spare = [rng.random() for _ in range(3)]               # each corner gap >= 60 degrees
        gaps = [math.pi / 3 + math.pi * s / sum(spare) for s in spare]
        angles = [turn, turn + gaps[0], turn + gaps[0] + gaps[1]]
        pts = [(math.cos(t), math.sin(t)) for t in angles]
    elif name == "square":
        pts = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    elif name == "rectangle":
        h = rng.uniform(0.35, 0.75)
        pts = [(-1, -h), (1, -h), (1, h), (-1, h)]
        details["height/width"] = h
    elif name == "parallelogram":
        h, k = rng.uniform(0.4, 0.75), rng.uniform(0.3, 0.6)
        pts = [(-1 + k, -h), (1 + k, -h), (1 - k, h), (-1 - k, h)]
        details["slant"] = k
    elif name == "rhombus":
        w = rng.uniform(0.45, 0.8)
        pts = [(0, -1), (w, 0), (0, 1), (-w, 0)]
        details["width/height"] = w
    elif name == "trapezoid":
        top, h = rng.uniform(0.3, 0.7), rng.uniform(0.5, 0.9)
        pts = [(-top, -h), (top, -h), (1, h), (-1, h)]
        details["top/bottom"] = top
    elif name == "kite":
        w, s = rng.uniform(0.45, 0.75), rng.uniform(-0.65, -0.3)
        pts = [(0, -1), (w, s), (0, 1), (-w, s)]
    elif name in POLYGON_SIDES:
        pts = regular(POLYGON_SIDES[name])
    elif name == "star":
        points, inner = rng.randint(5, 8), rng.uniform(0.38, 0.55)
        pts = [(math.cos(math.pi * i / points) * (1 if i % 2 == 0 else inner),
                math.sin(math.pi * i / points) * (1 if i % 2 == 0 else inner))
               for i in range(2 * points)]
        details["points"] = points
    elif name == "arrow":
        s, h, t = rng.uniform(0.12, 0.25), rng.uniform(0.4, 0.6), rng.uniform(0.0, 0.35)
        pts = [(-1, -s), (t, -s), (t, -h), (1, 0), (t, h), (t, s), (-1, s)]
    elif name == "cross":
        a = rng.uniform(0.2, 0.35)
        pts = [(-a, -1), (a, -1), (a, -a), (1, -a), (1, a), (a, a),
               (a, 1), (-a, 1), (-a, a), (-1, a), (-1, -a), (-a, -a)]
    elif name == UNKNOWN:
        kind = rng.choice(["splat", "blob", "scribble"])
        details["kind"] = kind
        if kind == "splat":            # spiky random polygon
            n = rng.randint(7, 13)
            angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
            pts = [(math.cos(t) * r, math.sin(t) * r)
                   for t, r in zip(angles, (rng.uniform(0.3, 1.0) for _ in range(n)))]
        elif kind == "blob":           # lumpy round thing
            waves = [(k, rng.uniform(0, 0.12), rng.uniform(0, 2 * math.pi)) for k in range(2, 6)]
            big = rng.randint(0, 3)
            waves[big] = (waves[big][0], rng.uniform(0.15, 0.3), waves[big][2])
            pts = []
            for i in range(72):
                t = 2 * math.pi * i / 72
                r = 1 + sum(a * math.sin(k * t + p) for k, a, p in waves)
                pts.append((r * math.cos(t), r * math.sin(t)))
        else:                          # open zig-zag line
            pts = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(rng.randint(4, 8))]
            closed = False
    else:
        raise ValueError(f"unknown shape name: {name}")
    return normalise(pts), closed, details


# ---------- drawing ----------
def chance_pick(rng, items, chances):
    x = rng.random() * sum(chances)
    for item, c in zip(items, chances):
        x -= c
        if x < 0:
            return item
    return items[-1]


def dash_pieces(points, dash, gap):
    """Split a line through `points` into dashes."""
    pieces, piece = [], [points[0]]
    on, left = True, dash
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length, done = math.hypot(x1 - x0, y1 - y0), 0.0
        while length - done > left:
            done += left
            t = done / length
            p = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            if on:
                piece.append(p)
                pieces.append(piece)
            else:
                piece = [p]
            on = not on
            left = dash if on else gap
        left -= length - done
        if on:
            piece.append((x1, y1))
    if on and len(piece) > 1:
        pieces.append(piece)
    return pieces


def make_picture(seed, name=None):
    """Draw one picture. Returns (greyscale PIL image, info dict)."""
    rng = Xoroshiro128pp(seed)
    if name is None:
        name = rng.choice(CLASSES)
    unit, closed, details = unit_outline(rng, name)

    size = rng.uniform(MIN_SIZE, MAX_SIZE)
    turn = rng.uniform(0, 2 * math.pi)
    cx = rng.uniform(size + 3, IMAGE_SIZE - 4 - size)
    cy = rng.uniform(size + 3, IMAGE_SIZE - 4 - size)
    c, s = math.cos(turn), math.sin(turn)
    pts = [(cx + size * (x * c - y * s), cy + size * (x * s + y * c)) for x, y in unit]

    style = chance_pick(rng, STYLES, STYLE_CHANCES) if closed else "outline"
    width = rng.randint(1, 5)
    dashed = rng.random() < DASHED_CHANCE
    ink = rng.randint(0, 90)
    shade = rng.randint(0, 170)

    image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 255)
    fill_amount = 0.0
    if style != "outline":
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        if style == "filled":
            fill_amount = 1.0
        elif style == "partly filled":
            fill_amount = rng.uniform(0.15, 0.85)
            top, bottom = min(p[1] for p in pts), max(p[1] for p in pts)
            level = bottom - fill_amount * (bottom - top)
            below = Image.new("L", image.size, 0)
            ImageDraw.Draw(below).rectangle([0, level, IMAGE_SIZE, IMAGE_SIZE], fill=255)
            mask = ImageChops.multiply(mask, below)
        else:  # striped
            spacing = rng.randint(4, 9)
            line = rng.randint(1, max(1, spacing // 2))
            angle = rng.uniform(0, math.pi)
            fill_amount = line / spacing
            stripes = Image.new("L", image.size, 0)
            sd = ImageDraw.Draw(stripes)
            dx, dy = math.cos(angle), math.sin(angle)
            for o in range(-IMAGE_SIZE, IMAGE_SIZE, spacing):
                mx, my = IMAGE_SIZE / 2 - o * dy, IMAGE_SIZE / 2 + o * dx
                sd.line([(mx - 2 * IMAGE_SIZE * dx, my - 2 * IMAGE_SIZE * dy),
                         (mx + 2 * IMAGE_SIZE * dx, my + 2 * IMAGE_SIZE * dy)], fill=255, width=line)
            mask = ImageChops.multiply(mask, stripes)
            details["stripe spacing"] = spacing
        image.paste(shade, mask=mask)

    draw = ImageDraw.Draw(image)
    line_pts = pts + [pts[0]] if closed else pts
    if dashed:
        dash, gap = rng.uniform(4, 10), rng.uniform(3, 7)
        for piece in dash_pieces(line_pts, dash, gap):
            draw.line(piece, fill=ink, width=width, joint="curve")
    else:
        draw.line(line_pts, fill=ink, width=width, joint="curve")

    info = {"shape": name, "style": style, "fill amount": fill_amount,
            "fill shade": shade if style != "outline" else None,
            "outline width": width, "outline": "dashed" if dashed else "solid",
            "outline shade": ink, "size": round(2 * size),
            "rotation": round(math.degrees(turn)) % 360,
            "centre": (round(cx), round(cy)), **details}
    return image, info


def describe(info):
    """One short line about a picture."""
    parts = [info["shape"] + (f" ({info['kind']})" if "kind" in info else "")]
    if info["style"] == "partly filled":
        parts.append(f"{info['fill amount']:.0%} filled")
    else:
        parts.append(info["style"])
    parts.append(f"{info['outline width']}px {info['outline']} outline")
    parts.append(f"{info['size']}px across")
    parts.append(f"{info['rotation']}\N{DEGREE SIGN}")
    return ", ".join(parts)


# ---------- example sheet ----------
def main(argv=None):
    p = argparse.ArgumentParser(description="Show example pictures of every shape.")
    p.add_argument("--seed", default="examples", help="seed for the examples")
    p.add_argument("--per-shape", type=int, default=3, help="examples of each shape")
    p.add_argument("--save", metavar="FILE", help="save the sheet to a file instead of showing it")
    args = p.parse_args(argv)

    import matplotlib.pyplot as plt
    master = parse_seed(args.seed)
    n = args.per_shape
    cols = n * 3
    rows = -(-len(CLASSES) // 3)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.4))
    for ax in axes.flat:
        ax.axis("off")
    for k, name in enumerate(CLASSES):
        for j in range(n):
            image, _ = make_picture(child_seed(master, k * n + j), name)
            ax = axes[k // 3, (k % 3) * n + j]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(name, fontsize=7)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=100)
    else:
        plt.show()


if __name__ == "__main__":
    main()
