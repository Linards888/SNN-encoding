"""A spiking neural network (SNN) that learns to recognise 20 shapes, plus "unknown".

Before it can run, write your encoder in encoding.py (how pixels become spikes).

Run:
  python simple_snn.py                    learn with a live window, until you stop it
  python simple_snn.py --neuron alif      try another neuron type: if, lif, alif, izhikevich
  python simple_snn.py --fresh            forget the saved network and start again
  python simple_snn.py --predict my.png   show what the network thinks of one picture
  python simple_snn.py --help             every option

Keys in the window
  space        pause / carry on
  + / -        learning rate up / down
  s            save the network now
  q            stop (closing the window or Ctrl+C in the terminal also stops)
It always saves when it stops, and carries on from there next time.

How it works
  1. Pictures: snn_shapes.py draws a random one of 21 classes (20 shapes and
     "unknown"). Classes come in random order, but no class ever gets
     MAX_LEAD or more pictures ahead of another.
  2. The network's view: the shape is cut out with a square around it and
     scaled to fill the 128x128 picture, so it is centred and always the same
     size (--raw turns this off). That gives 16,384 darkness values,
     0 = white and 1 = black.
  3. Encoding: your encode() in encoding.py turns those into spikes over
     STEPS time steps. Each pixel is one input neuron.
  4. Output neurons: 21 of them, one per class. Each is wired to all 16,384
     inputs, one weight per wire. Every step each output neuron adds up the
     weights of the inputs that just spiked, and the neuron type
     (see NEURON_TYPES) decides when it fires.
  5. Answer: the output neuron that fired the most wins.
  6. Learning: see learn().
"""

import argparse
import os
import sys
import time
from collections import deque

try:
    import numpy as np
except ImportError:
    sys.exit("NumPy is not installed for this Python. Run:  python -m pip install numpy")
from PIL import Image

import encoding
import snn_shapes
from shape_seeds import child_seed, parse_seed

CLASSES = snn_shapes.CLASSES
IMAGE_SIZE = snn_shapes.IMAGE_SIZE
N_INPUTS = IMAGE_SIZE * IMAGE_SIZE
WEIGHTS_FILE = "snn_weights.npz"

STEPS = 50              # time steps each picture is shown for
BATCH = 32              # pictures per weight update
LEARNING_RATE = 4.0     # how big each weight nudge is
TARGET_RATE = 0.2       # the right neuron should fire on this share of the steps
IZH_TARGET_RATE = 0.06  # Izhikevich neurons can't fire that fast, so they aim lower
MAX_LEAD = 30           # no class may get this many pictures ahead of another
ACCURACY_WINDOW = 1000  # the accuracy shown is over this many recent pictures

# neuron settings
THRESHOLD = 1.0         # IF, LIF, ALIF fire when the potential reaches this
DECAY = 0.9             # LIF, ALIF: potential kept each step (0.9 = loses 10%)
ADAPT_JUMP = 0.5        # ALIF: threshold rise after each spike
ADAPT_DECAY = 0.95      # ALIF: how slowly that rise wears off
IZH_A, IZH_B, IZH_C, IZH_D = 0.02, 0.2, -65.0, 8.0  # Izhikevich "regular spiking"
IZH_GAIN = 20.0         # Izhikevich: turns summed weights into input current
IZH_PEAK = 30.0         # Izhikevich: spike when the voltage reaches this (mV)

NEURON_TYPES = {
    "if": "integrate-and-fire: adds up input, never forgets",
    "lif": "leaky integrate-and-fire: adds up input, slowly forgets",
    "alif": "adaptive LIF: like LIF, but each spike raises its threshold for a while",
    "izhikevich": "Izhikevich: two equations that copy a real neuron's voltage curve",
}


# ---------- terminal colours ----------
# Colours are ANSI escape codes: text like "\033[32m" that the terminal reads
# as "switch to green" instead of printing it, and "\033[0m" switches back.
# Windows 10 and 11 understand them once "virtual terminal" mode is on, and
# running any command through os.system switches it on.
if os.name == "nt":
    os.system("")
USE_COLOUR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
         "blue": "34", "magenta": "35", "cyan": "36"}


def paint(text, *styles):
    if not USE_COLOUR or not styles:
        return str(text)
    return "\033[" + ";".join(CODES[s] for s in styles) + "m" + str(text) + "\033[0m"


def score_colour(fraction):
    return "green" if fraction >= 0.6 else "yellow" if fraction >= 0.3 else "red"


# ---------- pictures ----------
class FairPicker:
    """Random class order where no class gets MAX_LEAD or more pictures ahead."""

    def __init__(self, rng, counts=None, max_lead=MAX_LEAD):
        self.rng = rng
        self.max_lead = max_lead
        self.counts = np.zeros(len(CLASSES), int) if counts is None else np.array(counts)

    def next(self):
        allowed = np.flatnonzero(self.counts + 1 - self.counts.min() < self.max_lead)
        pick = int(self.rng.choice(allowed))
        self.counts[pick] += 1
        return pick


def network_view(image, centre=True):
    """Picture -> 16,384 darkness values (0 white, 1 black) of a 128x128 view."""
    grey = image.convert("L")
    if centre:
        ys, xs = np.nonzero(np.asarray(grey) < 245)
        if len(xs):
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 3
            margin = max(grey.size)                        # white border, so the
            padded = Image.new("L", (grey.width + 2 * margin,   # square never runs
                                     grey.height + 2 * margin), 255)  # off the edge
            padded.paste(grey, (margin, margin))
            grey = padded.crop(tuple(round(v + margin) for v in
                                     (cx - half, cy - half, cx + half, cy + half)))
    if grey.size != (IMAGE_SIZE, IMAGE_SIZE):
        grey = grey.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return 1.0 - np.asarray(grey, dtype=np.float32).ravel() / 255.0


def make_batch(first_number, count, picker, master, centre):
    views = np.empty((count, N_INPUTS), np.float32)
    labels = np.empty(count, int)
    infos = []
    for k in range(count):
        labels[k] = picker.next()
        image, info = snn_shapes.make_picture(child_seed(master, first_number + k),
                                              CLASSES[labels[k]])
        views[k] = network_view(image, centre)
        infos.append(info)
    return views, labels, infos


# ---------- encoding (your part lives in encoding.py) ----------
_encoder_checked = False


def encode(views, steps, rng):
    global _encoder_checked
    try:
        spikes = encoding.encode(views, steps, rng)
    except NotImplementedError:
        sys.exit(paint("\nencoding.py is still empty.", "bold", "yellow") +
                 "\nWrite encode() there to turn pixels into spikes, then run this again.")
    spikes = np.asarray(spikes)
    if not _encoder_checked:
        want = (steps, len(views), N_INPUTS)
        if spikes.shape != want:
            sys.exit(paint("encode() gave back the wrong shape: ", "red") +
                     f"{spikes.shape}, but it should be (steps, pictures, pixels) = {want}")
        if spikes.dtype != bool and not np.isin(spikes, (0, 1)).all():
            sys.exit(paint("encode() gave back values other than 0 and 1.", "red") +
                     " Spikes are either there (1) or not (0).")
        per_step = spikes.sum() / (steps * len(views))
        print(paint(f"encoder ok: about {per_step:.0f} input spikes per time step per picture",
                    "dim"))
        _encoder_checked = True
    return spikes.astype(bool, copy=False)


# ---------- neurons ----------
def run_network(weights, spikes, neuron):
    """Show a batch of spike trains to the output neurons.

    weights: (outputs, inputs). spikes: (steps, pictures, inputs).
    Returns spike counts (pictures, outputs), plus every output spike and
    every potential over time, both (steps, pictures, outputs).
    """
    steps, batch, _ = spikes.shape
    n_out = weights.shape[0]
    wires = weights.T.astype(np.float32)
    rest = IZH_C if neuron == "izhikevich" else 0.0
    v = np.full((batch, n_out), rest, np.float32)      # potential of each neuron
    extra = np.zeros_like(v)          # ALIF: threshold rise / Izhikevich: recovery u
    if neuron == "izhikevich":
        extra[:] = IZH_B * rest
    out_spikes = np.zeros((steps, batch, n_out), bool)
    potentials = np.zeros((steps, batch, n_out), np.float32)

    for t in range(steps):
        current = spikes[t].astype(np.float32) @ wires   # sum of weights that spiked
        if neuron == "if":
            v = v + current
            fired = v >= THRESHOLD
        elif neuron == "lif":
            v = v * DECAY + current
            fired = v >= THRESHOLD
        elif neuron == "alif":
            v = v * DECAY + current
            fired = v >= THRESHOLD + extra
            extra = extra * ADAPT_DECAY + ADAPT_JUMP * fired
        else:  # izhikevich, two half-steps of 0.5 ms like the original paper's code
            u, i_in = extra, current * IZH_GAIN
            for _ in range(2):
                v = v + 0.5 * (0.04 * v * v + 5 * v + 140 - u + i_in)
                v = np.clip(v, -100.0, IZH_PEAK)
            extra = u + IZH_A * (IZH_B * v - u)
            fired = v >= IZH_PEAK
        potentials[t] = v
        out_spikes[t] = fired
        if neuron == "izhikevich":
            v[fired] = IZH_C
            extra[fired] += IZH_D
        else:
            v[fired] = 0.0                                 # reset after a spike
    return out_spikes.sum(axis=0), out_spikes, potentials


def guesses_from(counts, potentials):
    """Most spikes wins; on a tie, the neuron that was closest to firing."""
    tie_break = 0.001 * np.tanh(potentials.mean(axis=0) / 10)
    return (counts + tie_break).argmax(axis=1)


# ---------- learning ----------
def learn(weights, in_rate, out_rate, labels, lr, target=TARGET_RATE):
    """Nudge every weight a little so the right neuron fires more and the others less.

    For each picture and each output neuron:
        wanted  = target (TARGET_RATE) for the right neuron, 0 for all the others
        error   = wanted - how often it actually fired
                  (+ means "fire more", - means "fire less", 0 means "fine")
    Each wire from input pixel i to that neuron then changes by
        lr * error * (how often pixel i fired) / (how busy all the inputs were)
    so only pixels that took part get changed, the size of the change follows
    the size of the mistake, and the last part keeps the nudge the same size
    whatever encoder you write. The changes from all pictures in the batch are
    averaged and added once.
    """
    wanted = np.zeros_like(out_rate)
    wanted[np.arange(len(labels)), labels] = target
    error = wanted - out_rate                                   # (pictures, outputs)
    busy = (in_rate ** 2).sum(axis=1, keepdims=True) + 1e-6     # (pictures, 1)
    weights += lr * (error.T @ (in_rate / busy)) / len(labels)


# ---------- saving ----------
def save(path, state):
    tmp = path + ".saving.npz"
    np.savez(tmp, weights=state["weights"], classes=np.array(CLASSES),
             seen=state["seen"], picker_counts=state["picker"].counts,
             history_x=np.array(state["history_x"]), history_y=np.array(state["history_y"]),
             neuron=state["neuron"], lr=state["lr"])
    os.replace(tmp, path)


def load(path):
    saved = np.load(path)
    if "classes" not in saved.files or list(saved["classes"]) != CLASSES or saved["weights"].shape != (len(CLASSES), N_INPUTS):
        return None
    return {k: saved[k] for k in saved.files}


# ---------- the live window ----------
class LiveWindow:
    def __init__(self, title):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.keys = []
        self.closed = False
        plt.ion()
        fig = self.fig = plt.figure(title, figsize=(15.5, 8.8))
        gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.42, wspace=0.32,
                              left=0.05, right=0.98, top=0.9, bottom=0.06)
        n = len(CLASSES)

        self.ax_pic = fig.add_subplot(gs[0, 0])
        self.pic = self.ax_pic.imshow(np.zeros((IMAGE_SIZE, IMAGE_SIZE)), cmap="gray_r",
                                      vmin=0, vmax=1)
        self.ax_pic.set_xticks([]), self.ax_pic.set_yticks([])

        self.ax_in = fig.add_subplot(gs[0, 1])
        self.in_dots = self.ax_in.scatter([], [], s=1, c="k", linewidths=0)
        self.ax_in.set(title="input spikes (one row per pixel)", xlabel="time step",
                       ylabel="input neuron", ylim=(0, N_INPUTS))

        self.ax_out = fig.add_subplot(gs[0, 2])
        self.out_dots = self.ax_out.scatter([], [], s=30, marker="|", c="tab:blue")
        self.ax_out.set(xlabel="time step", ylim=(n - 0.5, -0.5))

        self.ax_v = fig.add_subplot(gs[0, 3])
        self.v_lines = [self.ax_v.plot([], [], lw=0.8)[0] for _ in range(n)]
        self.v_threshold = self.ax_v.axhline(THRESHOLD, color="k", ls="--", lw=0.8)
        self.ax_v.set(title="potential (blue = guess, green = right)",
                      xlabel="time step")

        self.ax_acc = fig.add_subplot(gs[1, 0])
        self.acc_line, = self.ax_acc.plot([], [], c="tab:blue")
        self.ax_acc.axhline(1 / n, color="gray", ls=":", lw=1)
        self.ax_acc.set(title=f"accuracy over the last {ACCURACY_WINDOW} pictures",
                        xlabel="pictures seen", ylim=(0, 1))
        self.ax_acc.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")

        self.ax_cls = fig.add_subplot(gs[1, 1])
        self.bars = self.ax_cls.barh(range(n), np.zeros(n))
        self.ax_cls.set_yticks(range(n), CLASSES, fontsize=7)
        self.ax_cls.set(xlim=(0, 1), ylim=(n - 0.5, -0.5))
        self.ax_cls.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")

        self.ax_w = fig.add_subplot(gs[1, 2:])
        self.cols = 7
        rows = -(-n // self.cols)
        self.mosaic = self.ax_w.imshow(np.zeros((rows * IMAGE_SIZE, self.cols * IMAGE_SIZE)),
                                       cmap="bwr_r", vmin=-1, vmax=1)
        for k, name in enumerate(CLASSES):
            r, c = divmod(k, self.cols)
            self.ax_w.text(c * IMAGE_SIZE + 3, r * IMAGE_SIZE + 3, name, fontsize=7,
                           va="top", ha="left", color="k",
                           bbox=dict(fc="white", alpha=0.7, lw=0, pad=1))
        for r in range(1, rows):
            self.ax_w.axhline(r * IMAGE_SIZE - 0.5, color="k", lw=0.5)
        for c in range(1, self.cols):
            self.ax_w.axvline(c * IMAGE_SIZE - 0.5, color="k", lw=0.5)
        self.ax_w.set_xticks([]), self.ax_w.set_yticks([])
        self.ax_w.set_title("weights: what each output neuron listens for\n"
                            "blue = pushes it to fire, red = holds it back", fontsize=10)

        fig.canvas.mpl_connect("key_press_event", lambda e: self.keys.append(e.key))
        fig.canvas.mpl_connect("close_event", self._on_close)
        plt.show(block=False)

    def _on_close(self, _):
        self.closed = True

    def poll(self):
        """Let the window handle clicks and keys. Returns keys pressed since last time."""
        self.fig.canvas.flush_events()
        keys, self.keys = self.keys, []
        return keys

    def show(self, d):
        n = len(CLASSES)
        steps = d["out_spikes"].shape[0]
        right = d["label"] is None or d["label"] == d["guess"]

        self.pic.set_data(d["view"].reshape(IMAGE_SIZE, IMAGE_SIZE))
        heading = (f"real: {CLASSES[d['label']]}\n" if d["label"] is not None else "") + \
                  f"guess: {CLASSES[d['guess']]}"
        self.ax_pic.set_title(heading, color="tab:green" if right else "tab:red", fontsize=11)
        self.ax_pic.set_xlabel(d["info"], fontsize=7, wrap=True)

        t, i = np.nonzero(d["in_spikes"])
        if len(t) > 8000:                     # draw at most 8000 dots, it's only a picture
            keep = np.random.default_rng(0).choice(len(t), 8000, replace=False)
            t, i = t[keep], i[keep]
        self.in_dots.set_offsets(np.column_stack([t, i]) if len(t) else np.empty((0, 2)))
        self.ax_in.set_xlim(-1, steps)

        t, k = np.nonzero(d["out_spikes"])
        self.out_dots.set_offsets(np.column_stack([t, k]) if len(t) else np.empty((0, 2)))
        self.ax_out.set_xlim(-1, steps)
        counts = d["counts"]
        self.ax_out.set_yticks(range(n), [f"{c} {int(x)}" for c, x in zip(CLASSES, counts)],
                               fontsize=7)
        self.ax_out.set_title("output spikes (number = spike count)")

        x = np.arange(steps)
        for k, line in enumerate(self.v_lines):
            line.set_data(x, d["potentials"][:, k])
            if k == d["guess"]:
                line.set(color="tab:blue", lw=1.8, alpha=1, zorder=3)
            elif k == d["label"]:
                line.set(color="tab:green", lw=1.5, alpha=1, zorder=2)
            else:
                line.set(color="gray", lw=0.6, alpha=0.35, zorder=1)
        self.v_threshold.set_ydata([d["threshold"]] * 2)
        self.ax_v.relim()
        self.ax_v.autoscale_view()

        if len(d["history_x"]):
            self.acc_line.set_data(d["history_x"], d["history_y"])
            self.ax_acc.set_xlim(0, max(d["history_x"][-1], 1))

        self.ax_cls.set_title(d["bars_title"])
        for bar, value in zip(self.bars, d["bars"]):
            bar.set_width(0 if np.isnan(value) else value)
            bar.set_color({"green": "tab:green", "yellow": "goldenrod",
                           "red": "tab:red"}[score_colour(0 if np.isnan(value) else value)])

        w = d["weights"]
        scale = np.abs(w).max(axis=1, keepdims=True) + 1e-12   # each tile its own scale
        tiles = (w / scale).reshape(n, IMAGE_SIZE, IMAGE_SIZE)
        mosaic = np.zeros_like(self.mosaic.get_array())
        for k in range(n):
            r, c = divmod(k, self.cols)
            mosaic[r * IMAGE_SIZE:(r + 1) * IMAGE_SIZE, c * IMAGE_SIZE:(c + 1) * IMAGE_SIZE] = tiles[k]
        self.mosaic.set_data(mosaic)

        self.fig.suptitle(d["status"], fontsize=12)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


# ---------- learning forever ----------
def status_line(state, accuracy, speed):
    acc = paint(f"{accuracy:6.1%}", "bold", score_colour(accuracy)) if accuracy is not None \
        else paint("   ...", "dim")
    return (f"{paint('pictures', 'dim')} {state['seen']:>9,}  "
            f"{paint('accuracy', 'dim')} {acc}  "
            f"{paint('lr', 'dim')} {state['lr']:.3g}  "
            f"{paint(f'{speed:.0f} pictures/s', 'dim')}")


def print_summary(per_class):
    print(paint("\naccuracy per class (its last 50 pictures)", "bold"))
    for name, results in zip(CLASSES, per_class):
        if not results:
            continue
        a = sum(results) / len(results)
        bar = "█" * round(a * 20) + paint("░" * (20 - round(a * 20)), "dim")
        print(f"  {name:>13s} {paint(bar, score_colour(a))} {a:5.0%}")


def learn_forever(args, master):
    state = {"weights": None, "seen": 0, "history_x": [], "history_y": [],
             "neuron": args.neuron, "lr": args.lr}
    counts = None
    saved = None if args.fresh or not os.path.exists(WEIGHTS_FILE) else load(WEIGHTS_FILE)
    if saved is not None:
        state.update(weights=saved["weights"].astype(np.float32), seen=int(saved["seen"]),
                     history_x=list(saved["history_x"]), history_y=list(saved["history_y"]))
        if args.lr is None:
            state["lr"] = float(saved["lr"])
        counts = saved["picker_counts"]
        print(paint(f"carrying on from {WEIGHTS_FILE}: {state['seen']:,} pictures seen so far",
                    "green"))
        if str(saved["neuron"]) != args.neuron:
            print(paint(f"note: these weights were learned with {saved['neuron']} neurons, "
                        f"now using {args.neuron}", "yellow"))
    else:
        if os.path.exists(WEIGHTS_FILE) and not args.fresh:
            print(paint(f"{WEIGHTS_FILE} is from an older version, starting fresh", "yellow"))
        print(paint("starting with a fresh network", "yellow"))
        state["weights"] = np.random.default_rng(master).normal(
            0, 0.001, (len(CLASSES), N_INPUTS)).astype(np.float32)
    if state["lr"] is None:
        state["lr"] = LEARNING_RATE

    rng = np.random.default_rng([master, state["seen"]])  # new randomness after each restart
    picker = state["picker"] = FairPicker(rng, counts, args.max_lead)
    recent = deque(maxlen=ACCURACY_WINDOW)
    per_class = [deque(maxlen=50) for _ in CLASSES]
    threshold = IZH_PEAK if args.neuron == "izhikevich" else THRESHOLD
    target = IZH_TARGET_RATE if args.neuron == "izhikevich" else TARGET_RATE

    print(paint(f"{len(CLASSES)} output neurons ({len(CLASSES) - 1} shapes + unknown), "
                f"{N_INPUTS:,} inputs, {args.neuron.upper()} neurons: "
                f"{NEURON_TYPES[args.neuron]}", "cyan"))
    if args.no_window:
        print(paint("Ctrl+C stops and saves", "dim"))
    else:
        print(paint("window keys: space = pause, +/- = learning rate, s = save, "
                    "q or close window = stop and save", "dim"))
        window = LiveWindow("Spiking network - learning")

    paused = False
    last_draw = last_print = last_save = time.time()
    seen_at_print = state["seen"]
    try:
        while True:
            if not args.no_window:
                if window.closed:
                    break
                keys = window.poll()
                if "q" in keys or "escape" in keys:
                    break
                if " " in keys:
                    paused = not paused
                    print(paint("paused" if paused else "carrying on", "magenta"))
                for k in keys:
                    if k in ("+", "="):
                        state["lr"] *= 1.5
                    elif k in ("-", "_"):
                        state["lr"] /= 1.5
                    if k in ("+", "=", "-", "_"):
                        print(paint(f"learning rate {state['lr']:.3g}", "magenta"))
                if "s" in keys:
                    save(WEIGHTS_FILE, state)
                    print(paint(f"saved to {WEIGHTS_FILE}", "green"))
                if paused:
                    time.sleep(0.05)
                    continue

            # 1-2. a batch of new pictures, as the network sees them
            views, labels, infos = make_batch(state["seen"], args.batch, picker, master,
                                              not args.raw)
            # 3. your encoder
            spikes = encode(views, args.steps, rng)
            # 4-5. run the output neurons, most spikes wins
            counts_out, out_spikes, potentials = run_network(state["weights"], spikes,
                                                             args.neuron)
            guesses = guesses_from(counts_out, potentials)
            # score the guesses BEFORE learning from these pictures: the network has
            # never seen them, so this is a fair test
            for label, guess in zip(labels, guesses):
                recent.append(guess == label)
                per_class[label].append(guess == label)
            # 6. learn
            in_rate = spikes.sum(axis=0, dtype=np.float32) / args.steps
            learn(state["weights"], in_rate, counts_out / args.steps, labels, state["lr"], target)
            state["seen"] += len(labels)

            accuracy = sum(recent) / len(recent)
            state["history_x"].append(state["seen"])
            state["history_y"].append(accuracy)
            if len(state["history_x"]) > 4000:          # keep the graph light
                state["history_x"] = state["history_x"][::2]
                state["history_y"] = state["history_y"][::2]

            now = time.time()
            if now - last_print > 5:
                speed = (state["seen"] - seen_at_print) / (now - last_print)
                print(status_line(state, accuracy if len(recent) >= 100 else None, speed))
                last_print, seen_at_print = now, state["seen"]
            if not args.no_window and now - last_draw > 0.4:
                window.show({
                    "view": views[0], "info": snn_shapes.describe(infos[0]),
                    "label": int(labels[0]), "guess": int(guesses[0]),
                    "counts": counts_out[0], "in_spikes": spikes[:, 0, :],
                    "out_spikes": out_spikes[:, 0, :], "potentials": potentials[:, 0, :],
                    "threshold": threshold, "weights": state["weights"],
                    "history_x": state["history_x"], "history_y": state["history_y"],
                    "bars": [sum(r) / len(r) if r else np.nan for r in per_class],
                    "bars_title": "accuracy per class (its last 50 pictures)",
                    "status": f"pictures seen {state['seen']:,}   ·   accuracy {accuracy:.1%}"
                              f"   ·   learning rate {state['lr']:.3g}   ·   "
                              f"{args.neuron.upper()} neurons",
                })
                last_draw = time.time()
            if now - last_save > 300:                      # safety save every 5 minutes
                save(WEIGHTS_FILE, state)
                last_save = now
            if args.stop_after and state["seen"] >= args.stop_after:
                break
    except KeyboardInterrupt:
        pass

    save(WEIGHTS_FILE, state)
    print_summary(per_class)
    print(paint(f"\nstopped after {state['seen']:,} pictures, saved to {WEIGHTS_FILE}", "green"))
    if not args.no_window and not window.closed:
        window.plt.close(window.fig)
    return state


# ---------- one picture ----------
def predict(args, master):
    if not os.path.exists(WEIGHTS_FILE) or (saved := load(WEIGHTS_FILE)) is None:
        sys.exit(paint(f"No trained network in {WEIGHTS_FILE} yet. "
                       "Run  python simple_snn.py  first.", "yellow"))
    neuron = str(saved["neuron"])
    rng = np.random.default_rng(master)
    view = network_view(Image.open(args.predict), not args.raw)
    spikes = encode(view[None, :], args.steps, rng)
    counts, out_spikes, potentials = run_network(saved["weights"], spikes, neuron)
    guess = int(guesses_from(counts, potentials)[0])

    print(paint(f"{args.predict}: looks like a {CLASSES[guess]}", "bold", "cyan"))
    order = np.argsort(-counts[0])[:5]
    top = max(counts[0].max(), 1)
    for k in order:
        bar = "█" * round(20 * counts[0][k] / top)
        print(f"  {CLASSES[k]:>13s} {paint(bar, 'blue')} {int(counts[0][k])} spikes")

    if args.no_window:
        return
    window = LiveWindow("Spiking network - one picture")
    window.show({
        "view": view, "info": args.predict, "label": None, "guess": guess,
        "counts": counts[0], "in_spikes": spikes[:, 0, :], "out_spikes": out_spikes[:, 0, :],
        "potentials": potentials[:, 0, :],
        "threshold": IZH_PEAK if neuron == "izhikevich" else THRESHOLD,
        "weights": saved["weights"], "history_x": list(saved["history_x"]),
        "history_y": list(saved["history_y"]),
        "bars": counts[0] / top, "bars_title": "spikes per output neuron (this picture)",
        "status": f"what the network thinks of {os.path.basename(args.predict)}",
    })
    window.plt.ioff()
    window.plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description="A spiking neural network that learns shapes.")
    p.add_argument("--neuron", choices=NEURON_TYPES, default="lif",
                   help="output neuron type (default lif)")
    p.add_argument("--steps", type=int, default=STEPS, help=f"time steps per picture ({STEPS})")
    p.add_argument("--batch", type=int, default=BATCH,
                   help=f"pictures per weight update ({BATCH})")
    p.add_argument("--lr", type=float, default=None,
                   help=f"learning rate (default {LEARNING_RATE}, or the saved one)")
    p.add_argument("--max-lead", type=int, default=MAX_LEAD,
                   help=f"no class gets this many pictures ahead ({MAX_LEAD})")
    p.add_argument("--seed", default="snn", help="seed for pictures and randomness")
    p.add_argument("--raw", action="store_true",
                   help="don't centre and scale the shape, use the picture as it is")
    p.add_argument("--fresh", action="store_true", help="ignore the saved network")
    p.add_argument("--predict", metavar="IMAGE", help="show what the network thinks of a picture")
    p.add_argument("--no-window", action="store_true", help="terminal only, no window")
    p.add_argument("--stop-after", type=int, metavar="N",
                   help="stop by itself after N pictures in total")
    args = p.parse_args(argv)

    master = parse_seed(args.seed)
    if args.predict:
        predict(args, master)
    else:
        learn_forever(args, master)


if __name__ == "__main__":
    main()
