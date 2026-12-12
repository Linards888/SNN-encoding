"""Text views of training runs: summaries, bar charts, tables, weight maps.

Used by simple_snn.py (prints them after training) and snn_stats.py (lets you
browse them). Every view is a list of lines, and a line is a list of
(text, style) pieces. A style is a mix of: red green yellow blue magenta cyan
bold dim reverse. to_text() turns lines into coloured terminal text.
"""

import os
import sys

import numpy as np

from spike_encodings import ENCODINGS, pixel_view

PARTIAL = "▏▎▍▌▋▊▉"
SHADES = " ░▒▓█"
ANSI = {"bold": "1", "dim": "2", "reverse": "7", "red": "31", "green": "32",
        "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36"}


# ---------- small helpers ----------
def bar(frac, width, style=""):
    """A horizontal bar for a fraction 0..1, as pieces: [filled, empty]."""
    frac = min(max(float(frac), 0.0), 1.0)
    cells = frac * width
    full = int(cells)
    part = int((cells - full) * 8)
    filled = "█" * full + (PARTIAL[part - 1] if part and full < width else "")
    return [(filled, style), ("░" * (width - len(filled)), "dim")]


def grade(acc, chance):
    """Colour for an accuracy: green = good, yellow = so-so, red = poor (given chance level)."""
    better = (acc - chance) / max(1.0 - chance, 1e-9)
    return "green" if better >= 0.75 else "yellow" if better >= 0.45 else "red"


def duration(seconds):
    """42 s, 3 m 12 s, 1 h 05 m."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} m {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} m"


def copy_label(run):
    """'2/4' for copy 2 of 4, '' when the run was trained alone."""
    return f"{run['copy']}/{run['copies']}" if run.get("copies", 1) > 1 else ""


def live(run):
    from results import is_live
    return is_live(run)


def mixups(run):
    """[(real shape, guessed shape, how many times)], biggest first."""
    shapes, conf = run["shapes"], run["confusion"]
    found = [(shapes[i], shapes[j], conf[i][j]) for i in range(len(shapes))
             for j in range(len(shapes)) if i != j and conf[i][j]]
    return sorted(found, key=lambda m: -m[2])


def to_text(lines, color=None):
    """Lines of (text, style) pieces -> one string, coloured when printing to a terminal."""
    if color is None:
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    out = []
    for line in lines:
        parts = []
        for text, style in line:
            codes = [ANSI[s] for s in style.split() if s in ANSI]
            parts.append(f"\033[{';'.join(codes)}m{text}\033[0m" if color and codes else text)
        out.append("".join(parts))
    return "\n".join(out)


def show(lines):
    print(to_text(lines), flush=True)


# ---------- views of one run ----------
def summary_lines(run, width=80):
    s, chance = run["settings"], run["chance"]
    w = max(10, min(40, width - 30))
    test_style = grade(run["test_acc"], chance)
    lines = [
        [("Encoding    ", "dim"), (run["encoding"], "bold cyan"),
         (f"  ({run['family']})  ", "dim"), (run["summary"], "")],
        [("Shapes      ", "dim"), (f"{len(run['shapes'])}: " + ", ".join(run["shapes"]), "")],
        [("Trained     ", "dim"), (f"{run['time']}  ·  {s['epochs']} epochs on "
                                    f"{s['train']} pictures  ·  {duration(run['seconds'])}", "")],
    ]
    if run.get("copies", 1) > 1:
        lines.append([("Copy        ", "dim"), (f"{run['copy']} of {run['copies']}", "bold"),
                      ("  (every copy started with slightly different random weights)", "dim")])
    if live(run):
        lines.append([("Status      ", "dim"), ("● still learning", "bold green"),
                      ("  (numbers update after every epoch)", "dim")])
    lines += [
        [],
        [("Test accuracy   ", "bold"), *bar(run["test_acc"], w, test_style),
         (f" {run['test_acc']:6.1%}", "bold " + test_style), ("  on new pictures", "dim")],
        [("Train accuracy  ", ""), *bar(run["train_acc"], w, "cyan"),
         (f" {run['train_acc']:6.1%}", "cyan"), ("  on pictures it learned from", "dim")],
        [("Random guess    ", ""), *bar(chance, w, "dim"), (f" {chance:6.1%}", "dim")],
    ]
    gap = (run["train_acc"] - run["test_acc"]) * 100
    lines.append([("Overfitting     ", ""),
                  (f"{gap:.1f} points", "green" if gap < 5 else "yellow" if gap < 15 else "red"),
                  ("  (train minus test: how much it memorised instead of learned)", "dim")])
    lines += [
        [],
        [("Spikes", "bold")],
        [("  input spikes per picture   ", "dim"), (f"{run['in_spikes']:8.0f}", "")],
        [("  output spikes per picture  ", "dim"), (f"{run['out_spikes']:8.1f}", ""),
         (f"   (winning neuron: {run['winner_spikes']:.1f})", "dim")],
        [("  pictures with no output    ", "dim"), (f"{run['silent']:8.0%}", ""),
         ("   (decided by the tie-break)", "dim")],
        [],
        [("Most mixed-up shapes", "bold"), ("  (real → guessed)", "dim")],
    ]
    per_shape = run["settings"]["test"] / len(run["shapes"])
    top = mixups(run)[:5]
    if not top:
        lines.append([("  none, every test picture was right", "green")])
    for real, guess, n in top:
        lines.append([(f"  {real:>10s} → {guess:<10s}", ""),
                      (f"{n:4d}", "red" if n >= 0.15 * per_shape else "yellow"),
                      (" times", "dim")])
    return lines


def chart_lines(series, chance, width=80, height=13):
    """A line chart of accuracies per epoch. series: [(values, style)], a value may be None.

    The last series is drawn on top. Long histories are squeezed to fit the width.
    """
    n = max([len(v) for v, _ in series] + [1])
    values = [x for v, _ in series for x in v if x is not None] + [chance]
    lo, hi = max(0.0, np.floor(min(values) * 10) / 10), 1.0
    step = max(1, min(6, (width - 16) // max(n - 1, 1)))
    cols = max(1, min((n - 1) * step + 1, width - 16))
    grid = [[(" ", "")] * cols for _ in range(height)]

    def row_of(v):
        return min(height - 1, max(0, int(round((hi - v) / (hi - lo) * (height - 1)))))

    def x_of(i):
        return int(round(i * (cols - 1) / max(n - 1, 1)))

    for x in range(cols):                                  # random-guess line
        grid[row_of(chance)][x] = ("┄", "dim")
    for values, style in series:
        points = [(x_of(i), v) for i, v in enumerate(values) if v is not None]
        for (x0, v0), (x1, v1) in zip(points, points[1:]):
            for x in range(x0 + 1, x1):
                grid[row_of(v0 + (v1 - v0) * (x - x0) / (x1 - x0))][x] = ("·", style)
        for x, v in points:
            grid[row_of(v)][x] = ("●", style)

    lines = []
    for r in range(height):
        value = hi - r * (hi - lo) / (height - 1)
        label = f"{value:5.0%} ┤" if r % 3 == 0 or r == height - 1 else "      │"
        lines.append([(label, "dim")] + grid[r])
    axis = list(" " * cols)
    axis[0] = "1"
    last = str(n)
    if cols > len(last) + 1:
        axis[cols - len(last):] = last
    lines.append([("      └" + "─" * cols, "dim")])
    lines.append([("       " + "".join(axis), "dim"), ("  epoch", "dim")])
    return lines


def learning_lines(run, width=80, height=13):
    hist = run.get("history") or []
    if not hist:
        return [[("no epoch finished yet", "dim")]]
    n, chance = len(hist), run["chance"]
    train = [h["train"] for h in hist]
    test = [h.get("test") for h in hist]
    lines = [[("Accuracy after each epoch", "bold")], []]
    lines += chart_lines([(train, "cyan"), (test, "yellow")], chance, width, height)
    lines.append([])
    lines.append([("● train", "cyan"), ("    ● test (new pictures)", "yellow"),
                  ("    ┄ random guess", "dim")])
    lines.append([])
    lines.append([(f"{'epoch':>6s} {'train':>8s} {'test':>8s} {'time':>8s}", "bold")])
    best = max(range(n), key=lambda i: test[i] if test[i] is not None else -1)
    for i, h in enumerate(hist):
        t = h.get("test")
        line = [(f"{h['epoch']:6d} ", ""), (f"{h['train']:8.1%} ", "cyan")]
        line.append((f"{t:8.1%}" if t is not None else f"{'-':>8s}",
                     grade(t, chance) if t is not None else "dim"))
        line.append((f" {h['seconds']:6.1f} s", "dim"))
        if i == best and t is not None:
            line.append(("  ← best test", "bold"))
        lines.append(line)
    return lines


def confusion_lines(run, width=80):
    shapes, conf = run["shapes"], np.array(run["confusion"])
    cw = 7
    lines = [[("Which shape was guessed for each real shape (test pictures)", "bold")], [],
             [(" " * 12 + "guessed as →", "dim")],
             [(f"{'real ↓':>11s} ", "dim"), *[(f"{s[:6]:>{cw}s}", "bold") for s in shapes],
              (f"{'right':>9s}", "bold")]]
    for i, name in enumerate(shapes):
        total = conf[i].sum()
        row = [(f"{name:>11s} ", "bold")]
        for j in range(len(shapes)):
            c = int(conf[i, j])
            if i == j:
                style = "green bold"
            elif c == 0:
                style = "dim"
            elif c >= 0.15 * total:
                style = "red bold"
            else:
                style = "yellow"
            row.append((f"{c if c else '·':>{cw}}", style))
        acc = conf[i, i] / max(total, 1)
        row.append((f"{acc:9.1%}", grade(acc, run["chance"])))
        lines.append(row)
    lines += [[],
              [("rows = the real shape, columns = what the network guessed", "dim")],
              [("green", "green"), (" = right   ", "dim"), ("red", "red"),
               (" = big mix-up (15%+ of the row)   ", "dim"), ("yellow", "yellow"),
               (" = a few   · = never", "dim")]]
    return lines


def shapes_lines(run, width=80):
    shapes, conf, chance = run["shapes"], np.array(run["confusion"]), run["chance"]
    w = max(10, min(30, width - 60))
    rows = []
    for i, name in enumerate(shapes):
        acc = conf[i, i] / max(conf[i].sum(), 1)
        wrong = conf[i].copy()
        wrong[i] = 0
        j = int(wrong.argmax())
        note = (f"  most often mistaken for {shapes[j]} ({wrong[j]}×)" if wrong[j]
                else "  never wrong")
        style = grade(acc, chance)
        rows.append((acc, [(f"{name:>10s} ", "bold"), *bar(acc, w, style),
                           (f" {acc:6.1%}", style), (note, "dim")]))
    rows.sort(key=lambda r: -r[0])
    return [[("How often each shape is recognised (test pictures), best first", "bold")],
            []] + [r[1] for r in rows]


def weights_lines(run, width=80):
    path = os.path.join(run["dir"], "weights.npz")
    if not os.path.exists(path):
        return [[("weights.npz is missing for this run", "red")]]
    w = pixel_view(run["encoding"], np.load(path)["weights"])
    size = int(round(np.sqrt(w.shape[1])))
    limit = np.abs(w).max() or 1.0
    maps = w.reshape(-1, size, size)
    half = size // 2
    maps = (maps[:, 0:2 * half:2] + maps[:, 1:2 * half:2]) / 2   # 2 pixel rows -> 1 text row
    per_row = max(1, (width + 3) // (size + 3))
    lines = [[("What each output neuron listens for:  ", "bold"), ("█", "blue"),
              (" excites it   ", "dim"), ("█", "red"), (" calms it   ", "dim"),
              ("(solid = strong, faint = weak)", "dim")], []]
    for start in range(0, len(maps), per_row):
        group = range(start, min(start + per_row, len(maps)))
        lines.append([(f"{run['shapes'][k][:size]:^{size}}   ", "bold") for k in group])
        for r in range(maps.shape[1]):
            line = []
            for k in group:
                for v in maps[k, r]:
                    level = min(4, int(np.sqrt(abs(v) / limit) * 5))
                    line.append((SHADES[level], "blue" if v > 0 else "red"))
                line.append(("   ", ""))
            lines.append(line)
        lines.append([])
    return lines


SETTING_NOTES = {
    "train": "training pictures", "test": "test pictures (new ones)",
    "epochs": "passes over the training pictures", "lr": "learning rate",
    "steps": "time steps per picture", "seed": "seed for pictures and spikes",
    "size": "pictures shrunk to size x size", "decay": "membrane leak per step",
    "threshold": "potential that makes a neuron fire",
    "spike_budget": "input spikes per step (rate codes)", "batch": "pictures per weight change",
    "max_epochs": "epoch limit (0 = until stopped by hand)",
    "copies": "copies of the same network that learned together",
    "start_noise": "size of the random starting weights",
}


def settings_lines(run, width=80):
    lines = [[("Settings this run was trained with", "bold")], []]
    for key, value in run["settings"].items():
        lines.append([(f"{key:>13s}  ", "bold"), (f"{value!s:<10s}", "cyan"),
                      (f"  {SETTING_NOTES.get(key, '')}", "dim")])
    lines += [[], [("Run id   ", "dim"), (run["id"], "")],
              [("Folder   ", "dim"), (run["dir"], "")]]
    return lines


# ---------- views of many runs ----------
def runs_lines(runs, selected=None, width=80):
    w = max(8, min(24, width - 78))
    lines = [[(f"  {'when':16s}  {'encoding':10s} {'copy':>5s} {'epochs':>6s}  "
               f"{'test accuracy':{w + 8}s}  run id", "bold")]]
    for i, r in enumerate(runs):
        on = i == selected
        style = grade(r["test_acc"], r["chance"])
        lines.append([("› " if on else "  ", "bold cyan"),
                      (f"{r['time']:16s}  ", "reverse" if on else ""),
                      (f"{r['encoding']:10s}", "reverse bold" if on else "bold"),
                      (f" {copy_label(r):>5s} {r['settings']['epochs']:6d}  ",
                       "reverse" if on else ""),
                      *bar(r["test_acc"], w, style), (f" {r['test_acc']:6.1%}", style),
                      ("  ● live" if live(r) else "        ", "bold green"),
                      (f"  {r['id']}", "dim")])
    return lines


def latest_per_encoding(runs):
    """For each encoding, the best copy of its newest training; best test accuracy first."""
    from results import find_run
    rows = [find_run(runs, name) for name in dict.fromkeys(r["encoding"] for r in runs)]
    return sorted(rows, key=lambda r: -r["test_acc"])


def group_lines(runs, width=80):
    """A table of runs trained together (copies and/or encodings), best first."""
    runs = sorted(runs, key=lambda r: -r["test_acc"])
    w = max(10, min(30, width - 50))
    lines = [[(f"  {'':3s}{'network':14s} {'epochs':>6s}  {'test (new pictures)':{w + 8}s}"
               f" {'train':>7s}", "bold")]]
    for i, r in enumerate(runs):
        style = grade(r["test_acc"], r["chance"])
        name = r["encoding"] + (f" #{r['copy']}" if r.get("copies", 1) > 1 else "")
        lines.append([(f"  {i + 1:<3d}", "dim"), (f"{name:14s}", "bold"),
                      (f" {r['settings']['epochs']:6d}  ", ""),
                      *bar(r["test_acc"], w, style), (f" {r['test_acc']:6.1%}", style),
                      (f" {r['train_acc']:7.1%}", "cyan")])
    spread = {}
    for r in runs:
        spread.setdefault(r["encoding"], []).append(r["test_acc"])
    spread = {k: v for k, v in spread.items() if len(v) > 1}
    if spread:
        lines += [[], [("How far apart the copies ended up (best - worst test accuracy):", "bold")]]
        for name, accs in spread.items():
            gap = (max(accs) - min(accs)) * 100
            lines.append([(f"  {name:12s}", ""), (f"{gap:5.1f} points", "yellow" if gap > 3 else "green"),
                          (f"   ({len(accs)} copies, average {np.mean(accs):.1%})", "dim")])
    return lines


def compare_lines(rows, selected=None, width=80):
    w = max(10, min(30, width - 66))
    lines = [[("Newest training of each encoding (its best copy), best first", "bold")], [],
             [(f"  {'encoding':10s} {'family':10s} {'shapes':>6s}  "
               f"{'test (new pictures)':{w + 8}s} {'train':>7s} {'spikes/pic':>11s}  when",
               "bold")]]
    for i, r in enumerate(rows):
        on = i == selected
        style = grade(r["test_acc"], r["chance"])
        lines.append([("› " if on else "  ", "bold cyan"),
                      (f"{r['encoding']:10s}", "reverse bold" if on else "bold"),
                      (f" {r['family']:10s} {len(r['shapes']):6d}  ", "reverse" if on else ""),
                      *bar(r["test_acc"], w, style), (f" {r['test_acc']:6.1%}", style),
                      (f" {r['train_acc']:7.1%}", "cyan"), (f" {r['in_spikes']:11.0f}", ""),
                      (f"  {r['time']}", "dim")])
    shape_counts = {len(r["shapes"]) for r in rows}
    if len(shape_counts) > 1:
        lines += [[], [("careful: these runs used different numbers of shapes, "
                        "so the scores aren't directly comparable", "yellow")]]
    return lines


# every tab of the one-run view, in order: (title, function)
TABS = [("Summary", summary_lines), ("Learning", learning_lines), ("Mix-ups", confusion_lines),
        ("Shapes", shapes_lines), ("Weights", weights_lines), ("Settings", settings_lines)]
