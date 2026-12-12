"""Saving and loading training runs.

Every training run gets its own folder in results/:

  results/20261122-194512_ttfs/
      stats.json    all the numbers (accuracy per epoch, mix-ups, settings, ...)
      weights.npz   the trained weights, used by --predict
      stats.csv     the same numbers as CSV (open in a spreadsheet):
      history.csv     accuracy after every epoch
      confusion.csv   which shape was guessed for which (test pictures)
      weights.csv     every weight: one row per output neuron, one column per input
      weights.png   picture of the weights        (when plots are on)
      raster.png    one picture going through it  (when plots are on)

and the whole results/ folder gets two CSV files covering every run:

  results/all_runs.csv     one row per run (accuracies, spikes, settings, ...)
  results/all_epochs.csv   one row per run per epoch

snn_stats.py reads these folders to show the stats.
"""

import csv
import json
import os
import time

import numpy as np

import settings
from network import predict
from spike_encodings import encode


def evaluate(weights, encoding, shapes, train_xy, test_xy, steps, rng):
    """Test a trained network and collect its stats. Returns (stats, test guesses)."""
    test_x, test_y = test_xy
    guesses, counts = predict(weights, test_x, steps, rng, encoding)
    confusion = np.zeros((len(shapes), len(shapes)), dtype=int)
    np.add.at(confusion, (test_y, guesses), 1)
    train_guesses, _ = predict(weights, train_xy[0], steps, rng, encoding)
    sample = test_x[:50]
    stats = {
        "test_acc": float((guesses == test_y).mean()),
        "train_acc": float((train_guesses == train_xy[1]).mean()),
        "chance": 1.0 / len(shapes),
        "confusion": confusion.tolist(),                       # rows real, columns guess
        "in_spikes": float(encode(sample, steps, rng, encoding).sum() / len(sample)),
        "out_spikes": float(counts.sum(axis=1).mean()),
        "winner_spikes": float(counts[np.arange(len(guesses)), guesses].mean()),
        "silent": float((counts.sum(axis=1) == 0).mean()),     # no output spike at all
    }
    return stats, guesses


def save_run(stats, weights):
    """Write the run to its results/<run id>/ folder (a new one unless stats has an "id").

    Called again for the same run it overwrites it, which is how a run that is
    still learning keeps its stats up to date. Returns the stats with "id" and
    "dir" added.
    """
    os.makedirs(settings.RESULTS_DIR, exist_ok=True)
    run_id = stats.get("id")
    if not run_id:
        base = time.strftime("%Y%m%d-%H%M%S") + "_" + stats["encoding"]
        if stats.get("copies", 1) > 1:
            base += f"-{stats['copy']}"
        run_id, n = base, 1
        while os.path.exists(os.path.join(settings.RESULTS_DIR, run_id)):
            n += 1
            run_id = f"{base}.{n}"
    folder = os.path.join(settings.RESULTS_DIR, run_id)
    os.makedirs(folder, exist_ok=True)
    stats = {k: v for k, v in stats.items() if k != "dir"}
    stats.update(id=run_id, updated=time.time())
    # write to a temporary file first, so snn_stats.py never reads a half-written file
    with open(os.path.join(folder, "stats.tmp"), "w") as f:
        json.dump(stats, f, indent=1)
    os.replace(os.path.join(folder, "stats.tmp"), os.path.join(folder, "stats.json"))
    np.savez(os.path.join(folder, "weights.tmp.npz"), weights=weights,
             shapes=np.array(stats["shapes"]), encoding=np.array(stats["encoding"]))
    os.replace(os.path.join(folder, "weights.tmp.npz"), os.path.join(folder, "weights.npz"))
    run = dict(stats, dir=folder)
    write_run_csv(run, weights)
    return run


# ---------- CSV files ----------
HISTORY_COLUMNS = ["epoch", "train", "test", "live_train", "seconds"]


def flat(run):
    """The single numbers of a run as {column: value}, settings included."""
    row = {k: v for k, v in run.items()
           if k not in ("history", "confusion", "settings", "shapes", "dir")}
    row["shapes"] = " ".join(run["shapes"])
    row.update({f"setting_{k}": v for k, v in run.get("settings", {}).items()})
    return row


def write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)
    os.replace(tmp, path)


def write_run_csv(run, weights):
    """stats.csv, history.csv, confusion.csv and weights.csv in the run's folder."""
    folder = run["dir"]
    write_csv(os.path.join(folder, "stats.csv"), ["name", "value"], flat(run).items())
    write_csv(os.path.join(folder, "history.csv"), HISTORY_COLUMNS,
              [[h.get(c, "") for c in HISTORY_COLUMNS] for h in run.get("history", [])])
    shapes = run["shapes"]
    write_csv(os.path.join(folder, "confusion.csv"), ["real \\ guessed"] + shapes,
              [[name] + list(row) for name, row in zip(shapes, run["confusion"])])
    write_csv(os.path.join(folder, "weights.csv"),
              ["output neuron"] + [f"input {i}" for i in range(weights.shape[1])],
              [[name] + [f"{w:.6g}" for w in row] for name, row in zip(shapes, weights)])


def write_summary_csv(runs=None):
    """results/all_runs.csv and results/all_epochs.csv, and the CSVs of older runs that lack them."""
    runs = load_runs() if runs is None else runs
    if not runs:
        return
    for run in runs:
        if not os.path.exists(os.path.join(run["dir"], "weights.csv")):
            try:
                write_run_csv(run, load_weights(run))
            except OSError:
                pass
    rows = [flat(r) for r in runs]
    header = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(os.path.join(settings.RESULTS_DIR, "all_runs.csv"), header,
              [[r.get(k, "") for k in header] for r in rows])
    write_csv(os.path.join(settings.RESULTS_DIR, "all_epochs.csv"),
              ["id", "encoding", "copy", "group"] + HISTORY_COLUMNS,
              [[r["id"], r["encoding"], r.get("copy", 1), r.get("group", "")]
               + [h.get(c, "") for c in HISTORY_COLUMNS]
               for r in runs for h in r.get("history", [])])


def is_live(run):
    """True while the run is still learning (saved by a training that is running now)."""
    return run.get("status") == "learning" and time.time() - run.get("updated", 0) < 900


def group_of(run):
    return run.get("group") or run["id"]


def load_runs():
    """All saved runs, newest first."""
    if not os.path.isdir(settings.RESULTS_DIR):
        return []
    runs = []
    for name in sorted(os.listdir(settings.RESULTS_DIR), reverse=True):
        folder = os.path.join(settings.RESULTS_DIR, name)
        try:
            with open(os.path.join(folder, "stats.json")) as f:
                run = json.load(f)
        except (OSError, ValueError):
            continue
        run["dir"] = folder
        runs.append(run)
    return runs


def find_run(runs, key=None):
    """The run whose id starts with `key`, or else the best copy of the newest
    training of encoding `key` (or of any encoding when no key is given)."""
    if not runs:
        return None
    if key:
        for run in runs:
            if run["id"].startswith(key):
                return run
        runs = [run for run in runs if run["encoding"] == key]
        if not runs:
            return None
    newest = runs[0]            # runs are newest first
    same = [r for r in runs if group_of(r) == group_of(newest) and r["encoding"] == newest["encoding"]]
    return max(same, key=lambda r: r["test_acc"])


def load_weights(run):
    return np.load(os.path.join(run["dir"], "weights.npz"))["weights"]
