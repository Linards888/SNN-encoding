"""A simple spiking neural network (SNN) that learns to recognise shapes.

Every encoding learns at the same time, side by side, each with as many
copies (clones) as you choose. At the start it asks for the settings; press
Enter to keep the value in [brackets]. While they learn you see them live;
press q to stop them and save.

Run:
  python simple_snn.py                        ask the settings, then learn until you press q
  python simple_snn.py -y                     don't ask, use the values from settings.py
  python simple_snn.py --copies 8 --epochs 20 give some answers up front (they're not asked)
  python simple_snn.py --shapes circle square triangle star   only some shapes
  python simple_snn.py --list-encodings       list the encodings
  python simple_snn.py --predict picture.png  guess a picture with the best newest network
  python simple_snn.py --help                 all options

  python snn_stats.py                         browse the stats of every run

Every network is saved in results/ (JSON, CSV and PNG; see results.py). The parts:

  settings.py         general settings (sizes, neuron leak, learning rate, ...)
  shape_seeds.py      draws the shape pictures from seeds
  data.py             pictures -> darkness numbers (the data set)
  spike_encodings/    one file per encoding: darkness numbers -> spikes
  network.py          the spiking neurons and how the answer is picked
  learning.py         how the weights are trained
  live.py             the live screen while networks learn
  results.py          saving (JSON + CSV) and loading runs
  report.py           the text tables and charts
  plots.py            PNG pictures of the network
  simple_snn.py       this file: the command line
  snn_stats.py        the stats browser
"""

import argparse
import os
import sys
import time

try:
    import numpy as np
except ImportError:
    sys.exit("NumPy is not installed for this Python. Run:  sudo dnf install python3-numpy")
try:
    import torch  # noqa: F401  (used through backend.py)
except ImportError:
    sys.exit("PyTorch is not installed for this Python. See https://pytorch.org/get-started/locally/\n"
             "(pick the CUDA version to use an NVIDIA graphics card, or CPU without one)")

import backend
import report
import results
import settings
import shape_seeds
from data import load_picture, make_dataset
from learning import Learner
from live import Trainer, watch
from network import predict
from spike_encodings import ENCODINGS, describe


def make_data(args, master):
    report.show([[("Making ", "dim"), (f"{args.train}", "bold"), (" training + ", "dim"),
                  (f"{args.test}", "bold"), (" test pictures of ", "dim"),
                  (", ".join(args.shapes), "bold")]])
    # training and test pictures come from different master seeds, so they never overlap
    train_xy = make_dataset(shape_seeds.child_seed(master, 0), args.train, args.shapes)
    test_xy = make_dataset(shape_seeds.child_seed(master, 1), args.test, args.shapes)
    return train_xy, test_xy


# the settings asked at the start: (option name, question, type, smallest allowed value)
QUESTIONS = [
    ("copies", "copies (clones) of each encoding", int, 1),
    ("start_noise", "how differently the copies start (random start weights)", float, 0.0),
    ("epochs", "stop after how many epochs (0 = only when you press q)", int, 0),
    ("train", "training pictures", int, 1),
    ("test", "test pictures", int, 1),
    ("lr", "learning rate", float, 1e-9),
    ("steps", "time steps per picture", int, 1),
]
DEFAULTS = {"copies": settings.COPIES, "start_noise": settings.START_NOISE,
            "epochs": settings.EPOCHS, "train": settings.TRAIN, "test": settings.TEST,
            "lr": settings.LR, "steps": settings.STEPS}


def ask_settings(args):
    """Ask every setting not given on the command line. Enter keeps the default."""
    todo = [q for q in QUESTIONS if getattr(args, q[0]) is None]
    if args.yes or not sys.stdin.isatty():
        todo = []
    if todo:
        report.show([[("Settings for this training", "bold"),
                      (f"   ({len(ENCODINGS)} encodings learn together; "
                       "press Enter to keep the value in [brackets])", "dim")]])
    for name, question, kind, smallest in todo:
        default = DEFAULTS[name]
        while True:
            try:
                answer = input(report.to_text([[(f"  {question} ", ""),
                                                (f"[{default}]", "cyan"), (": ", "")]]))
            except EOFError:
                answer = ""
            except KeyboardInterrupt:
                print()
                sys.exit(1)
            answer = answer.strip()
            try:
                value = kind(answer) if answer else default
            except ValueError:
                report.show([[(f"    that's not a {'whole ' if kind is int else ''}number", "red")]])
                continue
            if value < smallest:
                report.show([[(f"    it must be at least {smallest}", "red")]])
                continue
            break
        setattr(args, name, value)
    for name, *_ in QUESTIONS:
        if getattr(args, name) is None:
            setattr(args, name, DEFAULTS[name])
        if getattr(args, name) < dict((q[0], q[3]) for q in QUESTIONS)[name]:
            sys.exit(f"--{name.replace('_', '-')} is too small")
    networks = len(ENCODINGS) * args.copies
    report.show([[("→ ", "dim"), (f"{networks} networks", "bold"),
                  (f" ({len(ENCODINGS)} encodings × {args.copies} cop{'ies' if args.copies > 1 else 'y'})", "dim"), ("  ·  ", "dim"),
                  ("until you press q" if not args.epochs else
                   f"{args.epochs} epoch{'s' if args.epochs > 1 else ''}", "bold"),
                  ("  ·  on the ", "dim"), (backend.describe(), "bold")], []])


def learn(args, master, train_xy, test_xy):
    """Every encoding x copies learn side by side until stopped. Returns the saved runs."""
    learners = []
    for e, name in enumerate(ENCODINGS):
        for c in range(1, args.copies + 1):
            # each copy has its own random numbers: its own starting weights,
            # its own order of pictures and its own random spikes
            rng = np.random.default_rng([master, e, c])
            learners.append(Learner(name, train_xy, len(args.shapes), rng, args.lr, args.steps,
                                    args.start_noise, copy=c, copies=args.copies))
    title = f"{len(ENCODINGS)} encodings  ×  {args.copies} copies  ·  {len(args.shapes)} shapes"
    info = {"title": title, "train": args.train, "test": args.test, "max_epochs": args.epochs,
            "copies": args.copies, "start_noise": args.start_noise, "lr": args.lr,
            "steps": args.steps, "seed": args.seed, "size": settings.SIZE,
            "decay": settings.DECAY, "threshold": settings.THRESHOLD,
            "spike_budget": settings.SPIKE_BUDGET, "batch": settings.BATCH}
    trainer = Trainer(learners, args.shapes, train_xy, test_xy, args.epochs,
                      time.strftime("%Y%m%d-%H%M%S"), info)
    watch(trainer)
    return [l.run for l in learners], learners, trainer


def run_predict(args, rng):
    run = results.find_run(results.load_runs(), args.run)
    if run is None:
        sys.exit("No saved run found. Train one first:  python simple_snn.py")
    weights = results.load_weights(run)
    shapes, encoding = run["shapes"], run["encoding"]
    pixels = weights.shape[1] // ENCODINGS[encoding].channels
    darkness = load_picture(args.predict, int(round(np.sqrt(pixels))))
    guess, counts = predict(weights, darkness, args.steps, rng, encoding)
    winner = shapes[guess[0]]
    report.show([[(f"{args.predict}", "bold"), (" looks like a ", ""), (winner, "bold green"),
                  (f"   (run {run['id']}, {encoding} encoding)", "dim")], []])
    most = max(counts[0].max(), 1)
    order = sorted(zip(shapes, counts[0]), key=lambda x: (x[0] != winner, -x[1]))
    for name, c in order:
        style = "green" if name == winner else "dim"
        report.show([[(f"  {name:>10s} ", "bold" if name == winner else ""),
                      *report.bar(c / most, 20, style), (f" {int(c):3d} spikes", style)]])
    if not args.no_plots:
        from plots import plot_raster
        path = os.path.join(run["dir"], "predict.png")
        plot_raster(weights, darkness, None, shapes, args.steps, rng, path, encoding)
        report.show([[], [("spike plot saved to ", "dim"), (path, "")]])


def terminal_width():
    import shutil
    return shutil.get_terminal_size((100, 30)).columns


def main(argv=None):
    p = argparse.ArgumentParser(description="Train a simple spiking neural network on shapes.")
    p.add_argument("--shapes", nargs="+", choices=shape_seeds.SHAPES,
                   default=list(shape_seeds.SHAPES), help="which shapes to learn (default: all 8)")
    p.add_argument("-y", "--yes", action="store_true",
                   help="don't ask the settings, use the values from settings.py")
    p.add_argument("--list-encodings", action="store_true", help="list the encodings and stop")
    p.add_argument("--train", type=int, help=f"training pictures (default {settings.TRAIN})")
    p.add_argument("--test", type=int, help=f"test pictures (default {settings.TEST})")
    p.add_argument("--epochs", type=int,
                   help="stop after this many passes over the training set (0 = when you press q)")
    p.add_argument("--copies", type=int,
                   help=f"copies (clones) of each encoding (default {settings.COPIES})")
    p.add_argument("--start-noise", type=float,
                   help="how differently the copies start (size of the random starting weights)")
    p.add_argument("--lr", type=float, help=f"learning rate (default {settings.LR})")
    p.add_argument("--steps", type=int, help=f"time steps per picture (default {settings.STEPS})")
    p.add_argument("--seed", default=settings.SEED, help="seed for pictures and spikes")
    p.add_argument("--predict", metavar="IMAGE",
                   help="skip training: guess this picture with a saved run")
    p.add_argument("--run", metavar="RUN",
                   help="with --predict: which run (an encoding name or run id; default newest)")
    p.add_argument("--no-plots", action="store_true", help="don't save the PNG plots")
    args = p.parse_args(argv)

    if args.list_encodings:
        print(describe())
        return 0

    master = shape_seeds.parse_seed(args.seed)
    rng = np.random.default_rng(master)

    if args.predict:
        args.steps = args.steps or settings.STEPS
        run_predict(args, rng)
        return 0

    ask_settings(args)
    train_xy, test_xy = make_data(args, master)
    runs, learners, trainer = learn(args, master, train_xy, test_xy)
    width = terminal_width()

    def heading(title):
        report.show([[], [(f"━━ {title} " + "━" * max(0, min(width, 90) - len(title) - 4),
                           "bold cyan")], []])

    report.show([[], [("Learned for ", "dim"), (report.duration(trainer.elapsed), "bold"),
                      (f", {trainer.epoch} full epoch{'' if trainer.epoch == 1 else 's'}", "dim")]])
    heading("Best copy of each encoding")
    report.show(report.compare_lines(report.latest_per_encoding(runs), None, width)[2:])
    if args.copies > 1:
        heading("All networks of this training")
        report.show(report.group_lines(runs, width))

    if not args.no_plots:
        report.show([[], [("drawing the PNG pictures ...", "dim")]])
        from plots import plot_raster, plot_weights
        for run, l in zip(runs, learners):
            plot_weights(l.weights, args.shapes, os.path.join(run["dir"], "weights.png"), l.encoding)
            plot_raster(l.weights, test_xy[0][0], test_xy[1][0], args.shapes, args.steps, l.rng,
                        os.path.join(run["dir"], "raster.png"), l.encoding)
    report.show([[], [("saved to ", "dim"), (settings.RESULTS_DIR, ""),
                      ("   (every network: stats.json + CSV files; all of them: all_runs.csv, "
                       "all_epochs.csv)", "dim")],
                 [("see every stat:  ", "dim"), ("python snn_stats.py", "cyan")]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
