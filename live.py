"""Live training: networks learn side by side until you tell them to stop.

The Trainer runs the learning in a background thread. Every network (every
copy of every encoding) learns one batch in turn, so
they all move forward together. After each epoch every network is tested and
saved to results/, so snn_stats.py can show it while it is still learning.

watch() shows a live screen in the terminal:  q stops them all and saves.
Without a terminal (for example when the output goes to a file) it prints one
line per epoch instead, and Ctrl+C stops.
"""

import sys
import threading
import time

import report
import results
import settings
from learning import make_groups
from spike_encodings import ENCODINGS

SERIES_STYLES = ["cyan", "yellow", "magenta", "green", "blue", "red"]


class Trainer:
    def __init__(self, learners, shapes, train_xy, test_xy, max_epochs, group, info):
        self.learners = learners
        self.groups = make_groups(learners)      # copies of one encoding learn together
        self.shapes, self.train_xy, self.test_xy = shapes, train_xy, test_xy
        self.check_xy = (train_xy[0][:settings.CHECK], train_xy[1][:settings.CHECK])
        self.max_epochs, self.group, self.info = max_epochs, group, info
        self.stop = threading.Event()
        self.state = "starting"     # learning, testing, saving, done
        self.saved = 0              # networks saved after stopping
        self.pictures = 0           # pictures learned from, by all networks together
        self.started = time.time()
        self.written = 0.0          # when the networks were last written to results/
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def epoch(self):
        """Epochs every network has finished."""
        return min(len(l.history) for l in self.learners)

    @property
    def elapsed(self):
        return time.time() - self.started

    def best(self):
        """The learner with the best last test accuracy (or None before the first epoch)."""
        done = [l for l in self.learners if l.history]
        return max(done, key=lambda l: l.history[-1]["test"]) if done else None

    def _run(self):
        try:
            while not self.stop.is_set() and not (self.max_epochs and self.epoch >= self.max_epochs):
                self.state = "learning"
                for learner in self.learners:
                    learner.start_epoch()
                while not self.stop.is_set():
                    busy = [g for g in self.groups if not g.epoch_done]
                    if not busy:
                        break
                    for group in busy:                # one batch each, in turn
                        if self.stop.is_set():
                            break
                        self.pictures += group.step()
                if self.stop.is_set():
                    break
                self.state = "testing"
                # every epoch is tested, but the files are written at most every
                # SAVE_EVERY seconds: writing takes longer than a whole epoch on a GPU
                write = time.time() - self.written >= settings.SAVE_EVERY
                for learner in self.learners:
                    self.save(learner, final=False, write=write)
                if write:
                    results.write_summary_csv()
                    self.written = time.time()
            self.state = "saving"
            for i, learner in enumerate(self.learners):
                self.save(learner, final=True)        # full test on all training pictures
                self.saved = i + 1
            results.write_summary_csv()
        except BaseException as e:                     # shown by watch() after the screen closes
            self.error = e
        self.state = "done"

    def save(self, learner, final, write=True):
        """Test one network and save it to its results/ folder (only test it when not write)."""
        train_xy = self.train_xy if final else self.check_xy
        stats, _ = results.evaluate(learner.weights, learner.encoding, self.shapes, train_xy,
                                    self.test_xy, learner.steps, learner.rng)
        if not final:
            learner.finish_epoch(stats["train_acc"], stats["test_acc"])
        if not write:
            return
        enc = ENCODINGS[learner.encoding]
        stats.update(
            encoding=learner.encoding, family=enc.family, summary=enc.summary,
            shapes=list(self.shapes), time=time.strftime("%Y-%m-%d %H:%M", time.localtime(self.started)),
            seconds=self.elapsed, group=self.group, copy=learner.copy, copies=learner.copies,
            status="stopped" if final else "learning", history=learner.history,
            settings=dict(self.info, epochs=len(learner.history)))
        if learner.run:
            stats["id"] = learner.run["id"]
        learner.run = results.save_run(stats, learner.weights)


# ---------- the live screen ----------
def status_line(trainer):
    limit = f" of {trainer.max_epochs}" if trainer.max_epochs else "  (no limit)"
    state = {"starting": ("● starting", "yellow"), "learning": ("● learning", "bold green"),
             "testing": ("● testing", "bold cyan"),
             "saving": (f"■ saving {trainer.saved}/{len(trainer.learners)}", "bold yellow"),
             "done": ("■ done", "bold")}[trainer.state]
    if trainer.stop.is_set() and trainer.state in ("learning", "testing"):
        state = ("■ stopping...", "bold yellow")
    speed = trainer.pictures / max(trainer.elapsed, 1e-9)
    return [state, (f"   epoch {trainer.epoch + 1 if trainer.state == 'learning' else trainer.epoch}"
                    f"{limit}", "bold"),
            (f"   ·   {report.duration(trainer.elapsed)}   ·   {speed:,.0f} pictures/s", "dim")]


def table_lines(trainer, selected, width):
    chance = 1.0 / len(trainer.shapes)
    w = max(6, min(16, (width - 70) // 2))
    best = trainer.best()
    lines = [[(f"  {'network':14s} {'epoch':>5s}  {'this epoch':{w + 6}s}  {'live train':>10s}  "
               f"{'test now':{w + 8}s}  {'best test':>15s}", "bold")]]
    for i, l in enumerate(trainer.learners):
        on = i == selected
        colour = SERIES_STYLES[(l.copy - 1) % len(SERIES_STYLES)]
        line = [("› " if on else "  ", "bold cyan"),
                (f"{l.name:14s}", ("reverse bold " if on else "bold ") + colour),
                (f" {len(l.history):5d}  ", "reverse" if on else ""),
                *report.bar(l.progress, w, "cyan"), (f" {l.progress:4.0%}  ", "dim")]
        live = l.live_train
        line.append((f"{live:10.1%}  " if live is not None else f"{'-':>10s}  ", "cyan"))
        if l.history:
            now = l.history[-1]["test"]
            top = max(l.history, key=lambda h: h["test"])
            style = report.grade(now, chance)
            line += [*report.bar(now, w, style), (f" {now:6.1%}", style),
                     (f"  {top['test']:6.1%} (ep {top['epoch']})", "dim")]
            if l is best and len(trainer.learners) > 1:
                line.append(("  ★", "bold yellow"))
        else:
            line.append(("first test after epoch 1", "dim"))
        lines.append(line)
    return lines


def chart(trainer, selected, width, height):
    """Test accuracy of every copy of the chosen network's encoding, the chosen one on top."""
    chance = 1.0 / len(trainer.shapes)
    chosen = trainer.learners[selected]
    family = [l for l in trainer.learners if l.encoding == chosen.encoding]

    def style(l):
        return SERIES_STYLES[(l.copy - 1) % len(SERIES_STYLES)]

    series = [([h["test"] for h in l.history], style(l)) for l in family if l is not chosen]
    series.append(([h["test"] for h in chosen.history], "bold " + style(chosen)))
    if len(family) == 1:
        series.insert(0, ([h["train"] for h in chosen.history], "dim cyan"))
    title = [(f"Test accuracy of every {chosen.encoding} copy after each epoch", "bold"),
             ("   (j/k chooses; the chosen one is on top, ┄ = random guess)", "dim")]
    return [title] + report.chart_lines(series, chance, width, height)


def dashboard(screen, trainer):
    import curses
    from tui import Painter
    paint = Painter(screen)
    screen.timeout(250)
    selected, top_row = 0, 0
    trainer.thread.start()
    while True:
        try:
            screen.erase()
            height, width = screen.getmaxyx()
            paint.put(0, [(" SNN live ", "reverse bold"), (f"  {trainer.info['title']}", "bold cyan")])
            paint.put(1, status_line(trainer))
            table = table_lines(trainer, selected, width)
            chart_height = max(0, min(15, height - 8 - len(table)))
            if chart_height < 6:
                chart_height = 0
            rows = max(1, height - 5 - (chart_height + 3 if chart_height else 0))
            top_row = min(max(top_row, selected - rows + 1), selected)
            shown = [table[0]] + table[1 + top_row:1 + top_row + rows]
            for i, line in enumerate(shown):
                paint.put(3 + i, line)
            if chart_height:
                for i, line in enumerate(chart(trainer, selected, width, chart_height)):
                    paint.put(4 + len(shown) + i, line)
            if trainer.stop.is_set():
                keys = [("stopping: finishing this batch, then testing and saving every network...",
                         "bold yellow")]
            else:
                keys = [("q", "bold"), (" stop and save   ", "dim"), ("j/k", "bold"),
                        (" choose network   ", "dim"),
                        (f"saved every {settings.SAVE_EVERY:g} s: python snn_stats.py", "dim")]
            paint.put(height - 1, keys)
            screen.refresh()
            if trainer.state == "done":
                return
            key = screen.getch()
            if key in (ord("q"), ord("Q"), 27):
                trainer.stop.set()
            elif key == ord("k"):
                selected = max(0, selected - 1)
            elif key == ord("j"):
                selected = min(len(trainer.learners) - 1, selected + 1)
        except KeyboardInterrupt:       # Ctrl+C also means stop
            trainer.stop.set()


def plain(trainer):
    """No terminal screen: print a line per network per epoch. Ctrl+C stops."""
    report.show([[("Learning ", "dim"), (trainer.info["title"], "bold"),
                  ("   (Ctrl+C stops and saves)" if not trainer.max_epochs else "", "dim")]])
    trainer.thread.start()
    printed = 0
    chance = 1.0 / len(trainer.shapes)
    while True:
        try:
            trainer.thread.join(0.5)
            while printed < trainer.epoch:
                printed += 1
                for l in trainer.learners:
                    h = l.history[printed - 1]
                    style = report.grade(h["test"], chance)
                    report.show([[(f"  epoch {printed:3d}   ", "dim"), (f"{l.name:14s}", "bold"),
                                  (" train ", ""), *report.bar(h["train"], 12, "cyan"),
                                  (f" {h['train']:6.1%}", "cyan"), ("   test ", ""),
                                  *report.bar(h["test"], 12, style), (f" {h['test']:6.1%}", style),
                                  (f"   {report.duration(trainer.elapsed)}", "dim")]])
            if not trainer.thread.is_alive():
                return
        except KeyboardInterrupt:
            if not trainer.stop.is_set():
                report.show([[("stopping: testing and saving every network...", "bold yellow")]])
            trainer.stop.set()


def watch(trainer):
    """Run the training and show it live. Returns when every network is saved."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        import curses
        import locale
        locale.setlocale(locale.LC_ALL, "")
        curses.wrapper(lambda screen: dashboard(screen, trainer))
    else:
        plain(trainer)
    if trainer.error:
        raise trainer.error
