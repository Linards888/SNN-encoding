"""Browse every saved training run in the terminal.

Run:
  python snn_stats.py                 open the browser
  python snn_stats.py --list          just print the list of runs
  python snn_stats.py --print         print every tab of the newest run
  python snn_stats.py --print ttfs    ... of the newest ttfs run (or give a run id)
  python snn_stats.py --compare       print the encoding comparison

Keys in the browser (vim style)
  everywhere     j / k down / up    r reload    q back (quits from the list)    Q quit
  list of runs   l or Enter open    c compare encodings
  one run        h / l previous / next tab (or 1-6)    n / N next / previous run
  compare        l or Enter open that run    h back

Runs are saved by simple_snn.py in the results/ folder. Runs that are still
learning are marked ● live, and the screen updates by itself while they learn.
"""

import argparse
import shutil
import sys

import time

from tui import Painter     # sets ESCDELAY before curses starts
import curses
import locale

import report
import results

NO_RUNS = [[("No saved runs yet.", "bold")], [],
           [("Train first:   ", "dim"), ("python simple_snn.py", "cyan")]]


class Browser:
    def __init__(self, screen):
        self.screen = screen
        self.runs = results.load_runs()
        self.view = "list"          # "list", "run" or "compare"
        self.back_to = "list"
        self.selected = 0           # row in the list of runs
        self.compared = 0           # row in the compare table
        self.tab = 0
        self.scroll = 0
        self.loaded = time.time()
        self.paint = Painter(screen)
        self.put = self.paint.put

    def reload(self):
        """Read the runs again, keeping the same run chosen."""
        chosen = self.runs[self.selected]["id"] if self.runs else None
        self.runs = results.load_runs()
        ids = [r["id"] for r in self.runs]
        self.selected = ids.index(chosen) if chosen in ids else \
            min(self.selected, max(0, len(self.runs) - 1))
        if not self.runs:
            self.view = "list"
        self.loaded = time.time()

    def content(self, width):
        """(top lines, body lines, footer line, body row to keep in view or None)."""
        title = [(" SNN stats ", "reverse bold")]
        if not self.runs:
            return [title], NO_RUNS, [("r", "bold"), (" reload   ", "dim"),
                                      ("q", "bold"), (" quit", "dim")], None

        if self.view == "list":
            learning = sum(results.is_live(r) for r in self.runs)
            top = [title + [(f"   {len(self.runs)} saved runs, newest first", "dim")]
                   + ([(f"   ● {learning} learning now (updates by itself)", "bold green")]
                      if learning else [])]
            body = report.runs_lines(self.runs, self.selected, width)
            keys = [("j/k", "bold"), (" choose   ", "dim"), ("l", "bold"), (" open   ", "dim"),
                    ("c", "bold"), (" compare encodings   ", "dim"), ("r", "bold"),
                    (" reload   ", "dim"), ("q", "bold"), (" quit", "dim")]
            return top, body, keys, self.selected + 1

        if self.view == "compare":
            rows = report.latest_per_encoding(self.runs)
            self.compared = min(self.compared, len(rows) - 1)
            top = [title + [("   compare encodings", "dim")]]
            body = report.compare_lines(rows, self.compared, width)
            keys = [("j/k", "bold"), (" choose   ", "dim"), ("l", "bold"),
                    (" open that run   ", "dim"), ("h", "bold"), (" back   ", "dim"),
                    ("Q", "bold"), (" quit", "dim")]
            return top, body, keys, self.compared + 3

        run = self.runs[self.selected]
        tabs = []
        for i, (name, _) in enumerate(report.TABS):
            tabs += [(f" {i + 1} {name} ", "reverse bold" if i == self.tab else "dim"), (" ", "")]
        top = [title + [(f"   {run['encoding']}", "bold cyan"),
                        (f" #{run['copy']}" if run.get("copies", 1) > 1 else "", "bold cyan"),
                        ("  ● live" if results.is_live(run) else "", "bold green"),
                        (f"  ·  {len(run['shapes'])} shapes  ·  {run['test_acc']:.1%} test  ·  "
                         f"run {self.selected + 1} of {len(self.runs)}", "dim")], tabs]
        body = report.TABS[self.tab][1](run, width)
        keys = [("h/l", "bold"), (" tab   ", "dim"), ("j/k", "bold"), (" scroll   ", "dim"),
                ("n/N", "bold"), (" next/previous run   ", "dim"), ("q", "bold"),
                (" back   ", "dim"), ("Q", "bold"), (" quit", "dim")]
        return top, body, keys, None

    def draw(self):
        self.screen.erase()
        height, width = self.screen.getmaxyx()
        if height < 8 or width < 40:
            self.put(0, [("Make the terminal bigger", "bold")])
            self.screen.refresh()
            return
        top, body, keys, focus = self.content(width)
        for y, line in enumerate(top):
            self.put(y, line)
        first = len(top) + 1
        room = height - first - 2
        if focus is not None:
            if focus < self.scroll:
                self.scroll = focus
            elif focus >= self.scroll + room:
                self.scroll = focus - room + 1
        self.scroll = max(0, min(self.scroll, len(body) - room))
        for i, line in enumerate(body[self.scroll:self.scroll + room]):
            self.put(first + i, line)
        if len(body) > room:
            shown = f" lines {self.scroll + 1}-{min(len(body), self.scroll + room)} of {len(body)} "
            self.put(height - 2, [(" " * max(0, width - len(shown) - 1), ""), (shown, "dim")])
        self.put(height - 1, keys)
        self.screen.refresh()

    # ---------- keys ----------
    def open_run(self, index, back_to):
        self.selected, self.view, self.back_to = index, "run", back_to
        self.tab = self.scroll = 0

    def handle(self, key):
        """Vim-style keys. Returns False to quit."""
        page = max(1, self.screen.getmaxyx()[0] - 6)
        moves = {ord("j"): 1, ord("k"): -1, ord(" "): page}
        if key == ord("Q"):
            return False
        if key == ord("q") and (self.view == "list" or not self.runs):
            return False
        if key == ord("r"):
            self.reload()
            return True
        if not self.runs:
            return True
        enter = key in (10, 13, curses.KEY_ENTER)
        back = key in (ord("q"), 27, curses.KEY_BACKSPACE, 127, 8)

        if self.view == "list":
            last = len(self.runs) - 1
            if key in moves:
                self.selected = min(last, max(0, self.selected + moves[key]))
            elif enter or key == ord("l"):
                self.open_run(self.selected, "list")
            elif key == ord("c"):
                self.view, self.scroll = "compare", 0

        elif self.view == "compare":
            rows = report.latest_per_encoding(self.runs)
            if key in moves:
                self.compared = min(len(rows) - 1, max(0, self.compared + moves[key]))
            elif enter or key == ord("l"):
                self.open_run(self.runs.index(rows[self.compared]), "compare")
            elif back or key == ord("h"):
                self.view, self.scroll = "list", 0

        else:   # one run
            if key in (ord("l"), 9):
                self.tab, self.scroll = (self.tab + 1) % len(report.TABS), 0
            elif key in (ord("h"), curses.KEY_BTAB):
                self.tab, self.scroll = (self.tab - 1) % len(report.TABS), 0
            elif ord("1") <= key < ord("1") + len(report.TABS):
                self.tab, self.scroll = key - ord("1"), 0
            elif key in moves:
                self.scroll = max(0, self.scroll + moves[key])
            elif key == ord("n"):
                self.selected, self.scroll = min(len(self.runs) - 1, self.selected + 1), 0
            elif key == ord("N"):
                self.selected, self.scroll = max(0, self.selected - 1), 0
            elif back:
                self.view, self.scroll = self.back_to, 0
        return True

    def loop(self):
        self.screen.timeout(1000)       # wake up every second to check for new data
        while True:
            self.draw()
            key = self.screen.getch()
            if key == -1:               # no key pressed: refresh while something is learning
                if any(results.is_live(r) for r in self.runs) or time.time() - self.loaded > 10:
                    self.reload()
                continue
            if key == curses.KEY_RESIZE:
                continue
            if not self.handle(key):
                return


# ---------- printing instead of browsing ----------
def print_run(run, width):
    for name, view in report.TABS:
        report.show([[], [(f"━━ {name} " + "━" * max(0, width - len(name) - 4), "bold cyan")], []])
        report.show(view(run, width))


def main(argv=None):
    p = argparse.ArgumentParser(description="Browse saved SNN training runs.")
    p.add_argument("--list", action="store_true", help="print the list of runs")
    p.add_argument("--print", nargs="?", const="", metavar="RUN",
                   help="print every tab of a run (newest, an encoding name or a run id)")
    p.add_argument("--compare", action="store_true", help="print the encoding comparison")
    args = p.parse_args(argv)

    runs = results.load_runs()
    width = shutil.get_terminal_size((100, 30)).columns
    interactive = not (args.list or args.compare or args.print is not None)

    if interactive and sys.stdin.isatty() and sys.stdout.isatty():
        locale.setlocale(locale.LC_ALL, "")
        curses.wrapper(lambda screen: Browser(screen).loop())
        return 0

    if not runs:
        report.show(NO_RUNS)
        return 1
    if args.list or interactive:
        report.show(report.runs_lines(runs, None, width))
    if args.compare:
        report.show(report.compare_lines(report.latest_per_encoding(runs), None, width))
    if args.print is not None:
        run = results.find_run(runs, args.print)
        if run is None:
            sys.exit(f"No run matches '{args.print}'. See them all with:  python snn_stats.py --list")
        print_run(run, width)
    return 0


if __name__ == "__main__":
    sys.exit(main())
