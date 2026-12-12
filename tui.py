"""Drawing report.py's coloured lines in a full-screen terminal (curses).

Used by snn_stats.py (the stats browser) and live.py (the live training screen).
"""

import curses
import os

os.environ.setdefault("ESCDELAY", "25")     # make Esc react straight away

COLOURS = {"red": curses.COLOR_RED, "green": curses.COLOR_GREEN,
           "yellow": curses.COLOR_YELLOW, "blue": curses.COLOR_BLUE,
           "magenta": curses.COLOR_MAGENTA, "cyan": curses.COLOR_CYAN}


class Painter:
    def __init__(self, screen):
        self.screen = screen
        self.attrs = {}
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        if curses.has_colors():
            curses.start_color()
            background = curses.COLOR_BLACK
            try:
                curses.use_default_colors()
                background = -1
            except curses.error:
                pass
            for i, (name, colour) in enumerate(COLOURS.items(), start=1):
                curses.init_pair(i, colour, background)
                self.attrs[name] = curses.color_pair(i)
        self.attrs.update(bold=curses.A_BOLD, dim=curses.A_DIM, reverse=curses.A_REVERSE)

    def attr(self, style):
        value = 0
        for word in style.split():
            value |= self.attrs.get(word, 0)
        return value

    def put(self, y, line):
        """Draw one line of (text, style) pieces at row y, cut to the screen width."""
        height, width = self.screen.getmaxyx()
        if not 0 <= y < height:
            return
        x = 0
        for text, style in line:
            room = width - x - (1 if y == height - 1 else 0)
            if room <= 0:
                break
            text = text[:room]
            try:
                self.screen.addstr(y, x, text, self.attr(style))
            except curses.error:
                pass
            x += len(text)
