"""Render `neyman demo` into docs/demo.gif.

Runs the real demo through a terminal emulator (pyte) and draws each screen with Pillow,
so the GIF shows exactly what the command prints. Needs: pip install pyte pillow
"""
import io
import os
import sys
import time

import pyte
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from neyman import demo  # noqa: E402

COLS, ROWS = 112, 21
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SIZE, PAD = 15, 18
BG, FG, DIM = (13, 17, 23), (230, 237, 243), (125, 133, 144)
COLORS = {"red": (255, 123, 114), "green": (63, 185, 80), "brown": (210, 153, 34), "cyan": (57, 197, 207)}


class Term(io.StringIO):
    def __init__(self):
        super().__init__()
        self.screen = pyte.Screen(COLS, ROWS)
        self.stream = pyte.Stream(self.screen)
        self.frames = []

    def isatty(self):
        return True

    def write(self, s):
        self.stream.feed(s.replace("\n", "\r\n"))
        return len(s)

    def flush(self):
        self.frames.append([[self.screen.buffer[y][x] for x in range(COLS)] for y in range(ROWS)])


def draw(frame, font, bold, cw, ch):
    img = Image.new("RGB", (COLS * cw + 2 * PAD, ROWS * ch + 2 * PAD + 22), BG)
    d = ImageDraw.Draw(img)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((PAD + i * 20, 10, PAD + i * 20 + 11, 21), fill=c)
    for y, row in enumerate(frame):
        for x, cell in enumerate(row):
            if cell.data.strip():
                col = COLORS.get(cell.fg, DIM if cell.fg == "default" and cell.data in "░" else FG)
                d.text((PAD + x * cw, PAD + 22 + y * ch), cell.data, font=bold if cell.bold else font, fill=col)
    return img


def main(path="docs/demo.gif"):
    time.sleep = lambda s: None
    term = Term()
    term.write("$ neyman demo\n")
    demo.run(out=term)
    term.flush()
    font, bold = ImageFont.truetype(FONT, SIZE), ImageFont.truetype(FONT_B, SIZE)
    cw = round(font.getlength("M"))
    ch = SIZE + 5
    frames = term.frames[::3] + [term.frames[-1]]
    imgs = [draw(f, font, bold, cw, ch) for f in frames]
    durations = [60] * (len(imgs) - 1) + [6000]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations, loop=0)
    print(f"{path}: {len(imgs)} frames")


if __name__ == "__main__":
    main(*sys.argv[1:])
