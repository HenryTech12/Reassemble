"""Write a document's text out again as a fresh handwritten page.

The restored page (``merge.py``) is the real paper, pieced together: honest, but it keeps
every tear, every gap and every bit of writing that was hidden when the pieces overlapped.
Once the text is known (read automatically, then checked by a person), this draws a
*new* clean page with the same words: lined notebook paper, ballpoint-blue ink, and a
handwriting font with small per-letter variations in size, angle and baseline, so it
looks written rather than typed.

It is a copy, not a forgery tool: it uses a generic handwriting font, never imitates a
particular person's hand, and the API labels it as a rewrite.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path(__file__).resolve().parent.parent / "synth" / "fonts"
HAND_FONT = FONTS / "Caveat.woff"          # SIL Open Font License, see Caveat-LICENSE.txt

W = 1700              # page width in px (about A5 at 200 dpi)
LINE = 112            # ruled line spacing
TOP = 260             # first ruled line
MARGIN_X = 150        # red margin line
TEXT_X = 200          # writing starts a little right of the margin
SIZE = 100            # font size; x-height sits nicely between two ruled lines
INK = (52, 55, 122)   # ballpoint blue
PAPER = (250, 250, 247)
RULE = (176, 186, 205)
MARGIN = (214, 160, 165)
MAX_CHARS = 4000


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Greedy word wrap; the person's own line breaks are kept."""
    out: list[str] = []
    for para in text.replace("\r\n", "\n").split("\n"):
        words, line = para.split(), ""
        if not words:
            out.append("")
            continue
        for w in words:
            cand = f"{line} {w}" if line else w
            if font.getlength(cand) * 1.03 <= width or not line:
                line = cand
            else:
                out.append(line)
                line = w
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return out


def rewrite_page(text: str, seed: int = 3, min_lines: int = 9) -> Image.Image:
    """A new handwritten page holding ``text`` (newlines start new lines)."""
    text = (text or "").strip()[:MAX_CHARS]
    rng = np.random.default_rng(seed)
    base_font = ImageFont.truetype(str(HAND_FONT), SIZE)
    lines = _wrap(text, base_font, W - TEXT_X - 120)
    n_rules = max(min_lines, len(lines) + 4)
    H = TOP + (n_rules + 1) * LINE

    paper = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(paper)
    for k in range(n_rules + 1):
        y = TOP + k * LINE
        d.line([(0, y), (W, y)], fill=RULE, width=3)
    d.line([(MARGIN_X, 0), (MARGIN_X, H)], fill=MARGIN, width=2)

    ink = np.zeros((H, W), np.uint8)
    fonts: dict[int, ImageFont.FreeTypeFont] = {}

    def font(s: int) -> ImageFont.FreeTypeFont:
        if s not in fonts:
            fonts[s] = ImageFont.truetype(str(HAND_FONT), s)
        return fonts[s]

    for i, line in enumerate(lines):
        x = TEXT_X + rng.uniform(0, 30)
        base = TOP + (i + 2) * LINE - 14            # sit just above the ruled line
        drift = rng.normal(0, 0.8)                   # people don't write perfectly level
        for ch in line:
            if ch == " ":
                x += SIZE * rng.uniform(0.22, 0.28)
                continue
            s = int(SIZE * rng.uniform(0.94, 1.07))
            f = font(s)
            l, _, r, _ = f.getbbox(ch)
            if r - l <= 0:                           # glyph the font doesn't draw
                x += f.getlength(ch)
                continue
            tile = Image.new("L", (r - l + 40, s + 60), 0)
            ImageDraw.Draw(tile).text((20 - l, 20), ch, font=f, fill=255, stroke_width=1,
                                      stroke_fill=255)
            tile = tile.rotate(rng.uniform(-4, 4), resample=Image.BICUBIC)
            asc = f.getmetrics()[0]
            y = int(base - asc - 20 + rng.normal(0, 2.0) + drift * (x - TEXT_X) / 400)
            X = int(x + l) - 20
            t = np.asarray(tile)
            y0, x0 = max(y, 0), max(X, 0)
            y1, x1 = min(y + t.shape[0], H), min(X + t.shape[1], W)
            if y1 > y0 and x1 > x0:
                np.maximum(ink[y0:y1, x0:x1], t[y0 - y:y1 - y, x0 - X:x1 - X], out=ink[y0:y1, x0:x1])
            x += f.getlength(ch) * rng.uniform(0.93, 1.0)

    a = ink.astype(np.float32) / 255
    # ballpoint: slightly uneven pressure along the strokes, soft edges
    pressure = cv2.GaussianBlur(rng.uniform(0.75, 1.0, (H // 8, W // 8)).astype(np.float32), (0, 0), 2)
    a *= cv2.resize(pressure, (W, H))
    a = cv2.GaussianBlur(a, (0, 0), 0.7)[..., None]
    out = np.asarray(paper, np.float32) * (1 - a) + np.array(INK, np.float32) * a
    out += rng.normal(0, 2.0, out.shape).astype(np.float32)          # paper grain
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
