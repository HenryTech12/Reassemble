"""Merge reassembled pieces into one clean page image.

The plain renders show the pieces where the solver put them, on a dark background, so
the gaps between them (and the cut lines of pieces that had to be separated) stay
visible.  This module produces what a person wants at the end: *one new page*.

1. **Close the gaps.**  Pieces are taken left to right; each one is slid left until its
   outline meets the page built so far (a low percentile of the per-row gap, so a few
   rows that would overlap don't stop it).  Torn paper edges don't fit perfectly, and
   where pieces overlapped in the photo the covered part is simply gone, so some small
   gaps remain.
2. **Fill what's left.**  Remaining holes *inside* the page (between pieces, never
   outside its outline) are inpainted from the surrounding paper.  This only invents
   blank paper: it can't bring back writing that was hidden under another piece.
3. **Make it look like a scan.**  Lighting is evened out (each pixel divided by the local
   paper brightness, estimated with the ink removed), paper becomes white, ink keeps
   its colour, and the background around the page becomes white too.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..model import Piece

# Longest side of the merged page.  Every step below works on full-page float images;
# a 4000 px photo made that cost hundreds of MB, which crashed the 512 MB server.  1800
# px is still a sharp page on screen and in print at A5/A4 width.
MAX_PAGE_SIDE = 1800


def _shrink(pieces: list[Piece], positions: list[tuple[int, int]], max_side: int
            ) -> tuple[list[Piece], list[tuple[int, int]]]:
    """Scale pieces and positions down together so the page fits in ``max_side``."""
    W = max(x + p.width for p, (x, _) in zip(pieces, positions)) - min(x for x, _ in positions)
    H = max(y + p.height for p, (_, y) in zip(pieces, positions)) - min(y for _, y in positions)
    s = max_side / max(W, H)
    if s >= 1:
        return pieces, positions
    out = []
    for p in pieces:
        w, h = max(1, round(p.width * s)), max(1, round(p.height * s))
        img = cv2.resize(p.image, (w, h), interpolation=cv2.INTER_AREA)
        img[..., 3] = np.where(img[..., 3] >= 128, 255, 0)   # keep the mask crisp
        out.append(Piece(p.id, img, meta=p.meta))
    return out, [(round(x * s), round(y * s)) for x, y in positions]


def close_gaps(pieces: list[Piece], positions: list[tuple[int, int]], percentile: float = 10.0
               ) -> list[tuple[int, int]]:
    """Slide pieces (given left to right) horizontally so neighbours touch."""
    if not pieces:
        return []
    H = max(y + p.height for p, (_, y) in zip(pieces, positions))
    # rightmost paper column of the page built so far, per row (-inf where none)
    right = np.full(H, -np.inf)
    out = []
    for p, (x, y) in zip(pieces, positions):
        m = p.mask
        rows = np.flatnonzero(m.any(1))
        left = np.argmax(m[rows], 1)                       # first paper column per row
        page_right = right[y + rows]
        ok = np.isfinite(page_right)
        if ok.sum() > 0.2 * len(rows):
            gap = (x + left[ok]) - page_right[ok] - 1       # px of background in between
            shift = int(np.floor(np.percentile(gap, percentile)))
            x -= max(shift, 0)
        out.append((x, y))
        last = p.width - 1 - np.argmax(m[rows][:, ::-1], 1)
        right[y + rows] = np.maximum(right[y + rows], x + last)
    return out


def _flatten_lighting(rgb: np.ndarray, page: np.ndarray) -> np.ndarray:
    """Divide out uneven lighting: estimate the paper brightness with ink removed (grey
    closing removes thin dark strokes, a blur smooths it), then scale so paper is white."""
    h, w = page.shape
    k = max(15, (min(h, w) // 60) | 1)
    paper = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), k / 2)
    out = rgb.astype(np.float32) / np.maximum(paper, 1) * 250.0
    # crush the faint paper texture to white, keep ink contrast
    out = np.clip((out - 140) * (255.0 / (235 - 140)), 0, 255)
    out[~page] = 255
    return out.astype(np.uint8)


def _fill(rgb: np.ndarray, holes: np.ndarray, paper_only: bool = False,
          paper_level: float = 255.0) -> np.ndarray:
    """Inpaint ``holes`` from the surrounding paper, at full resolution near the holes
    (a downsampled fill leaves dotted seams along thin cuts)."""
    if not holes.any():
        return rgb
    H, W = holes.shape
    out = rgb.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        x0, y0, x1, y1 = max(0, x - 8), max(0, y - 8), min(W, x + w + 8), min(H, y + h + 8)
        m = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        out[y0:y1, x0:x1] = cv2.inpaint(out[y0:y1, x0:x1], cv2.dilate(m, np.ones((3, 3), np.uint8)),
                                        3, cv2.INPAINT_TELEA)
    if paper_only:
        # a fill only ever stands for paper (it can't recover hidden writing): anything
        # dark it produced was borrowed from a dark border, so make it white
        dark = holes & (out.max(axis=2) < 0.78 * paper_level)
        out[dark] = int(paper_level)
    return out


def merge_page(pieces: list[Piece], positions: list[tuple[int, int]], close: bool = True,
               clean: bool = True, scrub: bool = True) -> Image.Image:
    """One page image from pieces placed at ``positions`` (top-left, same order).

    ``close`` slides neighbours together (pieces must be ordered left to right);
    ``clean`` evens out the lighting and whitens paper and surroundings; ``scrub`` also
    removes background remnants stuck to the pieces' edges (photographed torn pieces;
    shredder strips have clean cut edges and printed text right up to them)."""
    pieces, positions = _shrink(pieces, positions, MAX_PAGE_SIDE)
    if close:
        positions = close_gaps(pieces, positions)
    x0 = min(x for x, _ in positions)
    y0 = min(y for _, y in positions)
    positions = [(x - x0, y - y0) for x, y in positions]
    W = max(x + p.width for p, (x, _) in zip(pieces, positions))
    H = max(y + p.height for p, (_, y) in zip(pieces, positions))
    rgb = np.zeros((H, W, 3), np.uint8)
    have = np.zeros((H, W), bool)
    for p, (x, y) in zip(pieces, positions):
        m = p.mask & ~have[y:y + p.height, x:x + p.width]   # first piece wins on overlaps
        rgb[y:y + p.height, x:x + p.width][m] = p.image[..., :3][m]
        have[y:y + p.height, x:x + p.width] |= m
    # piece edges that face a gap or the outside: that's where remnants of the background
    # (a dark gap, a shadow, a bit of the cover) can be stuck to a piece.  Edges where two
    # pieces meet cleanly (shredder strips) are left alone, so printed text there is safe.
    edges = (have & (cv2.dilate((~have).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8)
    # the page outline: pieces plus the gaps between them (closed sideways only, so the
    # torn outer edge of the page isn't filled out to a rectangle)
    kw = max(15, (W // 30) | 1)
    page = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, kw), np.uint8)) > 0
    cnts, _ = cv2.findContours(page.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros((H, W), np.uint8)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    page = filled > 0
    holes = page & ~have
    paper_level = float(np.percentile(rgb.max(axis=2)[have], 90)) if have.any() else 255.0
    rgb = _fill(rgb, holes, paper_only=scrub, paper_level=paper_level)
    if clean:
        rgb = _flatten_lighting(rgb, page)
        if scrub:
            # Bits of background caught at the edge of a piece (the dark gap between strips,
            # a coloured cover) show up as near-black, colourless blobs or as strongly
            # coloured ones; pen ink is neither that dark-and-grey nor that saturated.
            mx = rgb.max(axis=2).astype(np.int16)
            mn = rgb.min(axis=2).astype(np.int16)
            bad = (((mx < 90) & (mx - mn < 40)) | (mx - mn > 90)).astype(np.uint8)
            bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # Near a piece's edge (where gap remnants live), also remove *solid* dark blobs:
            # pen strokes are thin lines and vanish under a 7 px opening, gap remnants don't.
            band = have & (cv2.dilate(edges, np.ones((31, 31), np.uint8)) > 0)
            # right on a seam, any dark line follows the tear itself (shadow or a sliver of the
            # gap), which is colourless; coloured pen ink is kept
            seam = have & (cv2.dilate(edges, np.ones((9, 9), np.uint8)) > 0)
            bad |= (seam & (mx < 170) & (mx - mn < 30)).astype(np.uint8)   # grey/black, not pen-coloured
            dark = (mx < 160).astype(np.uint8)
            solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            bad |= (solid.astype(bool) & band).astype(np.uint8)
            # coloured specks (bits of the cover/table) at a piece's edge
            bad |= (band & (mx - mn > 50) & (mx < 210)).astype(np.uint8)
            if bad.any():
                rgb = _fill(rgb, (cv2.dilate(bad, np.ones((5, 5), np.uint8)) > 0) & page, paper_only=True)
            # Torn edges and shadows leave a cream/brown fringe after whitening: lift
            # light warm pixels to white.
            r, g, bl = (rgb[..., i].astype(np.int16) for i in range(3))
            warm = (bl < np.minimum(r, g) - 8) & (rgb.max(axis=2) > 150)
            rgb[warm] = np.maximum(rgb[warm].max(axis=1, keepdims=True), 235).astype(np.uint8)
    else:
        rgb[~page] = 255
    ys, xs = np.nonzero(page)
    rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return Image.fromarray(rgb)


def page_image(pieces: dict[str, Piece], shape: str, rec: dict) -> Image.Image:
    """The restored page for any reconstruction (``rec`` as stored in a job document)."""
    if shape == "strip":
        from .compose import strip_layout
        lay = [l for l in strip_layout(pieces, rec["order"]) if not l.get("gap")]
        return merge_page([pieces[l["id"]] for l in lay], [(l["x"], l["y"]) for l in lay], close=False,
                          scrub=False)
    if shape == "grid":
        ws = [p.width for p in pieces.values()]
        hs = [p.height for p in pieces.values()]
        cw, ch = int(np.median(ws)), int(np.median(hs))
        cells = [(pid, j * cw, i * ch) for i, row in enumerate(rec.get("grid") or [])
                 for j, pid in enumerate(row) if pid is not None and pid in pieces]
        return merge_page([pieces[c[0]] for c in cells], [(c[1], c[2]) for c in cells], close=False,
                          scrub=False)
    # torn: positions from the solver; strips laid left to right can be slid together
    pos = (rec.get("extra") or {}).get("positions") or {}
    rot = (rec.get("extra") or {}).get("rotations") or {}
    ids = [i for i in pos if i in pieces]
    plist = [pieces[i] for i in ids]
    if any(abs(rot.get(i, 0.0)) > 1e-6 for i in ids):
        from ..solve.torn import deskew_pieces
        plist = deskew_pieces(plist, [rot.get(i, 0.0) for i in ids])
    one_row = rec.get("method") in ("as-laid", "torn-strips")
    if one_row:
        order = sorted(range(len(ids)), key=lambda k: pos[ids[k]][0])
        plist = [plist[k] for k in order]
        ids = [ids[k] for k in order]
    return merge_page(plist, [tuple(pos[i]) for i in ids], close=one_row)
