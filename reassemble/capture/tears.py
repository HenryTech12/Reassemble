"""Separate torn strips that touch or overlap in the photo.

People rarely lay torn pieces out with neat gaps: they put them back roughly in place,
edges touching, some overlapping.  The paper then shows up as one large white region.
This module cuts that region along the tears.

Why this works: a tear between two strips running top to bottom leaves *some* vertical
trace almost everywhere along its length: a dark gap where the background shows
through, a thin shadow cast by the upper strip's edge, or at least a brightness step
between the two strips.  Ruled lines and the edges of handwriting are mostly
horizontal or short.  So we look for top-to-bottom paths (dynamic programming,
like seam carving) that follow dark, vertically-oriented edges, accept the ones that
run on tear evidence for most of their length, and cut the paper along them.

Limitations: strips must be roughly upright (tears roughly vertical) and side by side.
Where one strip covers another, the hidden part is lost: the cut follows the visible
edge, and the strip underneath is cut short there.  Pieces lying across each other at
large angles, or crumpled, are not handled.
"""
from __future__ import annotations

import cv2
import numpy as np

WORK = 900  # px, long side of the image the seams are searched on
PAPER_R = 0.6  # paper = at least this fraction of the local paper brightness


def relative_whiteness(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whiteness (CIELAB lightness minus a colourfulness penalty) and the same relative to
    the local brightest paper, so paper in shadow (a curled strip, the photographer's
    hand) still scores ~1 while the gaps and the coloured background score low."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    W = np.clip(lab[..., 0] - 3 * np.maximum(chroma - 12, 0), 0, 255)
    s = max(W.shape) // 12 | 1
    env = cv2.GaussianBlur(cv2.dilate(W, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))), (0, 0), s / 2)
    return W, W / np.maximum(env, 1)


def _best_seam(C: np.ndarray, y0: int, y1: int) -> tuple[np.ndarray, float]:
    """Cheapest 8-connected top-to-bottom path through rows y0..y1 of cost image C."""
    Wd = C.shape[1]
    acc = C[y0].copy()
    back = np.zeros((y1 - y0 + 1, Wd), np.int8)
    cols = np.arange(Wd)
    for i, y in enumerate(range(y0 + 1, y1 + 1), 1):
        three = np.stack([np.r_[np.inf, acc[:-1]], acc, np.r_[acc[1:], np.inf]])
        a = three.argmin(0)
        acc = three[a, cols] + C[y]
        back[i] = a - 1
    x = int(acc.argmin())
    path = [x]
    for i in range(y1 - y0, 0, -1):
        x += int(back[i][x])
        path.append(x)
    return np.array(path[::-1]), float(acc.min()) / (y1 - y0 + 1)


def split_along_tears(img_bgr: np.ndarray, max_seams: int = 12, min_evidence: float = 0.5,
                      notes: list[str] | None = None) -> np.ndarray | None:
    """Label image (same size as ``img_bgr``) of the pieces, or None if no usable cut.

    0 = background, 1..n = pieces."""
    H0, W0 = img_bgr.shape[:2]
    k = WORK / max(H0, W0)
    small = cv2.resize(img_bgr, (max(1, int(W0 * k)), max(1, int(H0 * k))), interpolation=cv2.INTER_AREA)
    W, R = relative_whiteness(small)
    paper = (R > PAPER_R) & (W > 0.5 * np.percentile(W, 99.5))
    paper = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(paper.astype(np.uint8))
    if n < 2:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    # the region the strips occupy, gaps between them included
    blob = cv2.morphologyEx((lab == big).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
    width = blob.sum(1)
    rows = np.flatnonzero(width > 0.4 * width.max())
    if len(rows) < 50:
        return None
    y0, y1 = int(rows[0]), int(rows[-1])
    H, Wd = R.shape

    # cost: low on dark gaps, thin dark vertical lines and vertical brightness steps
    C = np.clip(R, 0, 1.2).astype(np.float32)
    blackhat = cv2.morphologyEx(W.astype(np.float32), cv2.MORPH_BLACKHAT, np.ones((1, 9), np.uint8))
    C -= np.clip(blackhat / 60, 0, 0.6)
    Wb = cv2.GaussianBlur(W.astype(np.float32), (0, 0), 1.5)
    gx = np.abs(cv2.Sobel(Wb, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(Wb, cv2.CV_32F, 0, 1, ksize=3))
    C -= 0.5 * np.clip((gx - gy) / 80, 0, 1)
    # seams must run *between* paper, not around the outside of it
    inside = np.zeros((H, Wd), bool)
    for y in range(H):
        xs = np.flatnonzero(blob[y])
        if len(xs) and xs[-1] - xs[0] > 30:
            inside[y, xs[0] + 15:xs[-1] - 15] = True
    C[~inside] = 3.0

    # Handwriting and ruled-line breaks punch small holes in the paper mask; fill them
    # (ink is part of the piece).  Tears leave long, tall gaps, which stay.
    nh, hl, hst, _ = cv2.connectedComponentsWithStats((blob & ~paper).astype(np.uint8), connectivity=4)
    small_hole = (hst[:, cv2.CC_STAT_AREA] < 600) & (hst[:, cv2.CC_STAT_HEIGHT] < 50)
    small_hole[0] = False
    paper = paper | small_hole[hl]
    # ink touching a crack joins the crack's hole; keep only the tall (crack-like) parts
    holes = (blob & ~paper).astype(np.uint8)
    tall = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8)) > 0
    paper = paper | ((holes > 0) & ~cv2.dilate(tall.astype(np.uint8), np.ones((3, 5), np.uint8)).astype(bool))
    gaps = (blob & ~paper).astype(np.uint8)
    _, gaplab = cv2.connectedComponents(gaps)
    Cw = C.copy()
    rr = np.arange(y0, y1 + 1)
    cut = np.zeros((H, Wd), np.uint8)
    accepted = 0
    for _ in range(max_seams):
        p, _cost = _best_seam(Cw, y0, y1)
        evidence = float(np.mean(C[rr, p] < 0.8))   # fraction of the path on tear evidence
        for y, x in zip(rr, p):
            Cw[y, max(0, x - 20):x + 21] += 2
        if evidence < min_evidence:
            continue
        # a gap has two sides; once a seam has used a gap, don't let another run down its
        # other side and slice a sliver off the neighbouring strip
        hit = np.unique(gaplab[rr, p])
        hit = hit[hit > 0]
        if len(hit):
            Cw[cv2.dilate(np.isin(gaplab, hit).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] += 2
        for y, x in zip(rr, p):
            cut[y, max(0, x - 1):x + 2] = 1
        cut[:y0, max(0, p[0] - 1):p[0] + 2] = 1       # carry the cut straight on past the ends
        cut[y1:, max(0, p[-1] - 1):p[-1] + 2] = 1
        accepted += 1
    if accepted == 0:
        return None
    pieces = (cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0)
    pieces &= blob & (cut == 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(pieces.astype(np.uint8), connectivity=4)
    if n < 3:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i in range(n - 1) if areas[i] > 0.03 * areas.max()]
    out = np.zeros((H, Wd), np.int32)
    for j, i in enumerate(keep, 1):
        # fill handwriting holes: ink is part of the piece
        m = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        out[(filled > 0) & (out == 0) & (cut == 0)] = j
    if notes is not None:
        notes.append(f"pieces touched or overlapped: cut along {accepted} tear line(s) into {len(keep)} pieces")
    return cv2.resize(out.astype(np.float32), (W0, H0), interpolation=cv2.INTER_NEAREST).astype(np.int32)
