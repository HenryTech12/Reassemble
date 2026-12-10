"""Photo / scan of pieces on a dark background -> clean RGBA ``Piece`` objects.

Steps, each chosen for robustness rather than cleverness:

1. **Rectify** (perspective correction).  If at least three of the four ArUco markers of
   the printed capture mat are visible, their corners give an exact homography to the
   mat's frame.  Without markers we skip rectification (a flatbed scan needs none).
2. **Flat-field** the illumination.  A phone photo is brighter in the middle and darker at
   the edges.  We estimate that slowly varying light field from the *background* (a
   heavily blurred version of the image with the pieces masked out) and divide by it.
3. **Segment** paper from background: Otsu threshold on lightness, a little morphology,
   then connected components.  Pieces that touch are split with a distance-transform
   watershed (narrow necks between two strips become the watershed lines).
4. **Deskew** each piece with the PCA long axis of its mask, crop, keep the mask as alpha.
5. **Normalise height** so all strips have the same height (they came from one page).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..model import Piece

ERODE = 2  # px shaved off each piece boundary at 2x capture resolution (mixed paper/background colour; 1 too little, 3 too much in our tests)
from ..synth.photo import MARKER_IDS, MAT_H, MAT_W, aruco_dict, marker_corners_mat
from ..features.normalize import mask_angle
from ..synth.shredders import rotate_rgba


@dataclass
class CaptureReport:
    rectified: bool = False
    markers_found: int = 0
    n_components: int = 0
    n_pieces: int = 0
    split_by_watershed: int = 0
    mat_scale: float = 1.0       # resolution of the rectified frame (mat units -> px)
    input_scale: float = 1.0     # resize applied to the photo before processing
    rejected_small: int = 0
    notes: list[str] = field(default_factory=list)
    # set when the pieces were cut out of one touching/overlapping layout: each piece's
    # top-left corner in the photo (rectified frame), i.e. the arrangement as laid
    layout: dict[str, list[int]] | None = None


def find_markers(img_bgr: np.ndarray) -> dict[int, np.ndarray]:
    det = cv2.aruco.ArucoDetector(aruco_dict(), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in MARKER_IDS:
                out[MARKER_IDS.index(int(i))] = c.reshape(4, 2)
    return out


def rectify(img_bgr: np.ndarray, report: CaptureReport, scale: float = 2.0,
            found: dict[int, np.ndarray] | None = None) -> np.ndarray:
    """Warp the photo into the mat frame using the ArUco markers (needs >= 3 markers).

    ``scale`` is the mat-frame resolution (1.0 = MAT_W x MAT_H px); 2.0 keeps roughly the
    resolution of a phone photo so the 1-px boundary loss stays small relative to strokes.
    """
    if found is None:
        found = find_markers(img_bgr)
    report.markers_found = len(found)
    if len(found) < 3:
        report.notes.append("fewer than 3 mat markers found: no perspective correction")
        return img_bgr
    # Never upsample beyond the photo's own resolution: that costs memory (4x the pixels
    # at 2x) without adding detail.  Native scale = marker spacing in the photo divided by
    # marker spacing on the mat.
    ref1 = marker_corners_mat(1.0)
    ks = sorted(found)
    a, b = ks[0], ks[-1]
    native = float(np.linalg.norm(found[a].mean(0) - found[b].mean(0)) /
                   max(np.linalg.norm(ref1[a].mean(0) - ref1[b].mean(0)), 1e-6))
    scale = float(np.clip(min(scale, native * 1.05), 0.6, scale))
    report.notes.append(f"rectified at mat scale {scale:.2f}")
    report.mat_scale = scale
    ref = marker_corners_mat(scale)
    src = np.concatenate([found[k] for k in sorted(found)]).astype(np.float32)
    dst = np.concatenate([ref[k] for k in sorted(found)]).astype(np.float32)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    report.rectified = True
    W, Hh = int(MAT_W * scale), int(MAT_H * scale)
    out = cv2.warpPerspective(img_bgr, H, (W, Hh), flags=cv2.INTER_CUBIC, borderValue=(20, 20, 20))
    # paint over the markers (and their white frames) so they are not taken as pieces
    for c in ref.values():
        x0, y0 = c.min(0).astype(int) - int(20 * scale)
        x1, y1 = c.max(0).astype(int) + int(20 * scale)
        out[max(0, y0):y1, max(0, x0):x1] = np.median(out[Hh // 2 - 5:Hh // 2 + 5, 5:15], axis=(0, 1))
    return out


def lightness(img_bgr: np.ndarray) -> np.ndarray:
    """'Whiteness' used to tell paper from background: CIELAB lightness minus a penalty
    for colourfulness, lightly blurred.  For white or grey paper on a dark surface this is
    plain lightness; anything colourful (a printed notebook cover, a pastel table) scores
    low even when it is as bright as paper.  A little chroma is tolerated: paper under
    warm or cool light is slightly tinted too."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    chroma = np.abs(lab[..., 1].astype(np.int16) - 128) + np.abs(lab[..., 2].astype(np.int16) - 128)
    score = np.clip(lab[..., 0].astype(np.int16) - 3 * np.maximum(chroma - 16, 0), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(score, (5, 5), 0)


def paper_mask(img_bgr: np.ndarray, level: float | None = None) -> np.ndarray:
    """Paper vs background: Otsu threshold on lightness (or a given ``level``), cleaned up."""
    L = lightness(img_bgr)
    if level is None:
        _, m = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, m = cv2.threshold(L, level, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # fill holes (dark ink blobs inside a piece must stay paper)
    filled = m.copy()
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(filled, ff, (0, 0), 255)
    return m | cv2.bitwise_not(filled)


def flat_field(img_bgr: np.ndarray, mask: np.ndarray, down: int = 16, rows: int = 256) -> np.ndarray:
    """Divide out uneven lighting, estimated on the paper itself.

    Paper is (roughly) uniformly white, so a heavy blur of the image *restricted to paper
    pixels* (normalised convolution) is an estimate of the light falling on each point.
    The light field is smooth by definition, so we estimate it on a ``down``-times smaller
    image, and apply it in bands of ``rows`` rows so no full-size float copy of the photo
    is ever made (that alone needed ~400 MB on a phone photo).
    """
    h, w = img_bgr.shape[:2]
    sw, sh = max(1, w // down), max(1, h // down)
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.resize((mask > 0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = (m > 0.9).astype(np.float32)
    sig = max(sh, sw) / 12
    num = cv2.GaussianBlur(small * m[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)[..., None]
    light_small = num / np.maximum(den, 1e-3)
    target = (light_small[m > 0].mean(0) if m.any() else np.full(3, 230.0)).astype(np.float32)
    gain_small = target / np.maximum(light_small, 1.0)
    # Far from any paper the estimate has no support (den ~ 0) and the gain explodes,
    # turning dark background white.  Lighting only varies so much across one photo:
    # no correction where there's no paper nearby, and cap it elsewhere.
    gain_small = np.where(den > 0.02, np.clip(gain_small, 0.6, 1.8), 1.0).astype(np.float32)
    out = np.empty_like(img_bgr)
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        # gain for this band, interpolated from the small map
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / h * sh - 0.5
        band_gain = cv2.resize(gain_small, (w, sh), interpolation=cv2.INTER_LINEAR)  # (sh, w, 3)
        g = cv2.remap(band_gain, np.zeros((y1 - y0, w), np.float32) + np.arange(w, dtype=np.float32)[None],
                      np.repeat(ys[:, None], w, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[y0:y1] = np.clip(img_bgr[y0:y1].astype(np.float32) * g, 0, 255).astype(np.uint8)
    return out


def _cores_side_by_side(comp: np.ndarray, markers: np.ndarray, nm: int, half_width: float) -> bool:
    """True if distance-transform cores are spread *across* the blob's long axis.

    Two touching strips give two cores next to each other; one strip with a few ink
    dents gives several cores in a line along it.  We project core centroids on the
    blob's short (PCA) axis and require a spread of more than one piece half-width.
    """
    ys, xs = np.nonzero(comp)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    mu = pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((pts - mu).T))
    short = evecs[:, np.argmin(evals)]
    proj = []
    for k in range(1, nm):
        cy, cx = np.argwhere(markers == k).mean(0)
        proj.append((np.array([cx, cy]) - mu) @ short)
    return (max(proj) - min(proj)) > half_width


def split_touching(mask: np.ndarray, report: CaptureReport, min_area: int) -> np.ndarray:
    """Label pieces; split touching ones with a distance-transform watershed."""
    n, lab = cv2.connectedComponents(mask)
    report.n_components = n - 1
    areas = np.bincount(lab.ravel())
    med = np.median(areas[1:][areas[1:] >= min_area]) if (areas[1:] >= min_area).any() else 0
    out = np.zeros_like(lab)
    nxt = 1
    for k in range(1, n):
        comp = (lab == k).astype(np.uint8)
        if areas[k] < min_area:
            report.rejected_small += 1
            continue
        if True:
            # Touching pieces form one blob with a narrow neck.  The distance transform
            # peaks in the middle of each piece, so thresholding it at 60 % of its max
            # leaves one "core" per piece; more than one core => split by watershed.
            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            _, core = cv2.threshold(dist, 0.6 * dist.max(), 255, cv2.THRESH_BINARY)
            nm, markers = cv2.connectedComponents(core.astype(np.uint8))
            if nm > 2 and not _cores_side_by_side(comp, markers, nm, dist.max()):
                nm = 2  # several cores *along* one strip (ink dents), not touching pieces
            if nm > 2:
                markers = markers + 1
                markers[comp == 0] = 0
                markers[(comp == 1) & (core == 0)] = 0
                ws = cv2.watershed(cv2.cvtColor(comp * 255, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
                for m_id in range(2, nm + 1):
                    sel = (ws == m_id) & (comp == 1)
                    if sel.sum() >= min_area:
                        out[sel] = nxt
                        nxt += 1
                report.split_by_watershed += 1
                continue
        out[comp == 1] = nxt
        nxt += 1
    return out


def _rotate_u8(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate an 8-bit image about its centre, expanding the canvas (no float copies)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)


class CaptureError(Exception):
    """A photo we cannot segment; the message is written for the person who took it."""


def extract_piece(img_bgr: np.ndarray, region: np.ndarray, pid: str, repair: bool = True,
                  deskew: bool = True) -> Piece:
    """Crop one labelled region, deskew it (strips only), return RGBA.

    ``repair`` straightens the long edges of strips; the caller turns it off for a set of
    hand-torn pieces (the decision is made over the whole set, see ``capture``)."""
    bx, by, bw, bh = cv2.boundingRect(region.astype(np.uint8))
    pad = 6
    y0, y1 = max(0, by - pad), min(region.shape[0], by + bh + pad)
    x0, x1 = max(0, bx - pad), min(region.shape[1], bx + bw + pad)
    rgb = np.ascontiguousarray(img_bgr[y0:y1, x0:x1, ::-1])
    m = region[y0:y1, x0:x1].astype(np.uint8) * 255
    # PCA of the mask: deviation of the long axis from vertical (pieces are assumed to be
    # laid roughly upright, i.e. within +/-45 degrees; a 180-degree flip can't be told apart)
    ang = mask_angle(m > 0)
    elongated = max(m.shape) > 2.5 * min(m.shape)
    # Rotate colour and mask *separately* (colour fully opaque, so pixels just outside the
    # thresholded mask keep their real colour for the edge repair), in 8-bit: a float
    # RGBA copy of a large piece costs 4x the memory.  Only strips are deskewed.
    rotated = deskew and elongated and abs(ang) > 0.05
    if rotated:
        rgb, m = _rotate_u8(rgb, -ang), _rotate_u8(m, -ang)
    rgba = np.dstack([rgb, np.where(m > 127, 255, 0).astype(np.uint8)])
    del rgb, m
    if repair and rgba.shape[0] > 2.5 * rgba.shape[1]:
        rgba = repair_strip_edges(rgba)  # straight cut edges only: never flatten a tear
    if ERODE:
        # shave the outermost pixel: a mix of paper and background colour
        a = cv2.erode(rgba[..., 3], np.ones((1, 2 * ERODE + 1), np.uint8))
        rgba[..., 3] = a
    bx, by, bw, bh = cv2.boundingRect(rgba[..., 3])
    rgba = rgba[by:by + bh, bx:bx + bw].copy()
    rgba[rgba[..., 3] == 0, :3] = 0
    meta_extra = {} if rotated else {"origin": [int(x0 + bx), int(y0 + by)]}  # top-left in img_bgr
    return Piece(id=pid, image=rgba, meta={**meta_extra, "source_bbox": [int(x0), int(y0), int(x1), int(y1)],
                                            "rotation_deg": float(ang) if rotated else 0.0,
                                            "centre": [float(bx + bw / 2), float(by + bh / 2)]})


def edge_raggedness(mask: np.ndarray) -> float:
    """Median deviation (px) of the left/right outline from a straight line.

    Shredder cuts are straight (well under a pixel or two, even after capture noise);
    hand tears wander by several pixels.  Rows on the strip's ends are ignored."""
    h, w = mask.shape
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 20:
        return 0.0
    rows = rows[int(0.05 * len(rows)):int(0.95 * len(rows))]
    devs = []
    for side in ("left", "right"):
        x = np.argmax(mask[rows], 1) if side == "left" else w - 1 - np.argmax(mask[rows][:, ::-1], 1)
        fit = np.polyval(np.polyfit(rows, x, 1), rows)
        devs.append(float(np.median(np.abs(x - fit))))
    return max(devs)


TORN_RAGGEDNESS = 1.6   # px; median over a set (shredder sets ~0.7, torn sets 2-4)


def is_ragged(mask: np.ndarray, tol: float = TORN_RAGGEDNESS) -> bool:
    return edge_raggedness(mask) > tol


def repair_strip_edges(rgba: np.ndarray, window: int = 41) -> np.ndarray:
    """Give back the ink that thresholding stole from a strip's edges.

    On a dark background, dark ink touching the cut edge is indistinguishable from the
    background by brightness, so the mask gets a *dent* exactly where the most useful
    pixels for matching are.  A cut edge is locally straight, so we estimate it per row
    with a rolling median of the boundary position and fill any row whose boundary sits
    to that line.  Clear outward bulges (real fraying) are kept.
    The colours of the refilled pixels come from the image itself (they were cropped
    with a margin), so ink at the edge reappears.
    """
    from scipy.ndimage import median_filter

    m = rgba[..., 3] > 127
    h, w = m.shape
    has = m.any(1)
    if has.sum() < 10:
        return rgba
    left = np.where(has, np.argmax(m, 1), np.nan)
    right = np.where(has, w - 1 - np.argmax(m[:, ::-1], 1), np.nan)
    rows = np.arange(h)
    fill = lambda a: np.interp(rows, rows[has], a[has])
    left, right = fill(left), fill(right)
    lf = median_filter(left, size=window, mode="nearest")
    rf = median_filter(right, size=window, mode="nearest")
    # snap to the smoothed edge line; only clear outward bulges (> 2 px, real fraying)
    # survive.  Thresholding noise otherwise leaves a 1-px jagged edge that ruins the
    # row-by-row seam comparison.
    new_l = np.where(left < lf - 2, left, np.round(lf)).astype(int)
    new_r = np.where(right > rf + 2, right, np.round(rf)).astype(int)
    xs = np.arange(w)[None, :]
    newm = (xs >= new_l[:, None]) & (xs <= new_r[:, None])
    top, bot = np.flatnonzero(has)[[0, -1]]
    newm[:top] = False
    newm[bot + 1:] = False
    out = rgba.copy()
    out[..., 3] = np.where(newm | m, 255, 0).astype(np.uint8)
    return out


def normalise_heights(pieces: list[Piece], tol: float = 0.08) -> list[Piece]:
    """Resize pieces whose height is within ``tol`` of the median to exactly the median
    (small scale differences across the photo after rectification)."""
    if not pieces:
        return pieces
    H = int(np.median([p.height for p in pieces]))
    out = []
    for p in pieces:
        if p.height != H and abs(p.height - H) / H < tol:
            w = max(1, int(round(p.width * H / p.height)))
            img = cv2.resize(p.image, (w, H), interpolation=cv2.INTER_AREA)
            img[..., 3] = np.where(img[..., 3] > 127, 255, 0)
            p = Piece(id=p.id, image=img, meta=p.meta)
        out.append(p)
    return out


def to_mat_coords(rep: "CaptureReport", xy, truth_scale: float) -> "np.ndarray":
    """Convert a captured piece centre to the mat frame of a simulated photo's truth file
    (which is expressed at mat scale ``truth_scale``)."""
    xy = np.asarray(xy, float)
    if rep.rectified:
        return xy * truth_scale / rep.mat_scale
    return xy / rep.input_scale  # unrectified: photo pixel coordinates


def _looks_wrong(labels: np.ndarray, max_pieces: int) -> bool:
    """Segmentation that can't be a set of separate pieces: one region covering a large
    part of the photo, or far too many fragments."""
    n = int(labels.max())
    if n == 0 or n > max_pieces:
        return True
    areas = np.bincount(labels.ravel())[1:]
    return bool(areas.max() > 0.22 * labels.size and (n <= 2 or areas.max() > 0.6 * areas.sum()))


def _strict_paper_mask(small: np.ndarray, level: float) -> np.ndarray:
    """Paper mask for bright, colourful or cluttered backgrounds.

    Paper is the *whitest* thing in the photo: tie the threshold to the brightest paper
    actually present (99.5th percentile), and keep only regions that contain some truly
    white "seed" pixels (hysteresis), so grey or pastel patches of background are dropped.
    The stricter threshold can cut a narrow strip in two along a line of text; text lines
    are horizontal and thin, so gaps are closed *vertically* only (neighbouring pieces,
    separated sideways, don't merge)."""
    Ls = lightness(small)
    ref = float(np.percentile(Ls, 99.5))
    mask = paper_mask(small, max(level, 140.0, 0.75 * ref))
    k_v = max(3, int(0.02 * small.shape[0]) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_v)))
    n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(mask)
    seeds = Ls > 0.9 * ref
    seed_count = np.bincount(lab_c.ravel(), weights=seeds.ravel(), minlength=n_c)
    biggest = st_c[1:, cv2.CC_STAT_AREA].max() if n_c > 1 else 0
    keep = np.zeros(n_c, bool)
    for c in range(1, n_c):
        area = st_c[c, cv2.CC_STAT_AREA]
        keep[c] = seed_count[c] >= 0.05 * area and area >= 0.1 * biggest
    return np.where(keep[lab_c], 255, 0).astype(np.uint8)


def capture(img_bgr: np.ndarray, min_area_frac: float = 0.0005, normalise: bool = True,
            mat_scale: float = 2.0, out_scale: float = 1.0, max_side: int = 7000,
            max_pieces: int = 150, work_side: int = 1800) -> tuple[list[Piece], CaptureReport]:
    """Full pipeline; returns pieces ordered left-to-right as they lay on the mat.

    ``out_scale`` resizes the final pieces (e.g. 0.5 to bring a 2x capture back to the
    ~100 dpi the learned matcher was trained on)."""
    rep = CaptureReport()
    # Markers are found on the full-resolution photo (greyscale only, cheap): after
    # shrinking a large photo they can become too small to decode reliably.
    found = find_markers(img_bgr)
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:  # more pixels than useful; also bounds memory
        f = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        rep.input_scale = f
        found = {k: v * f for k, v in found.items()}
    full = rectify(img_bgr, rep, mat_scale, found)
    del img_bgr

    # Find the pieces on a small working copy (masks, labels and the watershed are the
    # memory-hungry steps), then cut each piece out of the full-resolution image and
    # recompute its exact outline there: piece edges keep full detail, which matching
    # needs, while memory stays bounded (a phone photo used to need ~1 GB).
    k = min(1.0, work_side / max(full.shape[:2]))
    shrink = (lambda im: cv2.resize(im, (max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k))),
                                    interpolation=cv2.INTER_AREA)) if k < 1 else (lambda im: im)
    small0 = shrink(full)
    L0 = lightness(small0)
    # Light estimate for flat-fielding: only the clearly white pixels (paper).  Using a
    # looser mask lets bright *coloured* background into the estimate, and dividing by it
    # tints the paper next to it, which then no longer looks like paper.
    m0 = np.where(L0 > max(140.0, 0.85 * float(np.percentile(L0, 99.5))), 255, 0).astype(np.uint8)
    # Light background: most of the photo is genuinely white (whiteness well above a
    # coloured or dark surface), so pieces can't stand out from it.
    white_frac = float((L0 > 175).mean())
    del small0, L0
    if white_frac > 0.6:
        raise CaptureError(
            f"The background looks light ({white_frac:.0%} of the photo is white), so the pieces "
            "can't be told apart from it. Lay them on something dark (a dark cloth, a black bag, or the "
            "printable capture mat) and photograph them from above.")
    full = flat_field(full, m0)
    del m0
    small = shrink(full)
    level, _ = cv2.threshold(lightness(small), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    outline_level = level
    min_area = int(min_area_frac * small.shape[0] * small.shape[1])
    # First the plain segmentation (Otsu), which is the most accurate on the intended
    # setup: pieces on a dark, plain surface.  Only if that clearly fails (one giant
    # region, or a cloud of fragments: a bright or busy background) use the strict one.
    labels = split_touching(paper_mask(small, level), rep, min_area)
    if _looks_wrong(labels, max_pieces):
        strict = _strict_paper_mask(small, level)
        labels_s = split_touching(strict, rep, min_area)
        del strict
        if not _looks_wrong(labels_s, max_pieces) or labels_s.max() >= 1:
            labels = labels_s
            outline_level = max(level, 140.0, 0.75 * float(np.percentile(lightness(small), 99.5)))
            rep.notes.append("busy or colourful background: used the strict paper threshold")
    refine = True   # recompute each piece's outline on the full-resolution crop
    if labels.max() >= 1:
        areas = np.bincount(labels.ravel())[1:]
        if areas.max() > 0.22 * labels.size and (labels.max() <= 2 or areas.max() > 0.6 * areas.sum()):
            # One big white region: pieces laid touching or overlapping.  Try cutting it
            # along the tears before giving up.
            from .tears import split_along_tears
            cut = split_along_tears(small, notes=rep.notes)
            if cut is None or cut.max() < 2:
                raise CaptureError(
                    f"Found one large connected region covering {areas.max() / labels.size:.0%} of the photo "
                    "instead of separate pieces, and couldn't find the tear lines inside it. Usually the "
                    "pieces overlap a lot (or the page isn't torn yet). Lay the pieces flat with a small gap "
                    "between them, not overlapping, on a plain dark surface, and photograph from directly above.")
            labels = cut
            refine = False   # the cut outlines are the pieces; a fresh threshold would re-merge them
    del small
    n_found = int(labels.max())
    if n_found > max_pieces:
        raise CaptureError(
            f"Found {n_found} separate fragments, far more than a shredded page has. The background is "
            "probably patterned or cluttered: lay the pieces on a plain, dark surface and try again.")
    H, W = full.shape[:2]
    regions = []
    for lab_id in range(1, n_found + 1):
        ys, xs = np.nonzero(labels == lab_id)
        if len(ys) == 0:
            continue
        pad = 8
        y0, y1 = max(0, int(ys.min() / k) - pad), min(H, int((ys.max() + 1) / k) + pad)
        x0, x1 = max(0, int(xs.min() / k) - pad), min(W, int((xs.max() + 1) / k) + pad)
        crop = full[y0:y1, x0:x1]
        # this piece's own label, upsampled and slightly dilated, keeps neighbours out
        own = (labels[int(y0 * k):int(np.ceil(y1 * k)), int(x0 * k):int(np.ceil(x1 * k))] == lab_id).astype(np.uint8)
        own = cv2.resize(own, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        if refine:
            own = cv2.dilate(own, np.ones((5, 5), np.uint8), iterations=max(1, int(round(1 / k))))
            region = (paper_mask(crop, outline_level) > 0) & (own > 0)
        else:
            # smooth the upsampled outline (it was found at reduced resolution)
            region = cv2.GaussianBlur(own.astype(np.float32), (0, 0), max(1.0, 0.5 / k)) > 0.5
        if region.sum() < 50:
            continue
        regions.append((x0, y0, x1, y1, region))
    # Shredded or hand-torn?  Decide over the whole set, not piece by piece: a single
    # shredder strip can look a little ragged (a frayed corner, a fold) and a single torn
    # strip can happen to be fairly straight.  Shredder sets have a median well under a
    # pixel; torn sets several pixels.
    rag = [edge_raggedness(r[4]) for r in regions if r[4].shape[0] > 2.5 * r[4].shape[1]]
    torn = bool(rag) and float(np.median(rag)) > TORN_RAGGEDNESS
    if torn:
        rep.notes.append(f"hand-torn edges (median raggedness {np.median(rag):.1f}px): edges kept as they are")
    pieces = []
    for x0, y0, x1, y1, region in regions:
        # pieces cut out of a touching layout keep their pose: the layout is the evidence
        p = extract_piece(full[y0:y1, x0:x1], region, f"c{len(pieces):03d}", repair=not torn and refine,
                          deskew=refine)
        if not refine:
            ox, oy = p.meta["origin"]
            p.meta["layout_xy"] = [int(x0 + ox), int(y0 + oy)]
        mo = cv2.moments(region.astype(np.uint8), binaryImage=True)
        p.meta["centre"] = [float(x0 + mo["m10"] / mo["m00"]), float(y0 + mo["m01"] / mo["m00"])]
        p.meta["source_bbox"] = [x0, y0, x1, y1]
        pieces.append(p)
    del regions
    del labels
    pieces.sort(key=lambda p: p.meta["centre"][0])
    for i, p in enumerate(pieces):
        p.id = f"c{i:03d}"
    if out_scale != 1.0:
        for p in pieces:
            h, w = p.image.shape[:2]
            img_s = cv2.resize(p.image, (max(1, int(round(w * out_scale))), max(1, int(round(h * out_scale)))),
                               interpolation=cv2.INTER_AREA)
            img_s[..., 3] = np.where(img_s[..., 3] > 127, 255, 0)
            p.image = img_s
    if not refine:
        rep.layout = {p.id: [int(round(v * out_scale)) for v in p.meta["layout_xy"]] for p in pieces}
    if normalise and not torn and refine:
        pieces = normalise_heights(pieces)  # strips only: never stretch torn outlines
    rep.n_pieces = len(pieces)
    return pieces, rep
