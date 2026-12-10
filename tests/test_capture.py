import numpy as np
import pytest

from reassemble.capture.pipeline import CaptureReport, capture, repair_strip_edges, split_touching, to_mat_coords
from reassemble.metrics import neighbour_accuracy
from reassemble.pipeline import SolveOptions, prepare, solve_prepared
from reassemble.synth.pages import render_page
from reassemble.synth.photo import compose_photo
from reassemble.synth.shredders import Realism, strip_shred


def test_capture_end_to_end_on_simulated_photo():
    page, _ = render_page("memo", 34)
    pieces, truth = strip_shred(page, 16, Realism(noise_sigma=2), seed=34)
    photo, pt = compose_photo(pieces, seed=34)
    cap, rep = capture(photo)
    assert rep.rectified and rep.markers_found >= 3
    assert rep.n_pieces == 16
    # every captured piece maps to a distinct true strip, with the right size
    cen = pt["centres_mat"]
    mp = {p.id: min(cen, key=lambda k: np.linalg.norm(np.array(cen[k]) - to_mat_coords(rep, p.meta["centre"], pt["upscale"]))) for p in cap}
    assert len(set(mp.values())) == 16
    assert all(abs(p.height - 1100 * rep.mat_scale) < 0.03 * 1100 * rep.mat_scale for p in cap)
    prep = prepare(cap)
    rec = solve_prepared(prep, SolveOptions(scorer="handcrafted"))
    order = [mp[x] if x else None for x in rec.order]
    acc = neighbour_accuracy(order, truth["order"], ignore={mp[b] for b in prep.blank})
    assert acc >= 0.7


def test_watershed_splits_touching_pieces():
    mask = np.zeros((300, 200), np.uint8)
    mask[20:280, 40:80] = 255
    mask[20:280, 82:122] = 255
    mask[150:153, 80:82] = 255  # a thin bridge joins the two strips
    mask[20:280, 150:190] = 255
    rep = CaptureReport()
    lab = split_touching(mask, rep, 100)
    assert len([k for k in np.unique(lab) if k > 0]) == 3
    assert rep.split_by_watershed == 1


def test_repair_restores_dented_edges():
    rgba = np.zeros((200, 30, 4), np.uint8)
    rgba[..., :3] = 200
    rgba[:, 5:25, 3] = 255
    rgba[50:60, 5:9, 3] = 0       # dent: ink at the edge was thresholded away
    out = repair_strip_edges(rgba)
    assert (out[50:60, 5:9, 3] == 255).all()
    assert (out[:, :5, 3] == 0).all()


def test_hand_torn_strips_on_colourful_background():
    """Regression for a real test photo: a lined, handwritten page torn top-to-bottom into
    strips by hand, photographed on a colourful cover.  Tears must stay ragged (no edge
    straightening), the pieces must be classed as torn, and the 1D torn-strip solver must
    put them back in order."""
    import cv2
    from reassemble.pipeline import detect_shape, solve_torn_pieces
    from reassemble.synth.shredders import rotate_rgba, torn_shred
    rng = np.random.default_rng(7)
    page, _ = render_page("handwriting", 21)
    pcs, truth = torn_shred(page, 1, 4, amplitude=18, seed=21)
    H, W = 2000, 2400
    # bright, colourful background (a near-white *grey* background is out of scope: it is
    # as white as the paper itself)
    bg = cv2.resize(rng.uniform(40, 200, (6, 8, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    x = 100
    true_order = []
    for p in sorted(pcs, key=lambda p: truth["offsets"][p.id][0]):
        im = rotate_rgba(p.image, rng.uniform(-2, 2))
        h, w = im.shape[:2]
        a = im[..., 3:] / 255.0
        bg[200:200 + h, x:x + w] = bg[200:200 + h, x:x + w] * (1 - a) + im[..., 2::-1] * a
        true_order.append(x + w / 2)
        x += w + 60
    cap, rep = capture(np.clip(bg, 0, 255).astype(np.uint8))
    assert detect_shape(cap) == "torn"
    rec = solve_torn_pieces(cap)
    assert rec.method == "torn-strips"
    # captured ids are sorted left-to-right as laid out, which is the true order here
    strips = [p.id for p in cap if p.height > 0.5 * np.median([q.height for q in cap])]
    assert rec.order == strips


def test_overlapping_pieces_get_a_helpful_message():
    import cv2
    from reassemble.capture.pipeline import CaptureError
    img = np.full((1200, 1600, 3), 40, np.uint8)
    img[200:1000, 300:1300] = 235          # one big paper region = pieces touching
    img[600:604, 300:1300] = 120            # a ruled line, not a gap
    try:
        capture(img)
    except CaptureError as e:
        assert "overlap" in str(e)
    else:
        raise AssertionError("expected a CaptureError")


def test_real_photo_of_overlapping_torn_strips():
    """A real phone photo: a handwritten page ("Dog are gentle species aren't they") torn
    into six strips and laid back roughly in place, touching and overlapping, on a
    colourful notebook cover.  The strips must be cut apart along the tears and kept in
    the order they were laid (outline matching can't work: the overlaps hide the edges)."""
    from pathlib import Path

    import cv2
    from reassemble.pipeline import layout_reconstruction
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "torn_strips_overlapping.jpg"))
    pieces, rep = capture(img)
    assert len(pieces) == 6
    assert rep.layout is not None and set(rep.layout) == {p.id for p in pieces}
    rec = layout_reconstruction(pieces, rep.layout)
    assert rec.method == "as-laid"
    assert rec.order == [f"c{i:03d}" for i in range(6)]
    # each strip spans most of the page height (none cut in half by a false seam)
    assert min(p.height for p in pieces) > 0.5 * max(p.height for p in pieces)
