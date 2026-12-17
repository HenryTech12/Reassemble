"""Reading the text off a page and writing it out again on a fresh page."""
import numpy as np
import pytest

from reassemble.render.rewrite import rewrite_page
from reassemble.verify.handwriting import find_lines, read_page, tidy, trocr_available


def test_rewrite_draws_ink_on_ruled_paper_and_wraps():
    short = np.asarray(rewrite_page("Dogs are gentle species aren't they"))
    assert short.shape[1] == 1700
    ink = (short[..., 2].astype(int) - short[..., 0] > 40) & (short.mean(2) < 140)   # blue ink
    assert ink.sum() > 3000
    long = rewrite_page("word " * 120)            # must wrap onto more lines, page grows
    assert long.height > short.shape[0]


def test_lines_are_found_on_a_written_page():
    page = np.asarray(rewrite_page("The meeting moved to Thursday\nPlease bring the forms\nThanks"))
    boxes = find_lines(page)
    assert len(boxes) == 3
    assert all(b[1] < c[1] for b, c in zip(boxes, boxes[1:]))     # top to bottom


def test_blank_page_has_no_lines():
    assert find_lines(np.full((400, 600, 3), 250, np.uint8)) == []


def test_tidy_fixes_near_misses_only():
    assert tidy("Dogs are gentte arent they") == "Dogs are gentle aren't they"
    assert tidy("xqzt") == "xqzt"                  # nothing close: left alone


needs_model = pytest.mark.skipif(not trocr_available(), reason="handwriting model not downloaded "
                                 "(python -m reassemble.cli fetch-trocr)")


@needs_model
def test_handwriting_is_read_back_exactly():
    img = rewrite_page("Dogs are gentle species aren't they")
    r = read_page(img)
    assert r["engine"].startswith("handwriting")
    assert r["text"] == "Dogs are gentle species aren't they"


@needs_model
def test_damaged_page_is_not_made_up():
    """On the torn, overlapping photo the model would produce fluent English that isn't on
    the page ("a few months", "Perhaps"); unsure lines must be left out, not shown."""
    from pathlib import Path
    import cv2
    from reassemble.capture.pipeline import capture
    from reassemble.pipeline import layout_reconstruction
    from reassemble.render.merge import page_image
    pieces, rep = capture(cv2.imread(str(Path(__file__).parent / "fixtures" / "torn_strips_overlapping.jpg")))
    page = page_image({p.id: p for p in pieces}, "torn", layout_reconstruction(pieces, rep.layout).to_dict())
    r = read_page(page)
    for bad in ("months", "Perhaps", "eight", "Americans"):
        assert bad not in r["text"]
    assert "couldn't read" in r["note"].lower() or r["text"]
