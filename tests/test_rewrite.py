"""Reading the text off a page and writing it out again on a fresh page."""
import numpy as np
from PIL import Image

from reassemble.render.rewrite import rewrite_page
from reassemble.verify.handwriting import find_lines, tidy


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
