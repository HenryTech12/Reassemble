"""Read the text on a reassembled page, handwriting included.

Two readers, best first:

* **TrOCR (handwritten), small, run with ONNX Runtime.**  A transformer trained on
  handwritten English lines (IAM).  It reads one *line* at a time, so the page is first
  cut into lines (``find_lines``).  The quantised ONNX export is about 60 MB and runs on
  the CPU without PyTorch, which matters on a 512 MB server.  The files live in
  ``models/trocr/`` (``python -m reassemble.cli fetch-trocr`` downloads them); without
  them this reader is simply skipped.
* **Tesseract** (already used to check strip orders) for printed text.

Neither can read ink that isn't on the page: writing that was hidden under another piece
in the photo, or torn away, is gone.  So the result is a *draft* for a person to check,
and the web app shows it in an editable box before anything is redrawn from it.

Handwriting readings that aren't English words are nudged to the closest dictionary
word when one is very close ("gentte" -> "gentle", "arent" -> "aren't"); capitalised
words (names, places) and anything less certain are left alone.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "trocr"
ENCODER = "encoder_model_quantized.onnx"
DECODER = "decoder_model_quantized.onnx"
TOKENIZER = "tokenizer.json"
MAX_TOKENS = 48            # a handwritten line is rarely longer than this


# --------------------------------------------------------------------------- lines

def rules_mask(m: np.ndarray) -> np.ndarray:
    """Ruled lines and margin lines: long, thin and straight.

    On a reassembled page each piece's lines are tilted a little differently, and ruled
    lines are about as dark as pen strokes, so neither brightness nor a single
    horizontal filter separates them.  Shape does: keep what survives an opening with a
    long thin line at several small angles (a pen stroke is never that long and
    straight), slightly thickened so the line's soft edges go too."""
    H, W = m.shape
    L = max(50, W // 20)
    out = np.zeros_like(m)
    for ang in np.arange(-8, 8.1, 2.0):
        k = np.zeros((L, L), np.uint8)
        c = L // 2
        dx, dy = np.cos(np.radians(ang)) * c, np.sin(np.radians(ang)) * c
        cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1, 1)
        out |= cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    out |= cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(60, H // 8))))
    return cv2.dilate(out, np.ones((3, 3), np.uint8))


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels that are writing: darker than the paper around them, ruled lines removed."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = max(15, (min(gray.shape) // 40) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    diff = cv2.subtract(paper, gray)
    m = (diff > 30).astype(np.uint8)
    m[rules_mask(m) > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 12          # specks of dust aren't letters
    return keep[lab]


def find_lines(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) around each line of writing, top to bottom.

    Letters are joined into words and words into lines by smearing the ink sideways;
    fragments at the same height (a line split by a tear) are merged into one box."""
    m = ink_mask(rgb).astype(np.uint8)
    if m.sum() == 0:
        return []
    ys = np.where(m.any(1))[0]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    big = hs[st[1:, cv2.CC_STAT_AREA] > 30]
    xh = float(np.median(big)) if len(big) else 20.0          # typical letter height
    smear = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (int(xh * 2.2) | 1, max(3, int(xh * 0.25)) | 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(smear, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        ink = m[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].sum()
        if ink < xh * xh * 0.6 or h < xh * 0.4:
            continue
        boxes.append([x, y, x + w, y + h])
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    lines: list[list[int]] = []
    for b in boxes:                       # merge boxes whose middles sit at the same height
        cy = (b[1] + b[3]) / 2
        for L in lines:
            if L[1] - xh * 0.2 <= cy <= L[3] + xh * 0.2 and min(b[3], L[3]) - max(b[1], L[1]) > 0.35 * min(b[3] - b[1], L[3] - L[1]):
                L[:] = [min(L[0], b[0]), min(L[1], b[1]), max(L[2], b[2]), max(L[3], b[3])]
                break
        else:
            lines.append(list(b))
    pad = int(xh * 0.3)
    H, W = m.shape
    out = [(max(0, a - pad), max(0, b - pad), min(W, c + pad), min(H, d + pad)) for a, b, c, d in lines]
    return sorted(out, key=lambda b: b[1])


# --------------------------------------------------------------------------- readers

def trocr_available(model_dir: Path = MODEL_DIR) -> bool:
    return all((model_dir / f).exists() for f in (ENCODER, DECODER, TOKENIZER))


class TrOCR:
    """Greedy decoding with the ONNX encoder/decoder pair (no PyTorch needed)."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1          # small instance; also keeps memory down
        so.enable_cpu_mem_arena = False
        self.enc = ort.InferenceSession(str(model_dir / ENCODER), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(model_dir / DECODER), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(model_dir / TOKENIZER))
        cfg = {}
        for name in ("generation_config.json", "config.json"):
            if (model_dir / name).exists():
                cfg = {**json.loads((model_dir / name).read_text()), **cfg}
        dcfg = cfg.get("decoder", {})
        self.start = int(cfg.get("decoder_start_token_id", dcfg.get("decoder_start_token_id", 2)))
        self.eos = int(cfg.get("eos_token_id", dcfg.get("eos_token_id", 2)))
        self.dec_inputs = {i.name for i in self.dec.get_inputs()}

    @staticmethod
    def _pixels(crop: np.ndarray) -> np.ndarray:
        """384x384, normalised to [-1, 1] like the ViT/DeiT processor."""
        img = Image.fromarray(crop).convert("RGB").resize((384, 384), Image.BICUBIC)
        a = np.asarray(img, np.float32) / 255.0
        a = (a - 0.5) / 0.5
        return a.transpose(2, 0, 1)[None]

    def read_line(self, crop: np.ndarray) -> str:
        hidden = self.enc.run(None, {"pixel_values": self._pixels(crop)})[0]
        ids = [self.start]
        for _ in range(MAX_TOKENS):
            feed = {"input_ids": np.array([ids], np.int64), "encoder_hidden_states": hidden}
            if "encoder_attention_mask" in self.dec_inputs:
                feed["encoder_attention_mask"] = np.ones(hidden.shape[:2], np.int64)
            logits = self.dec.run(None, feed)[0]
            nxt = int(logits[0, -1].argmax())
            if nxt == self.eos:
                break
            ids.append(nxt)
        return self.tok.decode(ids[1:], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def _trocr() -> TrOCR | None:
    if not trocr_available():
        return None
    try:
        return TrOCR()
    except Exception:            # onnxruntime missing or files damaged: fall back
        return None


def _prepare_line(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop a line onto clean white paper with dark ink, the way IAM lines look."""
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    m = ink_mask(crop)
    out = np.full_like(crop, 255)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = np.clip((g.astype(np.float32) - g[m].min(initial=0)) * 1.4, 0, 200).astype(np.uint8) if m.any() else g
    out[m] = np.stack([g[m]] * 3, 1)
    return out


# --------------------------------------------------------------------------- words

@lru_cache(maxsize=1)
def _vocab() -> tuple[frozenset[str], list[str]]:
    from .ocr import load_words
    words = load_words("en")
    return words, sorted(words)


# readers often drop the apostrophe; put it back before any fuzzy matching
CONTRACTIONS = {w.replace("'", ""): w for w in (
    "aren't", "isn't", "wasn't", "weren't", "don't", "doesn't", "didn't", "can't", "couldn't",
    "won't", "wouldn't", "shouldn't", "haven't", "hasn't", "hadn't", "it's", "i'm", "i've",
    "you're", "they're", "we're", "that's", "there's", "let's", "i'll", "you'll", "we'll")}
CONTRACTIONS.pop("its", None); CONTRACTIONS.pop("well", None); CONTRACTIONS.pop("were", None)


def tidy(text: str) -> str:
    """Snap near-miss words to the dictionary (only when the match is close)."""
    words, vocab = _vocab()
    out = []
    for tok in re.findall(r"\S+", text):
        core = re.sub(r"^[^\w']+|[^\w']+$", "", tok)
        lw = core.lower()
        if lw in CONTRACTIONS:
            fix = CONTRACTIONS[lw]
            out.append(tok.replace(core, fix.capitalize() if core[:1].isupper() else fix))
            continue
        # names and places aren't in the dictionary; never "correct" a capitalised word
        if len(lw) < 3 or lw in words or not lw.isalpha() or core[:1].isupper():
            out.append(tok)
            continue
        best = difflib.get_close_matches(lw, [w for w in vocab if abs(len(w) - len(lw)) <= 2 and w[:1] == lw[:1]],
                                         n=1, cutoff=0.8)
        if best:
            tok = tok.replace(core, best[0])
        out.append(tok)
    return " ".join(out)


def _rows(words: list[dict]) -> list[list[dict]]:
    """Group Tesseract's word boxes into lines (same height on the page), left to right."""
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: w["y"] + w["h"] / 2):
        cy = w["y"] + w["h"] / 2
        for r in rows:
            ry = np.mean([v["y"] + v["h"] / 2 for v in r])
            if abs(cy - ry) < 0.6 * max(w["h"], np.median([v["h"] for v in r])):
                r.append(w)
                break
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x"]) for r in rows]


# --------------------------------------------------------------------------- entry

def read_page(img: Image.Image) -> dict:
    """Text on a page image: ``{"text", "lines", "engine", "note"}``."""
    rgb = np.asarray(img.convert("RGB"))
    boxes = find_lines(rgb)
    engine = _trocr()
    lines: list[dict] = []
    if engine is not None:
        for b in boxes:
            raw = engine.read_line(_prepare_line(rgb, b))
            if raw:
                lines.append({"box": list(map(int, b)), "raw": raw, "text": tidy(raw)})
        name = "handwriting (TrOCR)"
    else:
        from .ocr import ocr_words, tesseract_available
        if not tesseract_available():
            return {"text": "", "lines": [], "engine": None,
                    "note": "No text reader is installed on the server. Type the text yourself."}
        words = [w for w in ocr_words(img) if w["conf"] >= 30]
        for row in _rows(words):
            raw = " ".join(w["text"] for w in row)
            x0 = min(w["x"] for w in row); y0 = min(w["y"] for w in row)
            x1 = max(w["x"] + w["w"] for w in row); y1 = max(w["y"] + w["h"] for w in row)
            # Tesseract reads print well; its own guesses beat fuzzy dictionary matches
            lines.append({"box": [x0, y0, x1, y1], "raw": raw, "text": raw})
        name = "printed text (Tesseract)"
    text = "\n".join(l["text"] for l in lines)
    return {"text": text, "lines": lines, "engine": name,
            "note": "Read automatically. Check it: writing that was torn off or hidden under another "
                    "piece can't be read, so fix or fill in any words before drawing the new page."}
