"""Reassemble HTTP + WebSocket API.

Run: ``uvicorn api.main:app --reload`` (or ``make api``).

Design notes
------------
* A **job** owns a folder under ``runs/<id>/`` (uploaded pieces, renders) plus in-memory
  state: the prepared pieces, cached cost matrices and the current reconstruction.
* Solving runs in a worker thread.  Progress events are pushed to every WebSocket client
  of the job (that's what drives the live animation).
* **Collaboration**: every edit goes through the server, which stamps it with a
  monotonically increasing ``seq`` and broadcasts the new state.  Last write wins, with
  server-side ordering, which is simple and good enough for a handful of people working on
  one page.  Cursor positions and presence are relayed as-is.
"""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel

from reassemble.model import Piece, Reconstruction, load_case, save_rgba
from reassemble.pipeline import (Prepared, SolveOptions, build_reconstruction, cost_matrices, detect_shape,
                                 prepare, solve_grid_pieces, solve_mixed, solve_prepared, solve_torn_pieces,
                                 subset)

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(ROOT / "runs")
SAMPLES = Path(ROOT / "samples")
RUNS.mkdir(exist_ok=True)

LOOP: asyncio.AbstractEventLoop | None = None


@asynccontextmanager
async def lifespan(_app):
    global LOOP
    LOOP = asyncio.get_running_loop()  # worker threads post WebSocket messages onto it
    yield


app = FastAPI(title="Reassemble API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- job state


@dataclass
class Job:
    id: str
    folder: Path
    status: str = "queued"           # queued | running | done | error
    shape: str = "strip"
    error: str | None = None
    progress: list[dict] = field(default_factory=list)
    prep: Prepared | None = None
    pieces: dict[str, Piece] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    documents: list[dict] = field(default_factory=list)   # one reconstruction dict per document
    constraints: dict[int, dict] = field(default_factory=dict)  # doc -> {locked, forbidden}
    cost_cache: dict[int, tuple[list[str], np.ndarray]] = field(default_factory=dict)
    truth: dict | None = None
    seq: int = 0
    corrections: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    sockets: dict[str, tuple[WebSocket, dict]] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)
    sizes: dict[str, dict] = field(default_factory=dict)  # piece sizes survive eviction

    def public(self) -> dict:
        return {"id": self.id, "status": self.status, "shape": self.shape, "error": self.error,
                "seq": self.seq, "progress": self.progress[-20:], "documents": self.documents,
                "labels": self.labels, "constraints": {str(k): v for k, v in self.constraints.items()},
                "pieces": ({pid: {"w": p.width, "h": p.height} for pid, p in self.pieces.items()}
                           if self.pieces else self.sizes),
                "online": [info for _, info in self.sockets.values()], "extra": self.extra,
                "metrics": self.extra.get("metrics")}


JOBS: dict[str, Job] = {}


async def _broadcast(job: Job, msg: dict, exclude: str | None = None) -> None:
    dead = []
    for cid, (ws, _) in list(job.sockets.items()):
        if cid == exclude:
            continue
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(cid)
    for cid in dead:
        job.sockets.pop(cid, None)


def broadcast_threadsafe(job: Job, msg: dict) -> None:
    if LOOP is not None and job.sockets:
        asyncio.run_coroutine_threadsafe(_broadcast(job, msg), LOOP)


def get_job(job_id: str) -> Job:
    if job_id not in JOBS:
        raise HTTPException(404, "This job is no longer on the server (it may have restarted). Please start a new one.")
    return ensure_loaded(JOBS[job_id])


def ensure_loaded(job: Job) -> Job:
    """Reload an evicted job's pieces (and features, for strips) from its folder on disk."""
    if job.status != "done" or job.pieces:
        return job
    with job.lock:
        if job.pieces:
            return job
        pieces, _ = load_case(job.folder)
        if job.shape == "strip":
            job.prep = prepare(pieces)
            job.pieces = {p.id: p for p in job.prep.pieces}
        else:
            job.pieces = {p.id: p for p in pieces}
        job.extra.pop("evicted", None)
    return job


# --------------------------------------------------------------------------- solving


def _rss_mb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _emit(job: Job, event: dict) -> None:
    event = dict(event, t=round(time.time() - job.created, 2))
    # one log line per stage with memory use: makes out-of-memory kills diagnosable
    print(f"job {job.id} t={event['t']}s rss={_rss_mb()}MB stage={event.get('stage')}", flush=True)
    job.progress.append(event)
    broadcast_threadsafe(job, {"type": "progress", "event": event})


def _evaluate(job: Job) -> None:
    """If the job came from a synthetic sample, attach accuracy metrics."""
    t = job.truth
    if not t:
        return
    from reassemble.metrics import evaluate_mixed, evaluate_strips
    blank = job.prep.blank if job.prep else set()
    if t.get("kind") == "mixed":
        job.extra["metrics"] = evaluate_mixed(job.documents, t, blank)
    elif t.get("kind") == "strip" and job.documents:
        m = evaluate_strips(job.documents[0]["order"], t, blank)
        m.pop("gaps", None)
        job.extra["metrics"] = m


MAX_LIVE_JOBS = 1     # jobs that keep their full in-memory data (pieces, features, costs)
# One heavy job at a time: two photo jobs in parallel would double peak memory, which a
# 512 MB instance cannot afford.  Others wait in line (their page shows "queued").
SOLVE_SLOT = threading.Semaphore(1)
# Page renders are heavy too (several full-page images); run one at a time, and keep the
# PNG on disk so the phone, the desktop and link previews asking at once don't each
# rebuild it.  Two parallel renders after a capture restarted the server once.
RENDER_SLOT = threading.Lock()
MAX_JOBS = 30         # jobs remembered at all; older ones are forgotten


def _release_memory() -> None:
    """Keep memory flat on small instances (Render's free plan has 512 MB).

    Finished jobs used to keep every piece image, feature and cost matrix forever, so
    memory grew with each job until the host killed the server.  Only the most recent
    jobs stay editable in memory; older ones are dropped (their files stay in runs/).
    """
    import gc
    jobs = sorted(JOBS.values(), key=lambda j: j.created)
    for j in jobs[:-MAX_JOBS]:
        if not j.sockets:
            JOBS.pop(j.id, None)
    live = [j for j in sorted(JOBS.values(), key=lambda j: j.created) if j.status in ("done", "error")]
    for j in live[:-MAX_LIVE_JOBS]:
        if not j.sockets and (j.prep is not None or j.pieces):
            j.sizes = {pid: {"w": p.width, "h": p.height} for pid, p in j.pieces.items()}
            j.prep, j.pieces, j.cost_cache = None, {}, {}
            j.extra["evicted"] = True
    gc.collect()
    try:  # hand freed heap pages back to the OS (glibc); no-op elsewhere
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _finish(job: Job) -> None:
    job.status = "done"
    job.seq += 1
    _evaluate(job)
    broadcast_threadsafe(job, {"type": "state", "state": job.public()})
    _release_memory()


class UserFacingError(Exception):
    """An error whose message is written for the person using the app."""


def _capture_photo(job: Job, path: Path) -> None:
    """Segment an uploaded photo/scan into piece images (capture pipeline)."""
    import cv2
    from reassemble.capture.pipeline import capture

    _emit(job, {"stage": "segmenting photo"})
    job.extra.pop("layout", None)
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UserFacingError("Could not read the uploaded image. Please upload a JPG or PNG.")
    from reassemble.capture.pipeline import CaptureError
    try:
        pieces, rep = capture(img)  # caps the photo at 2400 px itself
    except CaptureError as e:
        raise UserFacingError(str(e))
    for p in pieces:
        save_rgba(job.folder / "pieces" / f"{p.id}.png", p.image)
    job.extra["capture"] = {"pieces": rep.n_pieces, "markers": rep.markers_found,
                            "rectified": rep.rectified, "notes": rep.notes}
    if rep.layout:
        job.extra["layout"] = rep.layout
    _emit(job, {"stage": f"found {rep.n_pieces} pieces"
                         + (" (perspective corrected with the mat)" if rep.rectified else "")})


def run_solve(job: Job, opts: SolveOptions) -> None:
    if not SOLVE_SLOT.acquire(blocking=False):
        _emit(job, {"stage": "waiting for another job to finish"})
        SOLVE_SLOT.acquire()
    try:
        _run_solve(job, opts)
    finally:
        SOLVE_SLOT.release()


def _run_solve(job: Job, opts: SolveOptions) -> None:
    try:
        job.status = "running"
        _emit(job, {"stage": "loading"})
        photo = job.folder / "photo.img"
        if photo.exists():
            _capture_photo(job, photo)
        pieces, truth = load_case(job.folder)
        job.truth = truth
        if len(pieces) < 2:
            raise UserFacingError(
                f"Found {len(pieces)} piece(s), so there is nothing to reassemble. Upload several "
                "piece images, or one photo of the pieces laid out side by side, not touching, on a "
                "dark background (ideally the printable capture mat).")
        kind = (truth or {}).get("kind")
        job.shape = {"crosscut": "grid", "torn": "torn"}.get(kind) or detect_shape(pieces)
        layout = job.extra.get("layout")
        if layout and all(p.id in layout for p in pieces):
            # touching/overlapping pieces cut apart along the tears: keep them as laid
            from reassemble.pipeline import layout_reconstruction
            job.shape = "torn"
            rec = layout_reconstruction(pieces, layout)
            job.pieces = {p.id: p for p in pieces}
            d = rec.to_dict()
            d["doc"], d["pieces"] = 0, [p.id for p in pieces]
            job.documents = [d]
            _finish(job)
            return
        if job.shape != "strip":
            rec = solve_grid_pieces(pieces, truth.get("rows") if truth else None,
                                    truth.get("cols") if truth else None) if job.shape == "grid" \
                else solve_torn_pieces(pieces)
            job.pieces = {p.id: p for p in pieces}
            d = rec.to_dict()
            d["doc"], d["pieces"] = 0, [p.id for p in pieces]
            job.documents = [d]
            _finish(job)
            return
        _emit(job, {"stage": "features", "n": len(pieces)})
        job.prep = prepare(pieces)
        job.pieces = {p.id: p for p in job.prep.pieces}
        # Uploads are one document unless the user said the pile may be mixed: the
        # clustering can over-segment captured strips, and most people upload one page.
        mixed = job.extra.get("mixed", True) or (truth or {}).get("kind") == "mixed"
        labels = None if mixed else [0] * len(job.prep.ids)
        rec = solve_mixed(job.prep, opts, progress=lambda e: _emit(job, e), labels=labels)
        job.documents = rec.documents or [dict(rec.to_dict(), doc=0, pieces=job.prep.ids)]
        job.labels = rec.extra.get("labels", {})
        job.extra["scorer"] = (job.documents[0].get("extra") or {}).get("scorer")
        _finish(job)
    except UserFacingError as e:
        job.status, job.error = "error", str(e)
        broadcast_threadsafe(job, {"type": "state", "state": job.public()})
        _release_memory()
    except Exception as e:  # surface errors to the UI instead of dying silently
        job.status, job.error = "error", f"Something went wrong on the server ({type(e).__name__}: {e})."
        broadcast_threadsafe(job, {"type": "state", "state": job.public()})


def start(job: Job, opts: SolveOptions | None = None) -> None:
    JOBS[job.id] = job
    threading.Thread(target=run_solve, args=(job, opts or SolveOptions()), daemon=True).start()


def _doc_cost(job: Job, doc: int) -> tuple[Prepared, np.ndarray]:
    """Prepared subset + raw cost matrix for one document (cached between edits)."""
    ids = job.documents[doc]["pieces"]
    idx = [job.prep.ids.index(i) for i in ids]
    sub = subset(job.prep, idx)
    cached = job.cost_cache.get(doc)
    if cached is None or cached[0] != ids:
        D = cost_matrices(sub, SolveOptions())["raw"]
        job.cost_cache[doc] = (ids, D)
    return sub, job.cost_cache[doc][1]


# --------------------------------------------------------------------------- REST


class SampleRequest(BaseModel):
    sample: str
    scorer: str = "auto"
    ocr: bool = False


@app.get("/", include_in_schema=False)
def root():
    """The API has no UI of its own: send visitors to the interactive docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/docs")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "jobs": len(JOBS)}


@app.get("/api/mat.pdf")
def mat_pdf() -> FileResponse:
    """Printable capture mat (generated on first request)."""
    from reassemble.capture.mat import save_mat_pdf
    path = ROOT / "assets" / "capture_mat.pdf"
    if not path.exists():
        save_mat_pdf(path)
    return FileResponse(path, media_type="application/pdf", filename="reassemble_capture_mat.pdf")


@app.get("/api/samples")
def samples() -> list[dict]:
    out = []
    if SAMPLES.exists():
        for f in sorted(SAMPLES.iterdir()):
            if (f / "pieces").is_dir():
                t = json.loads((f / "truth.json").read_text()) if (f / "truth.json").exists() else {}
                out.append({"name": f.name, "kind": t.get("kind", "?"),
                            "pieces": len(list((f / "pieces").glob("*.png")))})
    return out


@app.post("/api/jobs/sample")
def create_from_sample(req: SampleRequest) -> dict:
    src = SAMPLES / req.sample
    if not (src / "pieces").is_dir():
        raise HTTPException(404, "unknown sample")
    job = Job(id=uuid.uuid4().hex[:10], folder=RUNS / uuid.uuid4().hex[:10])
    shutil.copytree(src, job.folder)
    start(job, SolveOptions(scorer=req.scorer, ocr_rerank=req.ocr))
    return {"id": job.id}


@app.post("/api/jobs")
async def create_from_upload(files: list[UploadFile] = File(...), mode: str = Form("pieces"),
                             scorer: str = Form("auto"), mixed: bool = Form(False)) -> dict:
    """Upload piece images (``mode=pieces``) or one photo/scan to segment (``mode=photo``)."""
    jid = uuid.uuid4().hex[:10]
    folder = RUNS / jid
    (folder / "pieces").mkdir(parents=True)
    # One image can't be "reassembled" on its own: a single upload is always treated as a
    # photo/scan of several pieces, whichever mode was selected.
    if mode == "photo" or len(files) == 1:
        data = await files[0].read()
        if Image.open(io.BytesIO(data)) is None:
            raise HTTPException(400, "could not read the image")
        (folder / "photo.img").write_bytes(data)  # segmented in the job thread (slow on big photos)
    else:
        for i, f in enumerate(files):
            data = await f.read()
            try:
                im = Image.open(io.BytesIO(data)).convert("RGBA")
            except Exception:
                raise HTTPException(400, f"{f.filename} is not an image")
            stem = Path(f.filename or f"piece{i}").stem.replace("/", "_")
            im.save(folder / "pieces" / f"{stem}.png")
    job = Job(id=jid, folder=folder)
    job.extra["mixed"] = mixed
    start(job, SolveOptions(scorer=scorer))
    return {"id": jid}


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str) -> dict:
    return get_job(job_id).public()


@app.get("/api/jobs/{job_id}/pieces/{pid}.png")
def piece_png(job_id: str, pid: str) -> Response:
    job = get_job(job_id)
    if pid not in job.pieces:
        raise HTTPException(404)
    buf = io.BytesIO()
    Image.fromarray(job.pieces[pid].image).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


def _doc_rec(job: Job, doc: int) -> Reconstruction:
    return Reconstruction.from_dict(job.documents[doc])


@app.get("/api/jobs/{job_id}/render/{doc}.png")
def render_png(job_id: str, doc: int, heatmap: bool = False, view: str | None = None) -> Response:
    """``view=page``: the restored page (pieces merged, gaps filled, cleaned like a scan);
    ``view=pieces``: the pieces as placed, on a dark background.  Torn results default
    to the page, strips and grids to the pieces view (the editor works on that)."""
    job = get_job(job_id)
    rec = _doc_rec(job, doc)
    if view is None:
        view = "page" if job.shape == "torn" and not heatmap else "pieces"
    cache = job.folder / f"render_{doc}_{job.seq}_{view}_{int(heatmap)}.png"
    if cache.exists():
        return Response(cache.read_bytes(), media_type="image/png")
    with RENDER_SLOT:
        if cache.exists():     # another request built it while this one waited
            return Response(cache.read_bytes(), media_type="image/png")
        data = _render_png_bytes(job, doc, rec, view, heatmap)
        try:
            for stale in job.folder.glob(f"render_{doc}_*.png"):
                if not stale.name.startswith(f"render_{doc}_{job.seq}_"):
                    stale.unlink(missing_ok=True)
            cache.write_bytes(data)
        except OSError:
            pass
    _release_memory()
    return Response(data, media_type="image/png")


def _render_png_bytes(job: Job, doc: int, rec, view: str, heatmap: bool) -> bytes:
    from reassemble.render.compose import render_grid, render_strips
    if view == "page":
        from reassemble.render.merge import page_image
        img = page_image(job.pieces, job.shape, job.documents[doc])
    elif job.shape == "grid":
        img = render_grid(job.pieces, rec.grid)
    elif job.shape == "torn":
        from reassemble.solve.torn import TornResult, render_torn
        ids = list(job.pieces)
        plist = [job.pieces[i] for i in ids]
        img = render_torn(plist, TornResult({ids.index(k): tuple(v) for k, v in rec.extra["positions"].items()}, [], [], 0), rotations=rec.extra.get("rotations"))
    else:
        img = render_strips(job.pieces, rec, heatmap=heatmap)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@app.get("/api/jobs/{job_id}/replay.gif")
def replay_gif(job_id: str, doc: int = 0) -> FileResponse:
    from reassemble.render.replay import save_replay_gif
    job = get_job(job_id)
    if job.shape != "strip":
        raise HTTPException(400, "replay is available for strip shreds")
    path = job.folder / f"replay_{doc}_{job.seq}.gif"
    if not path.exists():
        save_replay_gif(job.pieces, _doc_rec(job, doc), path)
    return FileResponse(path, media_type="image/gif", filename="reassemble_replay.gif")


@app.get("/api/jobs/{job_id}/ocr")
def ocr(job_id: str, doc: int = 0, lang: str = "en") -> dict:
    from reassemble.render.compose import render_strips
    from reassemble.verify.ocr import extract_text, tesseract_available
    job = get_job(job_id)
    if not tesseract_available():
        raise HTTPException(503, "tesseract is not installed on the server")
    img = render_strips(job.pieces, _doc_rec(job, doc), background=(255, 255, 255, 255))
    return extract_text(img, lang)


@app.get("/api/jobs/{job_id}/text")
def read_text(job_id: str, doc: int = 0) -> dict:
    """Read the words on the restored page (handwriting model if installed, else
    Tesseract).  A draft for the person to check: torn-off or hidden writing can't be
    read.  Cached per edit, like the renders."""
    import json as _json
    from reassemble.verify.handwriting import read_page
    job = get_job(job_id)
    _doc_rec(job, doc)
    cache = job.folder / f"text_{doc}_{job.seq}.json"
    if cache.exists():
        return _json.loads(cache.read_text())
    page = render_png(job_id, doc, view="page")          # cached PNG of the restored page
    # the handwriting model needs ~160 MB while it runs: never alongside a photo job
    with SOLVE_SLOT, RENDER_SLOT:
        out = read_page(Image.open(io.BytesIO(page.body)))
    try:
        cache.write_text(_json.dumps(out))
    except OSError:
        pass
    _release_memory()
    return out


class RewriteRequest(BaseModel):
    text: str
    seed: int = 3


@app.post("/api/rewrite.png")
def rewrite_png(req: RewriteRequest) -> Response:
    """A fresh handwritten page with the given text (after the person has checked it)."""
    from reassemble.render.rewrite import MAX_CHARS, rewrite_page
    if not req.text.strip():
        raise HTTPException(400, "type the text to write out first")
    if len(req.text) > MAX_CHARS:
        raise HTTPException(400, f"text is too long (max {MAX_CHARS} characters)")
    with RENDER_SLOT:
        img = rewrite_page(req.text, seed=req.seed)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"Content-Disposition": 'inline; filename="rewritten_page.png"'})


class OrderEdit(BaseModel):
    doc: int = 0
    order: list[str | None]
    client: str | None = None
    # optional: replace the document's constraints too (used by undo/redo)
    locked: list[list[str]] | None = None
    forbidden: list[list[str]] | None = None


@app.post("/api/jobs/{job_id}/order")
async def set_order(job_id: str, edit: OrderEdit) -> dict:
    """A user dragged pieces: accept their order, recompute join costs/confidences."""
    job = get_job(job_id)
    if job.shape != "strip":
        raise HTTPException(400, "editing is available for strip shreds")
    with job.lock:
        sub, D = _doc_cost(job, edit.doc)
        idx = {pid: i for i, pid in enumerate(sub.ids)}
        order = [idx[p] for p in edit.order if p in idx]
        if sorted(order) != list(range(len(sub.ids))):
            raise HTTPException(400, "order must contain every piece of the document exactly once")
        if edit.locked is not None or edit.forbidden is not None:
            job.constraints[edit.doc] = {"locked": edit.locked or [], "forbidden": edit.forbidden or []}
        c = job.constraints.get(edit.doc, {"locked": [], "forbidden": []})
        rec = build_reconstruction(sub, order, D, SolveOptions(detect_gaps=False),
                                   [(idx[a], idx[b]) for a, b in c["locked"] if a in idx and b in idx])
        d = rec.to_dict()
        d.update(doc=edit.doc, pieces=job.documents[edit.doc]["pieces"], method="manual")
        job.documents[edit.doc] = d
        job.seq += 1
        _evaluate(job)
        state = job.public()
    await _broadcast(job, {"type": "state", "state": state, "by": edit.client})
    return state


class ConstraintEdit(BaseModel):
    doc: int = 0
    locked: list[list[str]] = []
    forbidden: list[list[str]] = []
    client: str | None = None


@app.post("/api/jobs/{job_id}/resolve")
async def resolve_with_constraints(job_id: str, edit: ConstraintEdit) -> dict:
    """Lock / split joins and re-solve everything else around them."""
    job = get_job(job_id)
    if job.shape != "strip":
        raise HTTPException(400, "constraints are available for strip shreds")

    def work():
        with job.lock:
            sub = subset(job.prep, [job.prep.ids.index(i) for i in job.documents[edit.doc]["pieces"]])
            opts = SolveOptions(locked=[tuple(x) for x in edit.locked], forbidden=[tuple(x) for x in edit.forbidden])
            rec = solve_prepared(sub, opts)
            d = rec.to_dict()
            d.update(doc=edit.doc, pieces=job.documents[edit.doc]["pieces"])
            job.documents[edit.doc] = d
            job.constraints[edit.doc] = {"locked": edit.locked, "forbidden": edit.forbidden}
            for a, b in edit.locked:
                job.corrections.append({"case": str(job.folder), "left": a, "right": b, "label": 1})
            for a, b in edit.forbidden:
                job.corrections.append({"case": str(job.folder), "left": a, "right": b, "label": 0})
            job.seq += 1
            _evaluate(job)
            return job.public()

    state = await asyncio.to_thread(work)
    await _broadcast(job, {"type": "state", "state": state, "by": edit.client})
    return state


class MoveDoc(BaseModel):
    piece: str
    doc: int
    client: str | None = None


@app.post("/api/jobs/{job_id}/move_doc")
async def move_to_document(job_id: str, edit: MoveDoc) -> dict:
    """Move a piece to another document (mixed bins), then re-solve the documents."""
    job = get_job(job_id)

    def work():
        with job.lock:
            labels = {pid: d["doc"] for d in job.documents for pid in d["pieces"]}
            labels[edit.piece] = edit.doc
            lab = [labels[i] for i in job.prep.ids]
            # relabel to 0..k-1
            uniq = sorted(set(lab))
            lab = [uniq.index(x) for x in lab]
            rec = solve_mixed(job.prep, SolveOptions(), labels=lab)
            job.documents = rec.documents
            job.labels = rec.extra["labels"]
            job.cost_cache.clear()
            job.constraints.clear()
            job.seq += 1
            _evaluate(job)
            return job.public()

    state = await asyncio.to_thread(work)
    await _broadcast(job, {"type": "state", "state": state, "by": edit.client})
    return state


@app.get("/api/jobs/{job_id}/corrections")
def corrections(job_id: str) -> dict:
    """Human-confirmed / rejected joins, ready for ``reassemble finetune``."""
    return {"pairs": get_job(job_id).corrections}


# --------------------------------------------------------------------------- WebSocket


@app.websocket("/ws/jobs/{job_id}")
async def ws_job(ws: WebSocket, job_id: str, name: str = "guest", color: str = "#4ade80") -> None:
    await ws.accept()
    if job_id not in JOBS:
        await ws.send_json({"type": "error", "error": "no such job"})
        await ws.close()
        return
    job = JOBS[job_id]
    cid = uuid.uuid4().hex[:8]
    job.sockets[cid] = (ws, {"id": cid, "name": name[:24], "color": color})
    await ws.send_json({"type": "hello", "client": cid, "state": job.public()})
    await _broadcast(job, {"type": "presence", "online": [i for _, i in job.sockets.values()]})
    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "cursor":   # relayed, not stored
                await _broadcast(job, {"type": "cursor", "client": cid, "x": msg.get("x"), "y": msg.get("y"),
                                       "name": name, "color": color}, exclude=cid)
            elif kind == "drag":   # live preview of a piece being dragged by someone else
                await _broadcast(job, {"type": "drag", "client": cid, "piece": msg.get("piece"),
                                       "x": msg.get("x"), "doc": msg.get("doc")}, exclude=cid)
    except WebSocketDisconnect:
        pass
    finally:
        job.sockets.pop(cid, None)
        await _broadcast(job, {"type": "presence", "online": [i for _, i in job.sockets.values()]})
