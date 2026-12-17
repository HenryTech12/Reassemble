import time

import pytest
from fastapi.testclient import TestClient

import api.main as M
from reassemble.model import save_case
from reassemble.synth.pages import render_page
from reassemble.synth.shredders import mixed_bin, strip_shred


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "SAMPLES", tmp_path / "samples")
    monkeypatch.setattr(M, "RUNS", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    page, _ = render_page("letter", 2)
    pcs, t = strip_shred(page, 12, seed=2)
    save_case(tmp_path / "samples" / "letter_12", pcs, t)
    pages = [render_page(k, 10 + i)[0] for i, k in enumerate(["memo", "invoice"])]
    pcs, t = mixed_bin(pages, 12, seed=4)
    save_case(tmp_path / "samples" / "mixed_2", pcs, t)
    with TestClient(M.app) as c:
        yield c


def wait(client, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/jobs/{jid}").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.2)
    raise TimeoutError


def test_sample_job_lifecycle_and_edits(client):
    names = [s["name"] for s in client.get("/api/samples").json()]
    assert "letter_12" in names
    jid = client.post("/api/jobs/sample", json={"sample": "letter_12", "scorer": "handcrafted"}).json()["id"]
    with client.websocket_connect(f"/ws/jobs/{jid}?name=ada") as ws:
        assert ws.receive_json()["type"] == "hello"
        s = wait(client, jid)
        assert s["status"] == "done", s["error"]
        assert s["metrics"]["neighbour_content"] >= 0.9
        doc = s["documents"][0]
        order = [p for p in doc["order"] if p]
        # manual edit: swap two pieces
        order[0], order[1] = order[1], order[0]
        r = client.post(f"/api/jobs/{jid}/order", json={"doc": 0, "order": order}).json()
        assert [p for p in r["documents"][0]["order"] if p] == order
        assert r["seq"] > s["seq"]
        # lock a join and re-solve around it
        a, b = order[3], order[7]
        r = client.post(f"/api/jobs/{jid}/resolve", json={"doc": 0, "locked": [[a, b]]}).json()
        o = [p for p in r["documents"][0]["order"] if p]
        assert o[o.index(a) + 1] == b
        assert client.get(f"/api/jobs/{jid}/corrections").json()["pairs"][0]["label"] == 1
    assert client.get(f"/api/jobs/{jid}/render/0.png?heatmap=true").headers["content-type"] == "image/png"
    assert client.get(f"/api/jobs/{jid}/pieces/{order[0]}.png").status_code == 200
    g = client.get(f"/api/jobs/{jid}/replay.gif")
    assert g.status_code == 200 and g.content[:3] == b"GIF"


def test_mixed_job_and_move_piece(client):
    jid = client.post("/api/jobs/sample", json={"sample": "mixed_2", "scorer": "handcrafted"}).json()["id"]
    s = wait(client, jid)
    assert len(s["documents"]) == 2
    piece = s["documents"][0]["pieces"][0]
    r = client.post(f"/api/jobs/{jid}/move_doc", json={"piece": piece, "doc": 1}).json()
    owner = [d["doc"] for d in r["documents"] if piece in d["pieces"]]
    assert owner and r["labels"][piece] == owner[0]


def test_upload_pieces(client, tmp_path):
    page, _ = render_page("memo", 3)
    pcs, _ = strip_shred(page, 6, seed=1)
    files = []
    import io
    from PIL import Image
    for p in pcs:
        buf = io.BytesIO()
        Image.fromarray(p.image).save(buf, "PNG")
        files.append(("files", (f"{p.id}.png", buf.getvalue(), "image/png")))
    jid = client.post("/api/jobs", files=files, data={"mode": "pieces", "scorer": "handcrafted"}).json()["id"]
    s = wait(client, jid)
    assert s["status"] == "done" and len(s["pieces"]) == 6
    # the restored page: one clean image, about the page's size, mostly white paper
    import numpy as np
    r = client.get(f"/api/jobs/{jid}/render/0.png?view=page")
    assert r.status_code == 200
    im = np.array(Image.open(io.BytesIO(r.content)).convert("L"))
    assert abs(im.shape[1] - page.shape[1]) < 0.1 * page.shape[1]
    assert (im > 200).mean() > 0.7


def test_single_photo_upload_is_segmented_whatever_the_mode(client):
    """Regression: one phone photo uploaded in 'Piece images' mode used to fail with a
    TypeError; it must be segmented as a photo of pieces and solved as one document."""
    import io
    from PIL import Image
    from reassemble.synth.photo import compose_photo
    import cv2
    page, _ = render_page("memo", 5)
    pcs, _ = strip_shred(page, 12, seed=5)
    photo, _ = compose_photo(pcs, seed=5)
    ok, jpg = cv2.imencode(".jpg", photo)
    jid = client.post("/api/jobs", files=[("files", ("IMG_0001.jpg", jpg.tobytes(), "image/jpeg"))],
                      data={"mode": "pieces", "scorer": "handcrafted"}).json()["id"]
    s = wait(client, jid, timeout=120)
    assert s["status"] == "done", s["error"]
    assert len(s["pieces"]) == 12 and len(s["documents"]) == 1
    assert any("found 12 pieces" in p["stage"] for p in s["progress"])


def test_unusable_photo_gives_a_readable_error(client):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), (240, 240, 240)).save(buf, "JPEG")
    jid = client.post("/api/jobs", files=[("files", ("blank.jpg", buf.getvalue(), "image/jpeg"))],
                      data={"mode": "photo"}).json()["id"]
    s = wait(client, jid)
    assert s["status"] == "error"
    assert "nothing to reassemble" in s["error"] or "background looks light" in s["error"]


def test_old_jobs_are_evicted_and_reload_on_demand(client, monkeypatch):
    """Memory stays flat: only the newest jobs keep pieces in memory; older ones reload
    from disk when someone opens them again."""
    monkeypatch.setattr(M, "MAX_LIVE_JOBS", 1)
    ids = []
    for _ in range(3):
        jid = client.post("/api/jobs/sample", json={"sample": "letter_12", "scorer": "handcrafted"}).json()["id"]
        assert wait(client, jid)["status"] == "done"
        ids.append(jid)
    first = M.JOBS[ids[0]]
    assert first.prep is None and not first.pieces and first.sizes  # evicted
    s = client.get(f"/api/jobs/{ids[0]}").json()
    assert len(s["pieces"]) == 12
    order = [p for p in s["documents"][0]["order"] if p]
    r = client.post(f"/api/jobs/{ids[0]}/order", json={"doc": 0, "order": order[::-1]})
    assert r.status_code == 200  # edits work after reload
    assert client.get(f"/api/jobs/{ids[0]}/pieces/{order[0]}.png").status_code == 200


def test_real_photo_of_overlapping_torn_strips_end_to_end(client):
    """The user's own photo (six hand-torn strips, touching/overlapping, on a notebook
    cover) through the whole API: it must finish, keep the strips in the order laid, and
    render."""
    from pathlib import Path
    data = (Path(__file__).parent / "fixtures" / "torn_strips_overlapping.jpg").read_bytes()
    jid = client.post("/api/jobs", files=[("files", ("photo.jpg", data, "image/jpeg"))],
                      data={"mode": "pieces", "scorer": "handcrafted"}).json()["id"]
    s = wait(client, jid, timeout=180)
    assert s["status"] == "done", s["error"]
    doc = s["documents"][0]
    assert doc["method"] == "as-laid"
    assert doc["order"] == [f"c{i:03d}" for i in range(6)]
    r = client.get(f"/api/jobs/{jid}/render/0.png")   # torn: the merged page by default
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    import io
    import numpy as np
    from PIL import Image
    im = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))
    # one page: white paper, no dark background or dark gaps left between the strips
    assert (im.min(axis=2) > 200).mean() > 0.85
    assert (im.max(axis=2) < 60).mean() < 0.002
    assert client.get(f"/api/jobs/{jid}/render/0.png?view=pieces").status_code == 200
    # renders are cached per edit, so repeated requests (phone + desktop) don't rebuild
    again = client.get(f"/api/jobs/{jid}/render/0.png")
    assert again.content == r.content
    from api.main import JOBS
    assert list(JOBS[jid].folder.glob("render_0_*_page_0.png"))
    import os
    if os.environ.get("SAVE_RENDER"):
        Path(os.environ["SAVE_RENDER"]).write_bytes(r.content)


def test_read_text_and_rewrite(client):
    """Read the restored page (a draft for the person to check), then write checked text
    out on a fresh page."""
    jid = client.post("/api/jobs/sample", json={"sample": "letter_12", "scorer": "handcrafted"}).json()["id"]
    assert wait(client, jid)["status"] == "done"
    r = client.get(f"/api/jobs/{jid}/text")
    assert r.status_code == 200
    j = r.json()
    assert set(j) >= {"text", "lines", "engine", "note"}
    assert client.get(f"/api/jobs/{jid}/text").json() == j           # cached
    r = client.post("/api/rewrite.png", json={"text": "Dogs are gentle species aren't they"})
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert client.post("/api/rewrite.png", json={"text": "   "}).status_code == 400
