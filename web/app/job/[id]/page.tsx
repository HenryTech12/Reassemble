"use client";

import { use, useCallback, useEffect, useMemo, useRef, useState } from "react";
import StripBoard, { Cursor, RemoteDrag } from "@/components/StripBoard";
import { StatusDialog, Win } from "@/components/Chrome";
import RestorationSequence, { Phase } from "@/components/RestorationSequence";
import { API, WS, Doc, Join, JobState, Presence, getJSON, postJSON } from "@/lib/api";

type Snapshot = { doc: number; order: string[]; locked: string[][]; forbidden: string[][] };
type OcrWord = { text: string; conf: number; known: boolean; x: number; y: number; w: number; h: number };

const COLOURS = ["#f472b6", "#a78bfa", "#34d399", "#fbbf24", "#60a5fa", "#fb7185", "#4ade80"];

function useName() {
  const [name, setName] = useState("analyst");
  useEffect(() => {
    try {
      const saved = localStorage.getItem("reassemble:name");
      if (saved) setName(saved);
      else {
        const n = `analyst-${Math.floor(Math.random() * 900 + 100)}`;
        localStorage.setItem("reassemble:name", n);
        setName(n);
      }
    } catch { /* private mode: keep default */ }
  }, []);
  return name;
}

export default function JobPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const name = useName();
  const colour = useMemo(() => COLOURS[Math.floor(Math.random() * COLOURS.length)], []);
  const [state, setState] = useState<JobState | null>(null);
  const [tab, setTab] = useState(0);
  const [heatmap, setHeatmap] = useState(true);
  // "page": the restored page (pieces merged, gaps filled, cleaned like a scan);
  // "pieces": the editable/inspectable pieces view
  // "rewrite": the text read off the page, checked by the person, written out on a new page
  const [view, setView] = useState<"page" | "pieces" | "rewrite">("page");
  const [playKey, setPlayKey] = useState(0);
  const [phase, setPhase] = useState<Phase>("extract");
  const [focus, setFocus] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [online, setOnline] = useState<Presence[]>([]);
  const [cursors, setCursors] = useState<Record<string, Cursor>>({});
  const [drags, setDrags] = useState<Record<string, RemoteDrag>>({});
  const [undo, setUndo] = useState<Snapshot[]>([]);
  const [redo, setRedo] = useState<Snapshot[]>([]);
  const [ocr, setOcr] = useState<{ words: OcrWord[]; readability: Record<string, number> } | null>(null);
  const [wide, setWide] = useState(true);
  const ws = useRef<WebSocket | null>(null);
  const clientId = useRef<string | null>(null);
  const lastCursor = useRef(0);

  useEffect(() => {
    const f = () => setWide(window.innerWidth >= 768);
    f();
    window.addEventListener("resize", f);
    return () => window.removeEventListener("resize", f);
  }, []);

  const applyState = useCallback((s: JobState) => {
    setState((prev) => {
      if (prev && s.seq < prev.seq) return prev; // server ordering: ignore stale states
      return s;
    });
  }, []);

  // initial fetch + polling fallback until done
  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const s = await getJSON<JobState>(`/api/jobs/${id}`);
        applyState(s);
        if (!stop && (s.status === "queued" || s.status === "running")) setTimeout(tick, 800);
      } catch (e) { setErr(String(e)); }
    };
    tick();
    return () => { stop = true; };
  }, [id, applyState]);

  // websocket: live progress, shared edits, presence, cursors
  useEffect(() => {
    if (!name) return;
    const sock = new WebSocket(`${WS}/ws/jobs/${id}?name=${encodeURIComponent(name)}&color=${encodeURIComponent(colour)}`);
    ws.current = sock;
    sock.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === "hello") { clientId.current = m.client; applyState(m.state); setOnline(m.state.online); }
      else if (m.type === "state") applyState(m.state);
      else if (m.type === "progress") setState((s) => (s ? { ...s, progress: [...s.progress, m.event].slice(-20) } : s));
      else if (m.type === "presence") setOnline(m.online);
      else if (m.type === "cursor") setCursors((c) => ({ ...c, [m.client]: m }));
      else if (m.type === "drag") {
        setDrags((d) => ({ ...d, [m.client]: m }));
        setTimeout(() => setDrags((d) => { const n = { ...d }; if (n[m.client]?.x === m.x) delete n[m.client]; return n; }), 1500);
      }
    };
    return () => sock.close();
  }, [id, name, colour, applyState]);

  const doc: Doc | undefined = state?.documents[tab];
  const cons = state?.constraints[String(tab)] ?? { locked: [], forbidden: [] };
  const editable = wide && state?.shape === "strip" && state.status === "done" && phase === "done";

  function snapshot(): Snapshot | null {
    if (!doc) return null;
    return { doc: tab, order: doc.order.filter(Boolean) as string[], locked: cons.locked, forbidden: cons.forbidden };
  }

  async function run<T>(label: string, f: () => Promise<T>) {
    setBusy(label);
    setErr(null);
    try { return await f(); } catch (e) { setErr(String(e)); } finally { setBusy(null); }
  }

  async function reorder(order: string[], record = true) {
    const snap = snapshot();
    if (record && snap) { setUndo((u) => [...u, snap]); setRedo([]); }
    await run("saving", async () => applyState(await postJSON<JobState>(`/api/jobs/${id}/order`, { doc: tab, order, client: clientId.current })));
  }

  async function joinAction(j: Join, action: "lock" | "split" | "clear") {
    const snap = snapshot();
    if (snap) { setUndo((u) => [...u, snap]); setRedo([]); }
    const same = (p: string[]) => p[0] === j.left && p[1] === j.right;
    let locked = cons.locked.filter((p) => !same(p));
    let forbidden = cons.forbidden.filter((p) => !same(p));
    if (action === "lock") locked = [...locked, [j.left, j.right]];
    if (action === "split") forbidden = [...forbidden, [j.left, j.right]];
    await run("re-solving", async () =>
      applyState(await postJSON<JobState>(`/api/jobs/${id}/resolve`, { doc: tab, locked, forbidden, client: clientId.current })));
  }

  async function restore(from: Snapshot[], setFrom: (s: Snapshot[]) => void, setTo: (f: (s: Snapshot[]) => Snapshot[]) => void) {
    const target = from[from.length - 1];
    const cur = snapshot();
    if (!target || !cur) return;
    setFrom(from.slice(0, -1));
    setTo((s) => [...s, cur]);
    setTab(target.doc);
    await run("restoring", async () => applyState(await postJSON<JobState>(`/api/jobs/${id}/order`, {
      doc: target.doc, order: target.order, locked: target.locked, forbidden: target.forbidden, client: clientId.current })));
  }

  async function moveToDoc(piece: string, to: number) {
    await run("moving", async () => applyState(await postJSON<JobState>(`/api/jobs/${id}/move_doc`, { piece, doc: to, client: clientId.current })));
  }

  async function loadOcr() {
    await run("reading text", async () => setOcr(await getJSON(`/api/jobs/${id}/ocr?doc=${tab}`)));
  }

  function sendCursor(x: number, y: number) {
    const now = Date.now();
    if (now - lastCursor.current < 50 || ws.current?.readyState !== 1) return;
    lastCursor.current = now;
    ws.current.send(JSON.stringify({ type: "cursor", x, y }));
  }
  function sendDrag(piece: string, x: number) {
    if (ws.current?.readyState === 1) ws.current.send(JSON.stringify({ type: "drag", piece, x, doc: tab }));
  }

  // keyboard: ctrl+z / ctrl+shift+z
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z" || !editable) return;
      e.preventDefault();
      if (e.shiftKey) restore(redo, setRedo, setUndo); else restore(undo, setUndo, setRedo);
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  if (!state) {
    return (
      <div className="grid place-items-center py-24">
        <StatusDialog title="Document Scanning Terminal" text={err ? "CONNECTION FAILED" : "CONNECTING TO TERMINAL..."}
          progress={null} />
        {err && <p className="mt-4 text-sm text-[#e57373] max-w-md text-center">{err}</p>}
      </div>
    );
  }

  const joins = doc?.joins ?? [];
  const avgConf = joins.length ? joins.reduce((a, j) => a + j.confidence, 0) / joins.length : 0;
  const lowConf = joins.filter((j) => !j.blank && j.confidence < 0.25).length;
  const myCursors = Object.values(cursors).filter((c) => c.client !== clientId.current && online.some((o) => o.id === c.client));
  const running = state.status === "queued" || state.status === "running";
  const lastStage = state.progress.length ? state.progress[state.progress.length - 1].stage : null;
  const showSequence = state.status !== "error" && phase !== "done";
  const detailPiece = phase === "done" ? selected : focus;
  const pieceCount = Object.keys(state.pieces).length;

  return (
    <div className="space-y-3">
      {/* workstation header */}
      <div className="win">
        <div className="win-title">
          <span className="x-box" aria-hidden>✕</span>
          <span className="flex-1 truncate">Document Restoration Software — case {id}</span>
          <span className="flex items-center gap-1 pr-1" title="online now">
            {online.map((o) => (
              <span key={o.id} title={o.name} className="w-3 h-3 border border-black/60" style={{ background: o.color }} />
            ))}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-2 py-1 text-[11.5px] text-[#c9d0d8]">
          <span>STATUS: <b className={state.status === "error" ? "text-[#ff6b6b]" : state.status === "done" ? "text-[#9be39b]" : "text-[#ffd166] blink"}>{state.status.toUpperCase()}</b></span>
          <span>TYPE: <b>{state.shape.toUpperCase()}</b></span>
          <span>PIECES: <b>{pieceCount || "—"}</b></span>
          {typeof state.extra?.scorer === "string" && <span>MATCHER: <b>{(state.extra.scorer as string).toUpperCase()}</b></span>}
          {busy && <span className="text-[#ffd166] blink">{busy.toUpperCase()}…</span>}
          {err && <span className="text-[#ff6b6b] truncate max-w-md">{err}</span>}
        </div>
        {typeof doc?.extra?.note === "string" && (
          <div className="px-2 pb-1 text-[11.5px] text-[#ffd166]">NOTE: {doc.extra.note as string}</div>
        )}
      </div>

      <div className="grid gap-3 lg:grid-cols-[190px_minmax(0,1fr)_280px]">
        {/* left: control column */}
        <Win title="Controls" className="order-2 lg:order-1" bodyClass="p-2 space-y-1">
          {state.documents.length > 1 && <>
            <div className="caption px-1 pt-1">Documents</div>
            {state.documents.map((d, i) => (
              <button key={i} className={`bar-btn ${i === tab ? "on" : ""}`} onClick={() => { setTab(i); setOcr(null); }}>
                Document {i + 1} ({d.pieces.length})
              </button>
            ))}
          </>}
          <div className="caption px-1 pt-1">View</div>
          {state.shape === "strip" && <>
            <button className={`bar-btn ${heatmap ? "on" : ""}`} onClick={() => setHeatmap((h) => !h)}>Confidence heatmap</button>
            <button className="bar-btn" disabled={running} onClick={() => setPlayKey((k) => k + 1)}>▶ Replay restoration</button>
          </>}
          <div className="caption px-1 pt-1">Edit</div>
          <button className="bar-btn" disabled={!undo.length || !editable} onClick={() => restore(undo, setUndo, setRedo)}>↶ Undo</button>
          <button className="bar-btn" disabled={!redo.length || !editable} onClick={() => restore(redo, setRedo, setUndo)}>↷ Redo</button>
          <button className="bar-btn" disabled={state.status !== "done" || state.shape !== "strip" || !!busy} onClick={loadOcr}>Extract text (OCR)</button>
          <div className="caption px-1 pt-1">Export</div>
          <a className="bar-btn leading-[20px]" href={`${API}/api/jobs/${id}/render/${tab}.png?view=page`} target="_blank" rel="noreferrer">Download restored page</a>
          <a className="bar-btn leading-[20px]" href={`${API}/api/jobs/${id}/render/${tab}.png?view=pieces`} target="_blank" rel="noreferrer">Download pieces view</a>
          {state.shape === "strip" && <a className="bar-btn leading-[20px]" href={`${API}/api/jobs/${id}/replay.gif?doc=${tab}`} target="_blank" rel="noreferrer">Export replay GIF</a>}
          <button className="bar-btn" onClick={() => navigator.clipboard?.writeText(window.location.href)}>Copy share link</button>
          <a className="bar-btn leading-[20px]" href="/">New intake</a>
          <div className="caption px-1 pt-2">Operators online</div>
          <div className="sunken p-1 space-y-0.5 text-[11px]">
            {online.map((o) => (
              <div key={o.id} className="flex items-center gap-1.5">
                <i className="inline-block w-2 h-2" style={{ background: o.color }} />{o.name}{o.id === clientId.current ? " (you)" : ""}
              </div>
            ))}
          </div>
        </Win>

        {/* centre: preview */}
        <Win title={phase === "extract" && state.status !== "done" ? "Scan Preview" : "Restoration Preview"}
          className="order-1 lg:order-2 min-w-0" bodyClass="p-1.5">
          {state.status === "error" ? (
            <div className="pane grid place-items-center gap-4 py-16 px-4" style={{ minHeight: 360 }}>
              <StatusDialog title="Document Restoration" text="RESTORATION FAILED" progress={0}
                cancelLabel="OK" onCancel={() => { window.location.href = "/"; }} />
              <p className="max-w-lg text-center text-sm text-[#7a1518] font-semibold">{state.error}</p>
            </div>
          ) : showSequence ? (
            <RestorationSequence jobId={id} sizes={state.pieces} running={running} stage={lastStage}
              solvedOrder={state.status === "done" && doc ? doc.order : null} playKey={playKey}
              onPhase={setPhase} onFocus={setFocus} height={wide ? 560 : 380} />
          ) : doc && state.shape === "strip" && view === "pieces" ? (
            <div className="pane p-2 overflow-hidden">
              <StripBoard jobId={id} doc={doc} sizes={state.pieces} heatmap={heatmap} editable={!!editable}
                replayKey={0} cursors={myCursors} remoteDrags={Object.values(drags).filter((d) => d.client !== clientId.current)}
                selected={selected} onSelect={setSelected} onReorder={reorder} onJoin={joinAction}
                onCursor={sendCursor} onDrag={sendDrag} version={state.seq} />
            </div>
          ) : doc && view === "rewrite" ? (
            <RewritePanel jobId={id} doc={tab} version={state.seq} />
          ) : (
            <div className="pane p-2 grid place-items-center">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img alt="reconstruction" className="max-h-[75vh] bg-white" src={`${API}/api/jobs/${id}/render/${tab}.png?view=${view}&v=${state.seq}`} />
            </div>
          )}
          {!showSequence && state.status === "done" && doc && (
            <div className="flex gap-1 px-1 pt-1.5">
              <button className={`bar-btn ${view === "page" ? "on" : ""}`} onClick={() => setView("page")}>Restored page</button>
              <button className={`bar-btn ${view === "pieces" ? "on" : ""}`} onClick={() => setView("pieces")}>
                {state.shape === "strip" ? "Pieces (edit)" : "Pieces"}
              </button>
              <button className={`bar-btn ${view === "rewrite" ? "on" : ""}`} onClick={() => setView("rewrite")}>Rewrite page</button>
            </div>
          )}
          {phase === "done" && editable && view === "pieces" && (
            <p className="text-[11px] text-[#c9d0d8] px-1 pt-1.5">
              Drag strips to reorder. Click a seam to lock it (the solver keeps it) or split it (never join these two);
              everything else is re-solved around your decision. Ctrl+Z / Ctrl+Shift+Z: undo / redo.
            </p>
          )}
          {phase === "done" && !wide && <p className="text-[11px] text-[#ffd166] px-1 pt-1.5">Read-only on small screens — open on a laptop to edit.</p>}
        </Win>

        {/* right: detail panel */}
        <div className="order-3 space-y-3">
          <Win title="Restoration Detail" bodyClass="p-2 space-y-2">
            <ZoomInset jobId={id} pid={detailPiece} size={detailPiece ? state.pieces[detailPiece] : undefined} live={phase !== "done"} />
            <div className="sunken">
              <div className="field"><span>Mean join confidence</span><b>{phase === "done" ? `${(avgConf * 100).toFixed(0)}%` : "—"}</b></div>
              <div className="field"><span>Joins to review</span><b>{phase === "done" ? lowConf : "—"}</b></div>
              <div className="field"><span>Missing pieces?</span><b>{phase === "done" ? doc?.gaps?.length ?? 0 : "—"}</b></div>
              <div className="field"><span>Pieces in document</span><b>{doc ? doc.pieces.length : pieceCount || "—"}</b></div>
              <div className="field"><span>Documents</span><b>{state.documents.length || "—"}</b></div>
            </div>
            {state.metrics && phase === "done" && (
              <div className="sunken">
                <div className="caption px-2 pt-1">vs ground truth</div>
                {Object.entries(state.metrics).filter(([, v]) => typeof v === "number").map(([k, v]) => (
                  <div key={k} className="field"><span>{k.replace(/_/g, " ")}</span><b>{Number(v).toFixed(3)}</b></div>
                ))}
              </div>
            )}
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[10.5px] text-[#c9d0d8]">
              <span><i className="inline-block w-2 h-2 bg-[#2ecc71] mr-1" />sure</span>
              <span><i className="inline-block w-2 h-2 bg-[#f1c40f] mr-1" />unsure</span>
              <span><i className="inline-block w-2 h-2 bg-[#e74c3c] mr-1" />doubtful/gap</span>
              <span><i className="inline-block w-2 h-2 bg-[#38bdf8] mr-1" />locked</span>
            </div>
            {selected && phase === "done" && state.documents.length > 1 && editable && (
              <div className="flex items-center gap-2 text-[11.5px]">
                <span>Move {selected} to</span>
                <select className="sunken px-1 py-0.5 text-[11.5px]" value={tab}
                  onChange={(e) => moveToDoc(selected, state.documents[Number(e.target.value)].doc)}>
                  {state.documents.map((d, i) => <option key={i} value={i}>Document {i + 1}</option>)}
                </select>
              </div>
            )}
          </Win>

          {ocr && (
            <Win title="Text Extraction" bodyClass="p-2 space-y-1">
              <div className="text-[11px] text-[#c9d0d8]">READABILITY {(ocr.readability.score * 100).toFixed(0)}% · {(ocr.readability.dict_fraction * 100).toFixed(0)}% DICTIONARY WORDS</div>
              <div className="pane p-2 text-[13px] leading-relaxed max-h-72 overflow-y-auto">
                {ocr.words.map((w, i) => (
                  <span key={i} className={w.known ? "" : "bg-[#c0262c]/25 text-[#7a1518] px-0.5"} title={w.known ? "" : `uncertain (conf ${w.conf.toFixed(0)})`}>{w.text} </span>
                ))}
              </div>
            </Win>
          )}

          <a className="block text-[11px] text-[#9aa3ad] underline px-1" href={`${API}/api/jobs/${id}/corrections`} target="_blank" rel="noreferrer">
            export corrections for fine-tuning
          </a>
        </div>
      </div>
    </div>
  );
}

/** Magnified view of one piece, like the close-up inset on the restoration monitor. */
function ZoomInset({ jobId, pid, size, live }: { jobId: string; pid: string | null; size?: { w: number; h: number }; live: boolean }) {
  return (
    <div className="pane relative overflow-hidden" style={{ height: 210 }}>
      {pid && size ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={`${API}/api/jobs/${jobId}/pieces/${pid}.png`} alt={pid}
          className="scan-tint absolute left-1/2 -translate-x-1/2"
          style={{ width: "100%", height: "auto", top: 0, transform: "translateX(-50%)", imageRendering: "pixelated",
                   animation: live ? "pan 3.2s ease-in-out infinite alternate" : undefined }} />
      ) : (
        <div className="absolute inset-0 grid place-items-center text-[11px] text-[#5b6a7a]">{live ? "AWAITING SECTION…" : "SELECT A PIECE"}</div>
      )}
      <div className="absolute left-1 bottom-1 text-[10px] bg-black/70 text-white px-1">{pid ? `SECTION ${pid.toUpperCase()} · 4×` : "ZOOM 4×"}</div>
      <style>{`@keyframes pan { from { transform: translate(-50%, 0); } to { transform: translate(-50%, calc(-100% + 210px)); } }`}</style>
    </div>
  );
}

/** Read the text off the restored page, let the person correct it, and write it out
 *  again on a fresh handwritten page. */
function RewritePanel({ jobId, doc, version }: { jobId: string; doc: number; version: number }) {
  const [text, setText] = useState("");
  const [info, setInfo] = useState<{ engine: string | null; note: string } | null>(null);
  const [reading, setReading] = useState(false);
  const [drawing, setDrawing] = useState(false);
  const [img, setImg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const read = useCallback(async () => {
    setReading(true); setError(null);
    try {
      const r = await fetch(`${API}/api/jobs/${jobId}/text?doc=${doc}`);
      if (!r.ok) throw new Error(`reading failed (${r.status})`);
      const j = await r.json();
      setText(j.text || "");
      setInfo({ engine: j.engine, note: j.note });
    } catch (e) { setError(String((e as Error).message || e)); }
    setReading(false);
  }, [jobId, doc]);

  useEffect(() => { read(); }, [read, version]);

  const draw = async () => {
    setDrawing(true); setError(null);
    try {
      const r = await fetch(`${API}/api/rewrite.png`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `drawing failed (${r.status})`);
      const b = await r.blob();
      setImg((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(b); });
    } catch (e) { setError(String((e as Error).message || e)); }
    setDrawing(false);
  };

  return (
    <div className="pane p-2 space-y-2">
      <div className="text-[12px] text-[#2b3440] font-semibold">
        {reading ? "Reading the page…" : info?.engine ? `Read with: ${info.engine}` : "No text reader on the server: type the text."}
      </div>
      {info?.note && <p className="text-[12px] text-[#7a4b00] bg-[#fff4d6] border border-[#e0c27a] px-2 py-1">{info.note}</p>}
      <textarea className="w-full min-h-[120px] p-2 text-[14px] text-black bg-white font-mono" value={text}
        placeholder="The text of the page. Fix any words the reader got wrong or couldn't see."
        onChange={(e) => setText(e.target.value)} />
      <div className="flex gap-1 flex-wrap">
        <button className="bar-btn" disabled={reading} onClick={read}>Read again</button>
        <button className="bar-btn" disabled={drawing || !text.trim()} onClick={draw}>{drawing ? "Writing…" : "Write new page"}</button>
        {img && <a className="bar-btn leading-[20px]" href={img} download="rewritten_page.png">Download new page</a>}
      </div>
      {error && <p className="text-[12px] text-[#a3161b] font-semibold">{error}</p>}
      {img && (
        <div className="grid place-items-center">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img alt="rewritten page" className="max-h-[70vh] bg-white" src={img} />
        </div>
      )}
      <p className="text-[11px] text-[#4a5563]">
        The new page is a clean copy in a generic handwriting font. It does not imitate anyone&apos;s own handwriting.
      </p>
    </div>
  );
}
