"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { API } from "@/lib/api";
import { StatusDialog } from "./Chrome";

export type Phase = "extract" | "match" | "complete" | "done";

type Props = {
  jobId: string;
  sizes: Record<string, { w: number; h: number }>;
  solvedOrder: (string | null)[] | null;   // null until the server has a result
  running: boolean;                         // server still working
  stage: string | null;                     // latest solver stage, shown in the dialog
  playKey: number;                          // bump to (re)play the sequence
  onPhase: (p: Phase) => void;
  onFocus: (pid: string | null) => void;    // piece currently under the scan bar
  height?: number;
};

const SCAN_MS = 3200;      // one sweep of the scan bar
const MATCH_MS = 3400;     // silhouettes travel to their solved slots
const COMPLETE_MS = 1400;

/**
 * The scan -> match -> assemble sequence.  It is driven by the real job: the scan loops
 * while the server works; once a result exists, the pieces travel to the positions the
 * solver chose.  Only the pacing is theatrical (each phase lasts long enough to watch).
 */
export default function RestorationSequence(p: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(900);
  const H = p.height ?? 520;
  const [phase, setPhase] = useState<Phase>("extract");
  const phaseRef = useRef<Phase>("extract");
  const [t, setT] = useState(0);              // ms since the phase started
  const started = useRef(0);
  const onPhase = useRef(p.onPhase);
  onPhase.current = p.onPhase;
  const go = (ph: Phase) => {
    phaseRef.current = ph;
    started.current = performance.now();
    setPhase(ph);
    onPhase.current(ph);
  };

  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)));
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, []);

  // (re)start the sequence
  useEffect(() => {
    go("extract");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.playKey]);

  // animation clock + phase transitions
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const el = performance.now() - started.current;
      setT(el);
      const ph = phaseRef.current;
      if (ph === "extract" && !p.running && p.solvedOrder && el > SCAN_MS) go("match");
      else if (ph === "match" && el > MATCH_MS) go("complete");
      else if (ph === "complete" && el > COMPLETE_MS) go("done");
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.running, p.solvedOrder]);

  // ---- layout: pile (as uploaded, ids sorted = shuffled) and solved order
  const ids = useMemo(() => Object.keys(p.sizes).sort(), [p.sizes]);
  const maxH = Math.max(1, ...ids.map((i) => p.sizes[i].h));
  const gap = 6;
  const pileW = ids.reduce((a, i) => a + p.sizes[i].w, 0) + gap * Math.max(0, ids.length - 1);
  // While scanning, zoom in so the pile fills the monitor's width and runs off the top and
  // bottom (as on the scanning terminal); while matching, zoom out to show whole pieces.
  const fitS = Math.min((H * 0.86) / maxH, (W * 0.96) / Math.max(pileW, 1));
  const scanS = Math.max(fitS, (W * 0.99) / Math.max(pileW, 1));
  const zoomed = phase === "extract";
  const s = zoomed ? scanS : fitS;
  const pileX: Record<string, number> = {};
  {
    let x = (W - pileW * s) / 2;
    for (const i of ids) { pileX[i] = x; x += (p.sizes[i].w + gap) * s; }
  }
  const solvedX: Record<string, number> = {};
  if (p.solvedOrder) {
    const medW = ids.length ? p.sizes[ids[Math.floor(ids.length / 2)]].w : 20;
    const tot = p.solvedOrder.reduce((a, i) => a + (i ? p.sizes[i]?.w ?? medW : medW), 0);
    let x = (W - tot * s) / 2;
    for (const i of p.solvedOrder) { if (i) solvedX[i] = x; x += (i ? p.sizes[i]?.w ?? medW : medW) * s; }
  }
  // zoomed: show the upper-middle of the page (headings + first paragraphs), like the clip
  const top = zoomed && maxH * s > H ? -(maxH * s - H) * 0.18 : (H - maxH * s) / 2;

  // scan bar position (0..1), loops while extracting
  const scanPos = phase === "extract" ? (t % SCAN_MS) / SCAN_MS : 1;
  const barX = scanPos * W;
  const focus = ids.find((i) => pileX[i] <= barX && barX <= pileX[i] + p.sizes[i].w * s) ?? null;
  const lastFocus = useRef<string | null>(null);
  useEffect(() => {
    if (focus !== lastFocus.current) { lastFocus.current = focus; p.onFocus(focus); }
  });

  const placeholder = ids.length === 0;
  const matchProgress = phase === "match" ? Math.min(1, t / MATCH_MS) : phase === "extract" ? 0 : 1;

  let title = "Document Scanning Terminal", text = "EXTRACTING SECTIONS...", prog: number | null = scanPos;
  if (phase === "extract" && p.stage && p.running) text = stageToText(p.stage);
  if (phase === "match") { title = "Document Restoration"; text = "SEARCHING FOR MATCHES..."; prog = matchProgress; }
  if (phase === "complete") { title = "Document Restoration"; text = "RESTORATION COMPLETE"; prog = 1; }

  return (
    <div ref={box} className="pane relative overflow-hidden" style={{ height: H }}>
      {placeholder && <PlaceholderStrips W={W} H={H} />}
      {ids.map((id, k) => {
        const x = phase === "extract" || !(id in solvedX) ? pileX[id] : solvedX[id];
        const sil = phase === "match";
        return (
          // eslint-disable-next-line @next/next/no-img-element
          <img key={id} src={`${API}/api/jobs/${p.jobId}/pieces/${id}.png`} alt="" draggable={false}
            className={`absolute ${sil ? "silhouette" : "scan-tint"}`}
            style={{
              left: 0, top: top + (p.sizes[id].h < maxH ? (maxH - p.sizes[id].h) * s / 2 : 0),
              width: p.sizes[id].w * s, height: p.sizes[id].h * s,
              transform: `translateX(${x}px)`,
              transition: phase === "match"
                ? `transform 1.6s cubic-bezier(.25,.8,.25,1) ${(k / Math.max(ids.length, 1)) * 1.4}s, filter .6s, width .5s, height .5s, top .5s`
                : "filter .8s",
            }} />
        );
      })}

      {phase === "extract" && (
        <>
          {/* pink glow where the scanner is "reading" */}
          <div className="absolute pointer-events-none rounded-full" style={{
            left: barX + 18, top: H * (0.42 + 0.12 * Math.sin(t / 420)), width: 150, height: 60,
            transform: "translate(-50%,-50%)", filter: "blur(14px)",
            background: "radial-gradient(closest-side, rgba(255,90,110,.75), rgba(255,90,110,0))" }} />
          {/* the red scan bar */}
          <div className="absolute top-0 bottom-0 pointer-events-none" style={{
            left: barX - 6, width: 12, background: "linear-gradient(90deg,#8e1b1e,#d0302f 40%,#c0262c 60%,#7a1518)",
            boxShadow: "0 0 10px rgba(200,40,40,.55)" }} />
        </>
      )}

      {phase !== "done" && (
        <div className="absolute inset-0 grid place-items-center pointer-events-none">
          <div className="pointer-events-auto w-full flex justify-center" style={{ transform: "translateY(-12%)" }}>
            <StatusDialog title={title} text={text} progress={prog} blink={phase === "complete"}
              cancelLabel={phase === "complete" ? "OK" : "Cancel"} />
          </div>
        </div>
      )}
    </div>
  );
}

function stageToText(stage: string): string {
  if (stage.startsWith("segmenting")) return "SEGMENTING PHOTOGRAPH...";
  if (stage.startsWith("found")) return stage.toUpperCase() + "...";
  if (stage === "clustered") return "SEPARATING DOCUMENTS...";
  if (stage === "scored" || stage === "solved" || stage.startsWith("document")) return "SEARCHING FOR MATCHES...";
  return "EXTRACTING SECTIONS...";
}

/** Generic shredded-text strips shown before the real pieces are known. */
function PlaceholderStrips({ W, H }: { W: number; H: number }) {
  const n = Math.max(12, Math.round(W / 34));
  const w = (W * 0.96) / n;
  return (
    <>
      {Array.from({ length: n }, (_, i) => (
        <div key={i} className="absolute" style={{
          left: W * 0.02 + i * w, top: H * 0.07, width: w - 4, height: H * 0.86,
          background: `repeating-linear-gradient(180deg, transparent 0 ${9 + (i % 3)}px, rgba(29,39,51,.55) ${9 + (i % 3)}px ${11 + (i % 3)}px, transparent ${11 + (i % 3)}px ${16 + (i % 4)}px), #e9eff4`,
          opacity: 0.9, borderLeft: "1px solid #c4cfda", borderRight: "1px solid #c4cfda",
        }} />
      ))}
    </>
  );
}
