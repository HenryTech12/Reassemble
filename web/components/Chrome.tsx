"use client";

import type { ReactNode } from "react";

/** Grey application window with a title bar (☒ icon left, min/restore/max right). */
export function Win({ title, children, className = "", bodyClass = "win-body", right }: {
  title: string; children: ReactNode; className?: string; bodyClass?: string; right?: ReactNode;
}) {
  return (
    <section className={`win ${className}`}>
      <div className="win-title">
        <span className="x-box" aria-hidden>✕</span>
        <span className="truncate flex-1">{title}</span>
        {right}
        <span className="hidden sm:flex gap-0.5" aria-hidden>
          <span className="tb-btn"><i className="block w-2 h-[2px] bg-[#1b1d21] mt-1" /></span>
          <span className="tb-btn"><i className="block w-2 h-1.5 border border-[#1b1d21]" /></span>
          <span className="tb-btn"><i className="block w-2.5 h-2 border-2 border-t-[3px] border-[#1b1d21]" /></span>
        </span>
      </div>
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

/** The small near-black status dialog: title, uppercase status, red progress, CANCEL. */
export function StatusDialog({ title, text, progress, onCancel, cancelLabel = "Cancel", blink = false }: {
  title: string; text: string; progress: number | null; onCancel?: () => void; cancelLabel?: string; blink?: boolean;
}) {
  const pct = progress === null ? null : Math.max(0, Math.min(1, progress)) * 100;
  return (
    <div className="dlg" role="status" aria-live="polite">
      <div className="win-title">
        <span className="x-box" aria-hidden>✕</span>
        <span className="flex-1 truncate">{title}</span>
        <span className="flex gap-0.5" aria-hidden>
          <span className="tb-btn" /><span className="tb-btn" /><span className="tb-btn" />
        </span>
      </div>
      <div className={`dlg-text ${blink ? "blink" : ""}`}>{text}</div>
      <div className="dlg-row">
        <div className="dlg-track">
          {pct === null
            ? <div className="dlg-fill" style={{ width: "30%", animation: "indet 1.4s linear infinite" }} />
            : <div className="dlg-fill" style={{ width: `${pct}%` }} />}
        </div>
        <button className="dlg-cancel" disabled={!onCancel} onClick={onCancel}>{cancelLabel}</button>
      </div>
      <style>{`@keyframes indet { from { left: -30%; } to { left: 100%; } }`}</style>
    </div>
  );
}
