"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { API, getJSON, postJSON } from "@/lib/api";

type Sample = { name: string; kind: string; pieces: number };

export default function Home() {
  const router = useRouter();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [mode, setMode] = useState<"pieces" | "photo">("pieces");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [mixed, setMixed] = useState(false);

  useEffect(() => {
    getJSON<Sample[]>("/api/samples").then(setSamples).catch(() => setErr(`API not reachable at ${API} — run "make api".`));
  }, []);

  function choose(list: File[]) {
    setFiles(list);
    setErr(null);
    if (list.length === 1) setMode("photo"); // a single image is always a photo of pieces
  }

  async function upload() {
    setBusy(true);
    setErr(null);
    try {
      const fd = new FormData();
      const asPhoto = mode === "photo" || files.length === 1;
      if (asPhoto) {
        setStatus("Preparing photo…");
        fd.append("files", await shrinkPhoto(files[0]));
      } else {
        files.forEach((f) => fd.append("files", f));
      }
      fd.append("mode", asPhoto ? "photo" : "pieces");
      fd.append("mixed", mixed ? "true" : "false");
      const id = await postWithProgress(API + "/api/jobs", fd, (pct) =>
        setStatus(pct < 100 ? `Uploading… ${pct}%` : "Uploaded. Waiting for the server (the free server may need up to a minute to wake up)…"));
      router.push(`/job/${id}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatus(null);
      setBusy(false);
    }
  }

  async function trySample(name: string) {
    setBusy(true);
    try {
      const { id } = await postJSON<{ id: string }>("/api/jobs/sample", { sample: name });
      router.push(`/job/${id}`);
    } catch (e) {
      setErr(String(e));
      setBusy(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-6">
      <section className="panel p-4 sm:p-6 min-w-0">
        <p className="label mb-2">evidence intake</p>
        <h1 className="text-2xl font-semibold text-white mb-1">Reassemble a shredded document</h1>
        <p className="text-lab-dim text-sm mb-5">
          Drop scans of individual strips, or one photo of strips laid on the{" "}
          <a className="underline hover:text-white" href={`${API}/api/mat.pdf`}>capture mat</a>. The solver scores every pair of
          edges, orders the pieces, and hands you an editor to fix what it got wrong.
        </p>
        <div className="flex gap-2 mb-3">
          {(["pieces", "photo"] as const).map((m) => (
            <button key={m} onClick={() => setMode(m)} aria-pressed={mode === m} className={`btn ${mode === m ? "btn-on" : ""}`}>
              {m === "pieces" ? "Piece images" : "One photo / scan"}
            </button>
          ))}
        </div>
        <label
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); choose(Array.from(e.dataTransfer.files)); }}
          className={`block border-2 border-dashed rounded-lg p-6 sm:p-10 text-center cursor-pointer transition ${over ? "border-lab-accent bg-sky-500/5" : "border-lab-line hover:border-lab-dim"}`}
        >
          <input type="file" multiple={mode === "pieces"} accept="image/*" className="hidden"
            onChange={(e) => choose(Array.from(e.target.files ?? []))} />
          <div className="font-mono text-lab-accent text-3xl mb-2">⇣</div>
          <div className="text-sm">{files.length ? `${files.length} file(s) ready` : "Drag & drop images here, or click to choose"}</div>
          <div className="text-xs text-lab-dim mt-1">
            {mode === "photo"
              ? "One photo of the pieces side by side, not touching, on a dark background (or the capture mat)."
              : "One image per piece. PNG with transparency works best."}
          </div>
        </label>
        <label className="mt-3 flex items-center gap-2 text-sm text-lab-dim cursor-pointer">
          <input type="checkbox" checked={mixed} onChange={(e) => setMixed(e.target.checked)} />
          This pile may contain several documents (separate them automatically)
        </label>
        <div className="mt-4 flex items-center gap-3">
          <button className="btn btn-primary" disabled={!files.length || busy} onClick={upload}>
            {busy ? "Working…" : "Reconstruct"}
          </button>
          {status && !err && <span className="text-sm text-lab-accent">{status}</span>}
        </div>
        {err && <p className="mt-3 text-sm text-lab-bad">{err}</p>}
      </section>

      <section className="panel p-4 sm:p-6 min-w-0">
        <p className="label mb-2">or try a sample</p>
        <p className="text-sm text-lab-dim mb-4">Synthetic cases with known ground truth, so you also get accuracy numbers.</p>
        {samples.length === 0 && <p className="text-sm text-lab-dim">No samples yet — run <code className="font-mono">make demo-synth</code>.</p>}
        <ul className="divide-y divide-lab-line">
          {samples.map((s) => (
            <li key={s.name} className="flex items-center gap-3 py-2">
              <span className="font-mono text-sm text-white flex-1 min-w-0 truncate">{s.name}</span>
              <span className="chip hidden sm:inline">{s.kind}</span>
              <span className="text-xs text-lab-dim w-14 text-right shrink-0">{s.pieces} pcs</span>
              <button className="btn" disabled={busy} onClick={() => trySample(s.name)}>Try</button>
            </li>
          ))}
        </ul>
      </section>

      <p className="lg:col-span-2 text-xs text-lab-dim">
        For recovering your own documents, testing your organisation&apos;s shredders, archives and education only. Don&apos;t
        use it on documents you have no right to access.
      </p>
    </div>
  );
}


/** Downscale big phone photos before upload: 3000 px on the long side is plenty for
 * segmentation, and a 12 MP photo shrinks from ~5 MB to well under 1 MB on mobile data. */
async function shrinkPhoto(file: File, maxSide = 3000): Promise<Blob | File> {
  try {
    const bmp = await createImageBitmap(file);
    const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
    if (scale === 1 && file.size < 2_000_000) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bmp.width * scale);
    canvas.height = Math.round(bmp.height * scale);
    canvas.getContext("2d")!.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, "image/jpeg", 0.9));
    return blob ? new File([blob], "photo.jpg", { type: "image/jpeg" }) : file;
  } catch {
    return file; // unsupported format in this browser: send the original
  }
}

/** POST with upload progress (fetch can't report it); resolves to the new job id. */
function postWithProgress(url: string, body: FormData, onProgress: (pct: number) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(Math.round((100 * e.loaded) / e.total)); };
    xhr.upload.onload = () => onProgress(100);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { resolve(JSON.parse(xhr.responseText).id); } catch { reject(new Error("Unexpected server response.")); }
      } else {
        let msg = xhr.responseText;
        try { msg = JSON.parse(xhr.responseText).detail ?? msg; } catch { /* keep text */ }
        reject(new Error(`Upload failed (${xhr.status}): ${msg}`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error while uploading. Check your connection and try again."));
    xhr.send(body);
  });
}
