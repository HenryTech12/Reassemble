"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { API, getJSON, postJSON } from "@/lib/api";
import { StatusDialog, Win } from "@/components/Chrome";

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
  const [uploadPct, setUploadPct] = useState<number | null>(null);

  useEffect(() => {
    getJSON<Sample[]>("/api/samples").then(setSamples).catch(() => setErr(`Terminal offline: the API at ${API} is not reachable.`));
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
      const id = await postWithProgress(API + "/api/jobs", fd, (pct) => {
        setUploadPct(pct < 100 ? pct : null);
        setStatus(pct < 100 ? `Uploading evidence… ${pct}%` : "Waiting for terminal (a sleeping server can take a minute)…");
      });
      router.push(`/job/${id}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatus(null);
      setBusy(false);
    }
  }

  async function trySample(name: string) {
    setBusy(true);
    setStatus("Loading evidence…");
    try {
      const { id } = await postJSON<{ id: string }>("/api/jobs/sample", { sample: name });
      router.push(`/job/${id}`);
    } catch (e) {
      setErr(String(e));
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-3 lg:grid-cols-[230px_minmax(0,1fr)]">
      {/* left: sample list, like the grey button column on the workstation */}
      <Win title="Evidence Library" className="order-2 lg:order-1" bodyClass="p-2 space-y-1">
        <div className="caption px-1 pt-1">Synthetic cases (known answers)</div>
        {samples.length === 0 && <div className="sunken p-2 text-[11px] text-[#c9d0d8]">Loading library… (the free server can take up to a minute to wake up)</div>}
        {samples.map((s) => (
          <button key={s.name} className="bar-btn flex items-center gap-2" disabled={busy} onClick={() => trySample(s.name)}
            title={`${s.kind}, ${s.pieces} pieces`}>
            <span className="flex-1 truncate">{s.name}</span>
            <span className="text-[10px] font-normal opacity-70 shrink-0">{s.pieces}</span>
          </button>
        ))}
      </Win>

      {/* centre: intake terminal */}
      <Win title="Document Scanning Terminal" className="order-1 lg:order-2 min-w-0" bodyClass="p-1.5">
        <div className="pane relative overflow-hidden p-4 sm:p-6" style={{ minHeight: 460 }}>
          <div className="relative z-10 max-w-2xl mx-auto space-y-4">
            <div>
              <div className="text-[11px] uppercase tracking-[.18em] text-[#4b5b6c]">Evidence intake</div>
              <h1 className="text-2xl sm:text-3xl font-bold text-[#15202b]">Reassemble a shredded document</h1>
              <p className="text-sm text-[#3a4756] mt-1">
                Scan the strips one by one, or photograph them side by side on a dark background (best: the printable{" "}
                <a className="underline font-semibold" href={`${API}/api/mat.pdf`}>capture mat</a>). Each scrap is treated as part
                of a huge jigsaw puzzle: edges, text lines, colour and shape are analysed and used to rebuild the original.
              </p>
            </div>

            <div className="flex gap-1">
              {(["pieces", "photo"] as const).map((m) => (
                <button key={m} onClick={() => setMode(m)} aria-pressed={mode === m}
                  className={`bar-btn !w-auto px-3 ${mode === m ? "on" : ""}`}>
                  {m === "pieces" ? "Piece images" : "One photo / scan"}
                </button>
              ))}
            </div>

            <label
              onDragOver={(e) => { e.preventDefault(); setOver(true); }}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => { e.preventDefault(); setOver(false); choose(Array.from(e.dataTransfer.files)); }}
              className={`block border-2 border-dashed p-6 sm:p-10 text-center cursor-pointer transition ${over ? "border-[#c0262c] bg-[#c0262c]/5" : "border-[#7d8a98] hover:border-[#3a4756]"}`}
            >
              <input type="file" multiple={mode === "pieces"} accept="image/*" className="hidden"
                onChange={(e) => choose(Array.from(e.target.files ?? []))} />
              <div className="text-3xl text-[#c0262c] mb-1">⇣</div>
              <div className="text-sm font-semibold text-[#15202b]">{files.length ? `${files.length} file(s) ready` : "Drop images here, or tap to choose"}</div>
              <div className="text-xs text-[#4b5b6c] mt-1">
                {mode === "photo"
                  ? "One photo of the pieces side by side, not touching, on a dark background (or the capture mat)."
                  : "One image per piece. PNG with transparency works best."}
              </div>
            </label>

            <label className="flex items-center gap-2 text-sm text-[#2c3846] cursor-pointer">
              <input type="checkbox" checked={mixed} onChange={(e) => setMixed(e.target.checked)} />
              This pile may contain several documents (separate them automatically)
            </label>

            {busy ? (
              <div className="grid place-items-center pt-2">
                <StatusDialog title="Document Scanning Terminal" text={(status ?? "Starting…").toUpperCase()}
                  progress={uploadPct === null ? null : uploadPct / 100} />
              </div>
            ) : (
              <button className="bar-btn on !w-auto px-6 !h-8 text-[13px]" disabled={!files.length} onClick={upload}>
                Begin restoration
              </button>
            )}
            {err && <p className="text-sm font-semibold text-[#7a1518]">{err}</p>}
          </div>
        </div>
        <p className="text-[11px] text-[#9aa3ad] px-1 pt-1.5">
          For recovering your own documents, testing your organisation&apos;s shredders, archives and education only.
          Don&apos;t use it on documents you have no right to access.
        </p>
      </Win>
    </div>
  );
}

/** Downscale very large photos before upload. 4000 px (a typical 12 MP phone camera) keeps
 * the detail at strip edges that matching depends on; bigger photos add upload time only. */
async function shrinkPhoto(file: File, maxSide = 4000): Promise<Blob | File> {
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
