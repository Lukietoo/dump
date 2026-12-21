"use client";
import dynamic from "next/dynamic";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, VIEWS, type Layout, type MosaicPlan, type View } from "@/lib/api";

const PhotoMap = dynamic(() => import("@/components/PhotoMap"), { ssr: false });

type Mode = View | "mosaic";
const MODES: Mode[] = [...VIEWS, "mosaic"];
const LABEL: Record<Mode, string> = {
  similarity: "Similar", people: "People", time: "Time", color: "Color", uploader: "Who shot it", mosaic: "Mosaic",
};
const AUTOPLAY_MS = 4500;

export default function DumpView() {
  const { id } = useParams<{ id: string }>();
  const [layout, setLayout] = useState<Layout | null>(null);
  const [status, setStatus] = useState({ photos: 0, processing: false, version: 0 });
  const [mode, setMode] = useState<Mode>("similarity");
  const [autoplay, setAutoplay] = useState(true);
  const [mosaic, setMosaic] = useState<MosaicPlan | null>(null);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<Set<string> | null>(null);
  const nameInput = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const version = useRef(-1);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (nameInput.current) nameInput.current.value = localStorage.getItem("dump:name") ?? "";
  }, []);

  // poll status; pull a fresh layout whenever the worker finishes a new sort
  useEffect(() => {
    let live = true;
    const tick = async () => {
      try {
        const st = await api.status(id);
        if (!live) return;
        setStatus(st);
        if (st.version !== version.current && st.version > 0) {
          version.current = st.version;
          setLayout(await api.layout(id));
        }
      } catch {}
    };
    tick();
    const t = setInterval(tick, 2000);
    return () => { live = false; clearInterval(t); };
  }, [id]);

  // mosaic target = the sharpest "best" shot with the most faces
  useEffect(() => {
    if (!layout || layout.photos.length < 10) return;
    const target = [...layout.photos].filter((p) => p.is_best).sort((a, b) => b.faces.length - a.faces.length)[0];
    if (target) api.mosaic(id, target.id, 44).then(setMosaic).catch(() => setMosaic(null));
  }, [id, layout]);

  // autoplay cycles the views; any click on a tab takes over
  useEffect(() => {
    if (!autoplay || !layout) return;
    const t = setInterval(() => setMode((m) => MODES[(MODES.indexOf(m) + 1) % MODES.length]), AUTOPLAY_MS);
    return () => clearInterval(t);
  }, [autoplay, layout]);

  const pick = useCallback((m: Mode) => { setAutoplay(false); setMode(m); }, []);

  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    const who = nameInput.current?.value.trim() || "you";
    localStorage.setItem("dump:name", who);
    try { await api.upload(id, who, Array.from(files)); } finally { setBusy(false); }
  };

  const runSearch = async (q: string) => {
    setQuery(q);
    if (!q.trim()) return setHits(null);
    const res = await api.search(id, q);
    setHits(new Set(res.slice(0, 12).map((r) => r.id)));
  };

  const share = typeof window !== "undefined" ? window.location.href : "";

  return (
    <main className="fixed inset-0 overflow-hidden bg-[#0b0b0e] text-white">
      <PhotoMap dump={id} layout={layout} view={mode} highlight={hits} mosaic={mosaic} />

      <header className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-4 p-5">
        <div className="pointer-events-auto">
          <h1 className="text-2xl font-semibold tracking-tight">dump<span className="text-[#ff5d73]">.</span></h1>
          <p className="text-sm text-white/50">
            {status.photos} photos
            {layout ? ` · ${layout.stats.people} people · ${layout.moments.length} moments · ${layout.uploaders.length} uploaders` : ""}
            {status.processing ? " · sorting…" : ""}
          </p>
        </div>
        <div className="pointer-events-auto flex items-center gap-2">
          <input ref={nameInput} placeholder="your name"
            className="w-32 rounded-full bg-white/10 px-4 py-2 text-sm outline-none placeholder:text-white/40" />
          <button onClick={() => fileInput.current?.click()} disabled={busy}
            className="rounded-full bg-white px-4 py-2 text-sm font-medium text-black disabled:opacity-50">
            {busy ? "Uploading…" : "Add photos"}
          </button>
          <input ref={fileInput} type="file" accept="image/*" multiple hidden onChange={(e) => upload(e.target.files)} />
          <button onClick={() => navigator.clipboard.writeText(share)}
            className="rounded-full bg-white/10 px-4 py-2 text-sm">Copy invite link</button>
        </div>
      </header>

      {!layout && (
        <div className="absolute inset-0 grid place-items-center text-center text-white/60">
          <div>
            <p className="text-lg">{status.photos ? "Sorting your dump…" : "Drop in a camera roll to start."}</p>
            <p className="text-sm text-white/40">Everyone with the link adds to the same dump.</p>
          </div>
        </div>
      )}

      <footer className="absolute inset-x-0 bottom-0 flex flex-wrap items-center justify-center gap-3 p-5">
        <nav className="flex rounded-full bg-white/10 p-1 backdrop-blur">
          {MODES.map((m) => (
            <button key={m} onClick={() => pick(m)}
              className={`rounded-full px-4 py-2 text-sm transition ${mode === m ? "bg-white text-black" : "text-white/70 hover:text-white"}`}>
              {LABEL[m]}
            </button>
          ))}
        </nav>
        <button onClick={() => setAutoplay((a) => !a)} className="rounded-full bg-white/10 px-4 py-2 text-sm text-white/70">
          {autoplay ? "Pause" : "Autoplay"}
        </button>
        <input value={query} onChange={(e) => runSearch(e.target.value)} placeholder='search "beach at night"'
          className="w-56 rounded-full bg-white/10 px-4 py-2 text-sm outline-none placeholder:text-white/40" />
      </footer>
    </main>
  );
}
