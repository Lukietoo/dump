"use client";
import { AnimatePresence, motion } from "framer-motion";
import dynamic from "next/dynamic";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, VIEWS, type Layout, type MosaicPlan, type Photo, type View } from "@/lib/api";
import Carousel from "./Carousel";
import Gallery from "./Gallery";
import Lightbox from "./Lightbox";

const PhotoMap = dynamic(() => import("./PhotoMap"), { ssr: false });

type Display = "map" | "gallery" | "carousel" | "mosaic";
const DISPLAYS: [Display, string][] = [["map", "Map"], ["gallery", "Gallery"], ["carousel", "Carousel"], ["mosaic", "Mosaic"]];
const SORT_LABEL: Record<View, string> = { similarity: "Look", people: "People", time: "Time", color: "Color", uploader: "Who shot it" };
const AUTOPLAY_MS = 5000;

export default function DumpView() {
  const { id } = useParams<{ id: string }>();
  const [layout, setLayout] = useState<Layout | null>(null);
  const [status, setStatus] = useState({ photos: 0, processing: false, version: 0 });
  const [display, setDisplay] = useState<Display>("map");
  const [sort, setSort] = useState<View>("similarity");
  const [panel, setPanel] = useState(true);
  const [playing, setPlaying] = useState(true);
  const [mosaic, setMosaic] = useState<MosaicPlan | null>(null);
  const [hits, setHits] = useState<Set<string> | null>(null);
  const [open, setOpen] = useState<Photo | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const version = useRef(-1);
  const fileInput = useRef<HTMLInputElement>(null);
  const nameInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (nameInput.current) nameInput.current.value = localStorage.getItem("dump:name") ?? "";
  }, []);

  // poll; pull a fresh layout whenever the worker finishes a sort
  useEffect(() => {
    let live = true;
    const tick = async () => {
      try {
        const st = await api.status(id);
        if (!live) return;
        setStatus(st);
        if (st.version > 0 && st.version !== version.current) {
          version.current = st.version;
          setLayout(await api.layout(id));
        }
      } catch {}
    };
    tick();
    const t = setInterval(tick, 2000);
    return () => { live = false; clearInterval(t); };
  }, [id]);

  // mosaic target: the best shot with the most faces
  useEffect(() => {
    if (!layout || layout.photos.length < 10) return;
    const target = [...layout.photos].filter((p) => p.is_best).sort((a, b) => b.faces.length - a.faces.length || b.score - a.score)[0];
    if (target) api.mosaic(id, target.id, 44).then(setMosaic).catch(() => setMosaic(null));
  }, [id, layout]);

  // auto-play walks the map through every sort, then the mosaic; any choice by hand stops it
  useEffect(() => {
    if (!playing || !layout) return;
    const seq: [Display, View][] = [...VIEWS.map((v) => ["map", v] as [Display, View]), ["mosaic", "similarity"]];
    let k = 0;
    const t = setInterval(() => {
      k = (k + 1) % seq.length;
      setDisplay(seq[k][0]);
      setSort(seq[k][1]);
    }, AUTOPLAY_MS);
    return () => clearInterval(t);
  }, [playing, layout]);

  // "\" toggles the panel
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "\\") setPanel((p) => !p);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const choose = (d: Display, s?: View) => {
    setPlaying(false);
    setDisplay(d);
    if (s) setSort(s);
  };

  const upload = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    const who = nameInput.current?.value.trim() || "you";
    localStorage.setItem("dump:name", who);
    try { await api.upload(id, who, Array.from(files)); } finally { setBusy(false); }
  };

  const search = async (q: string) => {
    if (!q.trim()) return setHits(null);
    const res = await api.search(id, q);
    setHits(new Set(res.slice(0, 12).map((r) => r.id)));
  };

  const byId = useMemo(() => new Map(layout?.photos.map((p) => [p.id, p]) ?? []), [layout]);
  const pick = useCallback((pid: string) => setOpen(byId.get(pid) ?? null), [byId]);
  const step = useCallback((dir: 1 | -1) => {
    if (!layout) return;
    setOpen((cur) => {
      if (!cur) return cur;
      const list = [...layout.photos].sort((a, b) => a.time.localeCompare(b.time));
      const k = list.findIndex((p) => p.id === cur.id);
      return list[(k + dir + list.length) % list.length];
    });
  }, [layout]);

  const range = layout?.moments.length
    ? `${fmtDay(layout.moments[0].start)} to ${fmtDay(layout.moments[layout.moments.length - 1].end)}`
    : "";

  return (
    <main className="fixed inset-0 overflow-hidden bg-ink text-paper">
      {/* stage */}
      <div className={`absolute inset-y-0 right-0 transition-[left] duration-500 ease-out ${panel ? "left-0 md:left-64" : "left-0"}`}>
        {(display === "map" || display === "mosaic") && (
          <PhotoMap dump={id} layout={layout} view={display === "mosaic" ? "mosaic" : sort} highlight={hits} mosaic={mosaic} onPick={pick} />
        )}
        {layout && display === "gallery" && <Gallery dump={id} layout={layout} sort={sort} highlight={hits} onOpen={setOpen} />}
        {layout && display === "carousel" && <Carousel dump={id} layout={layout} sort={sort} />}
        {!layout && (
          <div className="absolute inset-0 grid place-items-center text-center">
            <div>
              <p className="font-serif text-4xl italic">{status.photos ? "Sorting…" : "Nothing here yet."}</p>
              <p className="mt-2 text-sm text-muted">Add photos from the panel. Anyone with the link can add theirs.</p>
            </div>
          </div>
        )}
      </div>

      {/* panel toggle, always reachable */}
      <button onClick={() => setPanel((p) => !p)} aria-label={panel ? "Hide panel" : "Show panel"} title="Toggle panel ( \\ )"
        className="absolute left-4 top-4 z-30 grid h-8 w-8 place-items-center text-paper/70 transition hover:text-paper">
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.4">
          <rect x="2" y="3" width="14" height="12" rx="1.5" />
          <line x1="7" y1="3" x2="7" y2="15" />
        </svg>
      </button>

      {/* the panel: every control lives here */}
      <AnimatePresence initial={false}>
        {panel && (
          <motion.aside key="panel" initial={{ x: -260, opacity: 0 }} animate={{ x: 0, opacity: 1 }} exit={{ x: -260, opacity: 0 }}
            transition={{ type: "spring", stiffness: 320, damping: 34 }}
            className="absolute inset-y-0 left-0 z-20 flex w-64 flex-col border-r border-line bg-ink/95 px-6 pb-6 pt-16 backdrop-blur">
            <h1 className="font-serif text-4xl leading-none">dump.</h1>
            <p className="mt-2 text-xs leading-relaxed text-muted">
              {status.photos} photos{layout ? `, ${layout.stats.people} people, ${layout.uploaders.length} of you` : ""}
              {range && <><br />{range}</>}
              {status.processing && <><br />sorting new photos…</>}
            </p>

            <nav className="mt-8 space-y-0.5">
              {DISPLAYS.map(([d, label]) => (
                <Item key={d} active={display === d} onClick={() => choose(d)}>{label}</Item>
              ))}
            </nav>

            {display !== "mosaic" && (
              <div className="mt-7">
                <p className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-muted">Sort by</p>
                {VIEWS.map((v) => (
                  <Item key={v} small active={sort === v} onClick={() => choose(display, v)}>{SORT_LABEL[v]}</Item>
                ))}
              </div>
            )}

            <input placeholder="Find a photo…" onChange={(e) => search(e.target.value)}
              className="mt-7 border-b border-line bg-transparent pb-1.5 text-sm outline-none placeholder:text-muted focus:border-paper/50" />

            <div className="mt-auto space-y-3 text-sm">
              {playing && layout && (
                <button onClick={() => setPlaying(false)} className="block text-xs text-muted hover:text-paper">
                  ● playing through every view · stop
                </button>
              )}
              <input ref={nameInput} placeholder="Your name"
                className="w-full border-b border-line bg-transparent pb-1.5 outline-none placeholder:text-muted focus:border-paper/50" />
              <button onClick={() => fileInput.current?.click()} disabled={busy}
                className="w-full bg-paper py-2 text-ink transition hover:opacity-85 disabled:opacity-50">
                {busy ? "Uploading…" : "Add photos"}
              </button>
              <input ref={fileInput} type="file" accept="image/*" multiple hidden onChange={(e) => upload(e.target.files)} />
              <button onClick={() => { navigator.clipboard.writeText(window.location.href); setCopied(true); setTimeout(() => setCopied(false), 1500); }}
                className="w-full text-left text-xs text-muted hover:text-paper">
                {copied ? "Link copied" : "Copy invite link"}
              </button>
            </div>
          </motion.aside>
        )}
      </AnimatePresence>

      {layout && <Lightbox dump={id} layout={layout} photo={open} onClose={() => setOpen(null)} onStep={step} />}
    </main>
  );
}

function fmtDay(iso: string) {
  return new Date(iso).toLocaleString("en-US", { weekday: "short", month: "short", day: "numeric" });
}

function Item({ active, small, onClick, children }: { active: boolean; small?: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick}
      className={`group flex w-full items-center gap-2 py-0.5 text-left transition ${small ? "text-sm" : "font-serif text-2xl"} ${active ? "text-paper" : "text-muted hover:text-paper"}`}>
      <span className={`h-px transition-all ${active ? "w-4 bg-paper" : "w-0 bg-muted group-hover:w-2"}`} />
      {children}
    </button>
  );
}
