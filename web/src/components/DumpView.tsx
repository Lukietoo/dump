"use client";
import dynamic from "next/dynamic";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, VIEWS, type Layout, type MosaicPlan, type Photo, type Status, type View } from "@/lib/api";
import { CODE_URL, DEMO } from "@/lib/demo";
import { groupPhotos, mosaicTarget } from "@/lib/groups";
import { createDumpRefresher } from "@/lib/refresh";
import { addPhotos, MAX_PHOTOS, MINE } from "@/lib/local";
import Carousel from "./Carousel";
import Gallery from "./Gallery";
import Lightbox from "./Lightbox";

const PhotoMap = dynamic(() => import("./PhotoMap"), { ssr: false });

type Display = "map" | "gallery" | "carousel" | "mosaic";
const DISPLAYS: [Display, string][] = [["map", "Map"], ["gallery", "Gallery"], ["carousel", "Carousel"], ["mosaic", "Mosaic"]];
const SORT_LABEL: Record<View, string> = { similarity: "Look", people: "People", time: "Time", color: "Color", uploader: "Who shot it" };
const AUTOPLAY_MS = 5000;
const UPLOAD_BATCH = 12; // photos per request, so a big camera roll shows progress and sorts as it arrives
const MOSAIC_MIN = 10;
const EMPTY = "Nothing here yet.";
// Safari turns every picked photo into the first type listed unless its own type is listed too, so the common ones go first
const ACCEPT = "image/jpeg,image/png,image/webp,image/*,.heic,.heif";

export default function DumpView() {
  const { id: linked = "demo" } = useParams<{ id?: string }>(); // the hosted demo lives at the front page
  const [mine, setMine] = useState(false); // on the hosted demo: looking at the visitor's own photos
  const id = mine ? MINE : linked;
  const [layout, setLayout] = useState<Layout | null>(null);
  const [status, setStatus] = useState<Status>({ photos: 0, sorted: 0, processing: false, version: 0, error: null });
  const [link, setLink] = useState<"loading" | "ok" | "missing" | "offline">("loading");
  const [display, setDisplay] = useState<Display>("map");
  const [sort, setSort] = useState<View>("similarity");
  const [panel, setPanel] = useState<boolean | null>(null); // null: open on wide screens, closed on phones
  const [playing, setPlaying] = useState(true);
  const [mosaic, setMosaic] = useState<MosaicPlan | null>(null);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<Set<string> | null>(null);
  const [noAnswer, setNoAnswer] = useState(false);
  const [looking, setLooking] = useState(false);
  const [open, setOpen] = useState<Photo | null>(null);
  const [sending, setSending] = useState<{ done: number; total: number } | null>(null);
  const [note, setNote] = useState("");
  const [copied, setCopied] = useState(false);
  const [refresher] = useState(() => createDumpRefresher<Status, Layout>());
  const fileInput = useRef<HTMLInputElement>(null);
  const nameInput = useRef<HTMLInputElement>(null);
  const ready = !!layout && !layout.waiting;
  const stage = ready ? display : "map"; // only the map can show photos that aren't sorted yet
  const alone = mine || layout?.uploaders.length === 1;
  const views = useMemo(() => VIEWS.filter((v) => v !== "uploader" || !alone), [alone]); // "who shot it" needs a second person
  const nobody = !layout?.people.length, oneMoment = (layout?.moments.length ?? 0) < 2;
  const tour = useMemo(() => views.filter((v) => !(v === "people" && nobody) && !(v === "time" && oneMoment)), [views, nobody, oneMoment]); // skips a view with one group

  useEffect(() => {
    if (nameInput.current) nameInput.current.value = localStorage.getItem("dump:name") ?? "";
  }, []);

  // poll; pull a fresh layout whenever the worker finishes a sort
  const refresh = useCallback(() => refresher.refresh(id, api, {
    status: setStatus,
    layout: setLayout,
    ok: () => setLink("ok"),
    error: (e) => setLink(e instanceof ApiError && e.status === 404 ? "missing" : "offline"),
  }), [id, refresher]);

  useEffect(() => {
    refresher.activate(id);
    let live = true;
    let t: ReturnType<typeof setTimeout>;
    const tick = async () => {
      await refresh();
      if (live) t = setTimeout(tick, mine ? 300 : 2000); // after the answer, so slow replies can't pile up or overtake
    };
    tick();
    window.addEventListener("focus", refresh); // coming back to the tab shows what friends added right away
    return () => { refresher.invalidate(); live = false; clearTimeout(t); window.removeEventListener("focus", refresh); };
  }, [refresh, mine, id, refresher]);

  useEffect(() => {
    if (!layout || layout.waiting || layout.photos.length < MOSAIC_MIN) return;
    const target = mosaicTarget(layout);
    if (!target) return;
    let live = true;
    api.mosaic(id, target.id, 64).then((m) => live && setMosaic(m), () => live && setMosaic(null));
    return () => { live = false; };
  }, [id, layout]);

  // search as you type, and again when new photos land; a slow old answer never replaces a newer one
  useEffect(() => {
    const q = query.trim();
    if (!q || !layout) return;
    let live = true;
    const t = setTimeout(async () => {
      try {
        setLooking(true);
        const res = await api.search(id, q);
        if (!live) return;
        setLooking(false);
        setHits(new Set(res.map((r) => r.id)));
        setNoAnswer(false);
      } catch {
        if (!live) return;
        setLooking(false);
        setHits(null);
        setNoAnswer(true);
      }
    }, 250);
    return () => { live = false; clearTimeout(t); };
  }, [id, query, layout]);
  const shown = query.trim() ? hits : null;

  // auto-play walks the map through every sort, then the mosaic; any choice by hand stops it
  useEffect(() => {
    if (!playing || !ready) return;
    let k = 0;
    const t = setInterval(() => {
      k = (k + 1) % (tour.length + 1);
      setDisplay(k < tour.length ? "map" : "mosaic");
      setSort(tour[k] ?? "similarity");
    }, AUTOPLAY_MS);
    return () => clearInterval(t);
  }, [playing, ready, tour]);

  // on a phone the panel covers the photos, so it steps aside once something is picked
  const closeOnPhone = useCallback(() => setPanel((p) => (window.matchMedia("(min-width: 768px)").matches ? p : null)), []);

  // "\" toggles the panel
  const togglePanel = useCallback(() => setPanel((p) => !(p ?? window.matchMedia("(min-width: 768px)").matches)), []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "\\") togglePanel();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [togglePanel]);

  const choose = (d: Display, s?: View) => {
    setPlaying(false);
    setDisplay(d);
    if (s) setSort(s);
    closeOnPhone();
  };

  /** On the hosted demo, move between the saved dump and the visitor's own. */
  const openDump = (own: boolean) => {
    if (own === mine) return;
    // Stop old requests immediately, rather than waiting for effect cleanup after rendering.
    refresher.invalidate();
    setMine(own);
    setNote("");
    setLayout(null);
    setStatus({ photos: 0, sorted: 0, processing: false, version: 0, error: null });
    setMosaic(null);
    setQuery("");
    setHits(null);
    setNoAnswer(false);
    setDisplay("map");
    setSort("similarity");
    setPlaying(own);
  };

  const upload = async (list: FileList | null) => {
    const files = Array.from(list ?? []);
    if (fileInput.current) fileInput.current.value = ""; // so picking the same photos again still counts
    if (!files.length) return;
    if (DEMO) {
      setNote(files.length > MAX_PHOTOS ? `Taking the first ${MAX_PHOTOS}.` : "");
      openDump(true);
      closeOnPhone();
      await addPhotos(files);
      return;
    }
    const who = nameInput.current?.value.trim() || "you";
    localStorage.setItem("dump:name", who);
    setNote("");
    let skipped = 0;
    try {
      for (let k = 0; k < files.length; k += UPLOAD_BATCH) {
        setSending({ done: k, total: files.length });
        skipped += (await api.upload(id, who, files.slice(k, k + UPLOAD_BATCH))).skipped;
      }
      if (skipped) setNote(`Skipped ${count(skipped, "file that isn't a photo", "files that aren't photos")}.`);
    } catch {
      setNote("Upload stopped. Add the same photos again to finish, none will double up.");
    } finally {
      setSending(null);
    }
  };

  const rename = useCallback(async (person: number, name: string) => {
    try {
      await api.namePerson(id, person, name);
      await refresh();
    } catch {
      setNote("Couldn't save that name.");
    }
  }, [id, refresh]);

  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setNote("Couldn't copy. The link is in the address bar.");
    }
  };

  const byId = useMemo(() => new Map(layout?.photos.map((p) => [p.id, p]) ?? []), [layout]);
  const show = useCallback((p: Photo | null) => {
    setPlaying(false);
    setOpen(p);
  }, []);
  const pick = useCallback((pid: string) => show(byId.get(pid) ?? null), [byId, show]);
  const step = useCallback((dir: 1 | -1) => {
    if (!layout) return;
    const all = groupPhotos(layout, sort).flatMap((g) => g.photos); // the order on screen
    setOpen((cur) => {
      const list = cur && shown?.has(cur.id) ? all.filter((p) => shown.has(p.id)) : all; // within a search, stay in its matches
      const k = list.findIndex((p) => p.id === cur?.id);
      return k < 0 ? cur : list[(k + dir + list.length) % list.length];
    });
  }, [layout, sort, shown]);

  const days = layout?.moments.length ? [layout.moments[0].start, layout.moments[layout.moments.length - 1].end].map((d, _, all) => fmtDay(d, all[0].slice(0, 4) !== all[1].slice(0, 4))) : [];
  const unreadable = layout?.stats.unreadable ?? 0;
  const progress = status.sorted < status.photos ? `reading ${status.sorted + 1} of ${status.photos}…` : "sorting…";
  const lines = [
    layout
      ? [
          count(layout.photos.length, "photo"),
          ready && count(layout.stats.people, "person", "people"),
          ready && !alone && `${layout.uploaders.length} ${DEMO ? "friends" : "of you"}`,
        ].filter(Boolean).join(", ")
      : link === "loading" ? "" : count(status.photos, "photo"),
    [...new Set(days)].join(" to "),
    !layout ? ""
      : link === "offline" ? `${DEMO ? "the photos didn't load" : "can't reach the worker"}, retrying…`
      : status.error ? "the last sort failed, add photos to retry"
      : mine && status.processing ? progress
      : status.processing ? "sorting new photos…"
      : unreadable ? `${count(unreadable, "file")} couldn't be read` : "",
  ].filter(Boolean);
  const [title, text] =
    mine ? (unreadable && !status.processing ? ["Couldn't open those.", "Try JPEG, PNG or HEIC photos."]
      : status.error ? ["That didn't work.", "Check your connection, then add your photos again."] : ["Getting ready…", "About 25 MB to download the first time."])
    : link === "loading" ? ["", ""] // for the second before anything is known, say nothing
    : link === "missing" ? ["No dump here.", "Check the link, or start a new one."]
    : link === "offline" ? [DEMO ? "The photos didn't load." : "Can't reach the worker.", "Trying again every few seconds."]
    : DEMO ? ["", ""]
    : status.error ? ["Sorting failed.", "Add photos again to retry."]
    : status.photos || sending ? ["Sorting…", "The first photos show up in a few seconds."]
    : [EMPTY, "Add photos from the panel. Anyone with the link can add theirs."];

  const stageLeft = panel === false ? "left-0" : "left-0 md:left-64";
  const panelPos = panel === null ? "max-md:-translate-x-full max-md:invisible" : panel ? "" : "-translate-x-full invisible";

  return (
    <main className="fixed inset-0 overflow-hidden bg-ink text-paper" onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault(); // or the browser would open the photo instead
        if (!sending && !(mine && status.processing) && link !== "missing") upload(e.dataTransfer.files);
      }}>
      {/* stage */}
      <div className={`absolute inset-y-0 right-0 transition-[left] duration-500 ease-out ${stageLeft}`}>
        {(stage === "map" || stage === "mosaic") && (
          <PhotoMap key={id} dump={id} layout={layout} view={stage === "mosaic" ? "mosaic" : sort} highlight={shown} mosaic={mosaic} onPick={pick} onName={rename} />
        )}
        {layout && stage === "gallery" && <Gallery dump={id} layout={layout} sort={sort} only={shown} onOpen={show} />}
        {layout && stage === "carousel" && <Carousel dump={id} layout={layout} sort={sort} />}
        {layout && stage === "mosaic" && layout.photos.length < MOSAIC_MIN && (
          <Message title="Not enough photos yet." text={`A mosaic needs at least ${MOSAIC_MIN}.`} />
        )}
        {!layout?.photos.length && title && <Message title={title} text={text} />}
        {!layout && title === EMPTY && (
          <button onClick={() => setPanel(true)} className="absolute inset-x-0 top-[62%] mx-auto w-40 bg-paper py-2.5 text-sm text-ink md:hidden">
            Add photos
          </button>
        )}
      </div>

      {/* panel toggle, always reachable */}
      <button onClick={togglePanel} aria-label="Toggle panel" title="Toggle panel ( \ )"
        className="absolute left-4 top-4 z-30 grid h-8 w-8 place-items-center text-paper/70 transition hover:text-paper max-md:left-2.5 max-md:top-2.5 max-md:h-11 max-md:w-11 max-md:rounded-full max-md:bg-ink/85">
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.4">
          <rect x="2" y="3" width="14" height="12" rx="1.5" />
          <line x1="7" y1="3" x2="7" y2="15" />
        </svg>
      </button>

      {/* with the panel hidden, how far the visitor's own photos are */}
      {layout && mine && status.processing && !panel && (
        <p className={`absolute left-14 top-4 z-10 grid h-8 place-items-center rounded-full bg-ink/85 px-2 text-xs text-muted ${panel === null ? "md:hidden" : ""}`}>
          {progress}
        </p>
      )}

      {panel && <button aria-label="Close panel" onClick={closeOnPhone} className="absolute inset-0 z-10 bg-paper/10 md:hidden" />}

      {/* the panel: every control lives here. Hidden, it stays mounted, so a typed name or search isn't lost */}
      <aside className={`no-scrollbar absolute inset-y-0 left-0 z-20 flex w-64 flex-col overflow-y-auto border-r border-line bg-ink/95 px-6 pb-6 pt-16 backdrop-blur [@media(max-height:720px)]:pt-12 transition-[transform,visibility] duration-500 ease-out ${panelPos}`}>
        <h1 className="font-serif text-4xl leading-none">dump.</h1>
        <p className="mt-2 text-xs leading-relaxed text-muted">
          {lines.map((l) => <span key={l} className="block">{l}</span>)}
        </p>

        <nav className="mt-8 space-y-0.5 [@media(max-height:720px)]:mt-4 short:grid short:grid-cols-2 short:space-y-0">
          {DISPLAYS.map(([d, label]) => (
            <Item key={d} active={display === d} onClick={() => choose(d)}>{label}</Item>
          ))}
        </nav>

        {display !== "mosaic" && (
          <div className="mt-7 [@media(max-height:720px)]:mt-4">
            <p className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-muted">Sort by</p>
            <div className="short:grid short:grid-cols-2">
              {views.map((v) => (
                <Item key={v} small active={sort === v} onClick={() => choose(display, v)}>{SORT_LABEL[v]}</Item>
              ))}
            </div>
          </div>
        )}

        <input placeholder={DEMO && !mine ? "Try “pancakes”" : "Find a photo…"} aria-label="Find a photo" value={query}
          onChange={(e) => {
            setPlaying(false);
            setQuery(e.target.value);
            if (!e.target.value.trim()) {
              setHits(null);
              setNoAnswer(false);
            }
          }}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.currentTarget.blur();
            closeOnPhone();
          }}
          className="mt-7 border-b [@media(max-height:720px)]:mt-4 border-line bg-transparent pb-1.5 text-sm max-md:text-base outline-none placeholder:text-muted focus:border-paper/50" />
        {looking && !shown && <p className="mt-1.5 text-xs text-muted">Looking…</p>}
        {shown?.size === 0 && <p className="mt-1.5 text-xs text-muted">Nothing like that in here.</p>}
        {noAnswer && (
          <p className="mt-1.5 text-xs text-muted">
            {DEMO && !mine ? "This demo only knows some words. Try sunset, tacos or red hair." : "Search isn't answering right now."}
          </p>
        )}

        <div className="mt-auto space-y-3 pt-6 text-sm [@media(max-height:720px)]:space-y-2 [@media(max-height:720px)]:pt-3">
          {playing && layout && (
            <button onClick={() => setPlaying(false)} className="block text-xs text-muted hover:text-paper">
              ● playing through every view · stop
            </button>
          )}
          {note && <p role="status" className="text-xs text-muted">{note}</p>}
          <input ref={fileInput} type="file" accept={ACCEPT} multiple hidden onChange={(e) => upload(e.target.files)} />
          {DEMO ? (
            <>
              <p className="text-xs leading-relaxed text-muted">
                {mine ? "Your photos stay on this device and are gone when you close the page." : "These photos are AI-generated. Yours would stay on your device."}
              </p>
              <button onClick={() => fileInput.current?.click()} disabled={mine && status.processing}
                className="w-full bg-paper py-2 text-ink transition hover:opacity-85 disabled:opacity-50">
                {!mine ? "Sort your own photos" : status.processing ? "Sorting…" : "Add more photos"}
              </button>
              {mine
                ? <button onClick={() => openDump(false)} className="block w-full text-left text-xs text-muted hover:text-paper">Back to the demo</button>
                : <a href={CODE_URL} className="block text-xs text-muted hover:text-paper">Get the code</a>}
            </>
          ) : (
            <>
              <input ref={nameInput} placeholder="Your name" aria-label="Your name" maxLength={20}
                className="w-full border-b border-line bg-transparent pb-1.5 max-md:text-base outline-none placeholder:text-muted focus:border-paper/50" />
              <button onClick={() => fileInput.current?.click()} disabled={!!sending || link === "missing"}
                className="w-full bg-paper py-2 text-ink transition hover:opacity-85 disabled:opacity-50">
                {sending ? `Uploading ${sending.done} of ${sending.total}…` : "Add photos"}
              </button>
              <button onClick={copyLink} className="w-full text-left text-xs text-muted hover:text-paper">
                {copied ? "Link copied" : "Copy invite link"}
              </button>
            </>
          )}
        </div>
      </aside>

      {layout && <Lightbox dump={id} layout={layout} photo={open} onClose={() => setOpen(null)} onStep={step} />}
    </main>
  );
}

const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

function fmtDay(iso: string, withYear: boolean) {
  return new Date(iso).toLocaleString("en-US", { weekday: withYear ? undefined : "short", month: "short", day: "numeric", year: withYear ? "numeric" : undefined });
}

function Message({ title, text }: { title: string; text: string }) {
  return (
    <div className="pointer-events-none absolute inset-0 grid place-items-center px-6 text-center">
      <div>
        <p className="font-serif text-4xl italic">{title}</p>
        <p className="mt-2 text-sm text-muted">{text}</p>
      </div>
    </div>
  );
}

function Item({ active, small, onClick, children }: { active: boolean; small?: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick} aria-pressed={active}
      className={`group flex w-full items-center gap-2 py-0.5 text-left transition ${small ? "text-sm" : "font-serif text-2xl short:text-xl"} ${active ? "text-paper" : "text-muted hover:text-paper"}`}>
      <span className={`h-px transition-all ${active ? "w-4 bg-paper" : "w-0 bg-muted group-hover:w-2"}`} />
      {children}
    </button>
  );
}
