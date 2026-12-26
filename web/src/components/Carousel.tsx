"use client";
// The post: ten 4:5 slides picked from the dump (best shot per group, no duplicates), swipeable.
// Drag, arrow keys or the strip below all move it; tapping a strip photo swaps it into the slide.
import { animate, motion, useMotionValue } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { carouselUrl, largeUrl, thumbUrl, type Layout, type Photo, type View } from "@/lib/api";
import { DEMO } from "@/lib/demo";
import { formatTime, pickCarousel } from "@/lib/groups";
import { saveSlides } from "@/lib/slides";

const SAVE = "uppercase tracking-wider whitespace-nowrap text-paper underline underline-offset-4 hover:opacity-70";

type Props = { dump: string; layout: Layout; sort: View };

export default function Carousel({ dump, layout, sort }: Props) {
  const picked = useMemo(() => pickCarousel(layout, sort), [layout, sort]);
  const [slides, setSlides] = useState<Photo[]>(picked);
  const [i, setI] = useState(0);
  const frame = useRef<HTMLDivElement>(null);
  const x = useMotionValue(0);
  const [w, setW] = useState(420);

  // A new sort picks a new set. New photos from someone else do too, unless you've already swapped
  // slides by hand: then your set stays and only the photo records are refreshed.
  const [edited, setEdited] = useState(false);
  const [last, setLast] = useState({ sort, picked });
  if (picked !== last.picked) {
    setLast({ sort, picked });
    if (edited && sort === last.sort) {
      const now = new Map(layout.photos.map((p) => [p.id, p]));
      setSlides(slides.map((p) => now.get(p.id) ?? p));
    } else {
      setSlides(picked);
      setEdited(false);
      if (sort !== last.sort) setI(0);
      else setI((v) => Math.min(v, picked.length - 1));
    }
  }

  useEffect(() => {
    const el = frame.current!;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const c = animate(x, -i * w, { type: "spring", stiffness: 300, damping: 34 });
    return () => c.stop();
  }, [i, w, x]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "ArrowRight") setI((v) => Math.min(slides.length - 1, v + 1));
      if (e.key === "ArrowLeft") setI((v) => Math.max(0, v - 1));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [slides.length]);

  const [saving, setSaving] = useState(false);
  const save = async () => {
    setSaving(true);
    await saveSlides(dump, slides.map((p) => p.id)).catch(() => {}); // closing the share sheet counts as an error too
    setSaving(false);
  };

  const inSlides = new Set(slides.map((p) => p.id));
  const bench = layout.photos.filter((p) => p.is_best && !inSlides.has(p.id)).sort((a, b) => b.score - a.score).slice(0, 30);
  const cur = slides[i];

  // On a phone held sideways the slide goes beside its controls, or there'd be no height left for it.
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center gap-6 px-6 pb-8 pt-16 sideways:flex-row sideways:py-6 sideways:pl-16">
      <div ref={frame} className="relative aspect-[4/5] w-[min(440px,82vw,calc((100dvh-260px)*0.8))] overflow-hidden bg-line sideways:shrink-0 sideways:w-[calc((100dvh-48px)*0.8)]">
        <motion.div
          className="flex h-full cursor-grab active:cursor-grabbing"
          style={{ x, width: w * slides.length }}
          drag="x"
          dragConstraints={{ left: -w * (slides.length - 1), right: 0 }}
          dragElastic={0.12}
          onDragEnd={(_, info) => {
            const step = info.offset.x < -w / 5 || info.velocity.x < -400 ? 1 : info.offset.x > w / 5 || info.velocity.x > 400 ? -1 : 0;
            const next = Math.max(0, Math.min(slides.length - 1, i + step));
            if (next === i) animate(x, -i * w, { type: "spring", stiffness: 300, damping: 34 });
            setI(next);
          }}
        >
          {slides.map((p) => (
            // eslint-disable-next-line @next/next/no-img-element
            <img key={p.id} src={largeUrl(dump, p.id)} alt="" draggable={false} className="h-full shrink-0 select-none object-cover" style={{ width: w }} />
          ))}
        </motion.div>
        <span className="absolute right-3 top-3 rounded-full bg-black/55 px-2 py-0.5 font-mono text-[11px] text-white">
          {i + 1}/{slides.length}
        </span>
      </div>

      <div className="contents sideways:flex sideways:min-w-0 sideways:flex-col sideways:items-center sideways:gap-5">
        <div className="flex gap-1.5">
          {slides.map((p, k) => (
            <button key={p.id} onClick={() => setI(k)} aria-label={`slide ${k + 1}`}
              className={`h-1.5 rounded-full transition-all ${k === i ? "w-5 bg-paper" : "w-1.5 bg-paper/30"}`} />
          ))}
        </div>

        {cur && (
          <p className="text-center font-mono text-[11px] uppercase tracking-wider text-muted">
            {formatTime(cur.time)} · shot by {cur.uploader} ·{" "}
            {DEMO // no worker to make the files, so the browser does
              ? <button onClick={save} disabled={saving} className={SAVE}>{saving ? "saving…" : "save slides"}</button>
              : <a href={carouselUrl(dump, slides.map((p) => p.id))} className={SAVE}>save slides</a>}
          </p>
        )}

        <div className="w-full max-w-3xl">
          {bench.length > 0 && <p className="mb-2 text-center text-xs text-muted">Tap a photo to swap it into slide {i + 1}</p>}
          <div className="no-scrollbar flex gap-1 overflow-x-auto">
            {bench.map((p) => (
              <button key={p.id} className="h-14 w-14 shrink-0 overflow-hidden opacity-70 transition hover:opacity-100"
                aria-label={`use this photo for slide ${i + 1}`}
                onClick={() => { setEdited(true); setSlides((s) => s.map((q, k) => (k === i ? p : q))); }}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={thumbUrl(dump, p.id)} alt="" className="h-full w-full object-cover" />
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
