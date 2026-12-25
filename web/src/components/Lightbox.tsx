"use client";
import { AnimatePresence, motion } from "framer-motion";
import { useEffect } from "react";
import { largeUrl, type Layout, type Photo } from "@/lib/api";
import { formatDate } from "@/lib/groups";

type Props = { dump: string; layout: Layout; photo: Photo | null; onClose: () => void; onStep: (dir: 1 | -1) => void };

export default function Lightbox({ dump, layout, photo, onClose, onStep }: Props) {
  useEffect(() => {
    if (!photo) return;
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "ArrowRight") onStep(1);
      if (e.key === "ArrowLeft") onStep(-1);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [photo, onClose, onStep]);

  const people = photo
    ? [...new Set(photo.faces.map((f) => f.person).filter((x) => x >= 0))].map((id) => layout.people.find((p) => p.id === id)?.name)
    : [];
  const moment = photo ? layout.moments.find((m) => m.id === photo.moment) : null;

  return (
    <AnimatePresence>
      {photo && (
        <motion.div key="lb" className="fixed inset-0 z-40 flex items-center justify-center bg-ink/92 p-6 backdrop-blur-sm"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
          <motion.figure layoutId={photo.id} className="flex max-h-full max-w-5xl flex-col gap-3" onClick={(e) => e.stopPropagation()}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={largeUrl(dump, photo.id)} alt="" className="max-h-[78dvh] w-auto object-contain" />
            <figcaption className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              <span>{formatDate(photo.time)}</span>
              {moment?.name && <span>{moment.name}</span>}
              <span>shot by {photo.uploader}</span>
              {people.length > 0 && <span>{people.join(", ")}</span>}
              <span className="flex gap-1">
                {photo.colors.slice(0, 5).map((c) => (
                  <i key={c.hex} className="inline-block h-3 w-3" style={{ background: c.hex }} title={c.hex} />
                ))}
              </span>
            </figcaption>
          </motion.figure>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
