"use client";
// Sectioned grid. Photos keep their identity across re-sorts, so framer-motion's layout animation
// slides each one to its new section instead of the grid snapping.
import { LayoutGroup, motion } from "framer-motion";
import { thumbUrl, type Layout, type Photo, type View } from "@/lib/api";
import { groupPhotos } from "@/lib/groups";

type Props = { dump: string; layout: Layout; sort: View; only: Set<string> | null; onOpen: (p: Photo) => void };

export default function Gallery({ dump, layout, sort, only, onOpen }: Props) {
  // a search keeps only its matches: this page scrolls, so dimming the rest would leave them out of sight
  const groups = groupPhotos(only ? { ...layout, photos: layout.photos.filter((p) => only.has(p.id)) } : layout, sort);
  return (
    <div className="no-scrollbar absolute inset-0 overflow-y-auto px-6 pb-24 pt-20 md:px-12">
      <LayoutGroup>
        {groups.map((g) => (
          <section key={g.key} className="mb-12">
            <motion.header layout="position" className="mb-3 flex items-baseline gap-3 border-b border-line pb-2">
              {g.title && <h2 className="font-serif text-3xl capitalize">{g.title}</h2>}
              <span className="font-mono text-[11px] uppercase tracking-wider text-muted">{g.note}</span>
            </motion.header>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(132px,1fr))] gap-1.5">
              {g.photos.map((p) => (
                <motion.button
                  layout
                  layoutId={p.id}
                  key={p.id}
                  transition={{ type: "spring", stiffness: 260, damping: 30 }}
                  onClick={() => onOpen(p)}
                  className="relative aspect-square overflow-hidden bg-line"
                >
                  {/* eslint-disable-next-line @next/next/no-img-element -- thumbnails come from the worker, not next/image */}
                  <img src={thumbUrl(dump, p.id)} alt="" loading="lazy" className="h-full w-full object-cover transition duration-500 hover:scale-105" />
                  {!p.is_best && <span className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-paper/70" title="near-duplicate" />}
                </motion.button>
              ))}
            </div>
          </section>
        ))}
      </LayoutGroup>
    </div>
  );
}
