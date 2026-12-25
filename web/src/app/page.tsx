"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import DumpView from "@/components/DumpView";
import { api } from "@/lib/api";
import { DEMO } from "@/lib/demo";

export default function Page() {
  return DEMO ? <DumpView /> : <Home />; // the hosted demo opens straight on the photos
}

function Home() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const start = async () => {
    setBusy(true);
    setErr("");
    try {
      const { id } = await api.createDump();
      router.push(`/d/${id}`);
    } catch {
      setErr("Can't reach the worker. Is it running on :8000?");
      setBusy(false);
    }
  };

  return (
    <main className="flex min-h-screen flex-col justify-between bg-ink px-8 py-10 text-paper md:px-16">
      <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-muted">dump. / shared camera rolls</p>
      <div className="max-w-3xl">
        <h1 className="font-serif text-6xl leading-[0.95] md:text-8xl">
          Everyone&apos;s photos from the trip, <em>already sorted.</em>
        </h1>
        <p className="mt-6 max-w-xl text-muted">
          Send one link. Friends drop in their camera rolls, and the dump arranges itself by who&apos;s in each shot, when
          it was taken, what it looks like, and its colors.
        </p>
        <button onClick={start} disabled={busy}
          className="mt-10 bg-paper px-6 py-3 text-ink transition hover:opacity-85 disabled:opacity-50">
          {busy ? "Starting…" : "Start a dump"}
        </button>
        {err && <p className="mt-4 text-sm text-[#e0705f]">{err}</p>}
      </div>
      <p className="text-xs text-muted">Built with CLIP, face clustering, UMAP and three.js.</p>
    </main>
  );
}
