"use client";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { api } from "@/lib/api";

export default function Home() {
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
    <main className="grid min-h-screen place-items-center bg-[#0b0b0e] px-6 text-white">
      <div className="max-w-xl text-center">
        <h1 className="text-6xl font-semibold tracking-tight">dump<span className="text-[#ff5d73]">.</span></h1>
        <p className="mt-4 text-lg text-white/60">
          One link for the whole trip. Everyone drops in their camera roll, and the photos sort themselves by who is in
          them, when they were taken, what they look like and their colors.
        </p>
        <button onClick={start} disabled={busy}
          className="mt-8 rounded-full bg-white px-6 py-3 font-medium text-black disabled:opacity-50">
          {busy ? "Creating…" : "Start a dump"}
        </button>
        {err && <p className="mt-4 text-sm text-[#ff5d73]">{err}</p>}
      </div>
    </main>
  );
}
