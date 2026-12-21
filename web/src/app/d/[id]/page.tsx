import { Suspense } from "react";
import DumpView from "@/components/DumpView";

// The dump id comes from the URL at request time, so the client view streams in under Suspense.
export default function DumpPage() {
  return (
    <Suspense fallback={<main className="fixed inset-0 bg-[#0b0b0e]" />}>
      <DumpView />
    </Suspense>
  );
}
