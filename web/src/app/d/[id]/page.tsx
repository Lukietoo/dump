import { Suspense } from "react";
import DumpView from "@/components/DumpView";

// A static build has to know its pages ahead of time. With a server, any other id still works.
export const generateStaticParams = () => [{ id: "demo" }];

// The dump id comes from the URL at request time, so the client view streams in under Suspense.
export default function DumpPage() {
  return (
    <Suspense fallback={<main className="fixed inset-0 bg-ink" />}>
      <DumpView />
    </Suspense>
  );
}
