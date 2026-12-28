// A polling session belongs to one dump at a time. Focus events and manual
// refreshes can overlap a poll; only the newest request may publish results.
type Readers<S, L> = {
  status: (id: string) => Promise<S>;
  layout: (id: string) => Promise<L>;
};

type Updates<S, L> = {
  status: (value: S) => void;
  layout: (value: L) => void;
  ok: () => void;
  error: (error: unknown) => void;
};

export function createDumpRefresher<S extends { version: number }, L>() {
  let active: string | null = null;
  let sequence = 0;
  let version = -1;

  return {
    activate(id: string) {
      active = id;
      sequence++;
      version = -1;
    },
    invalidate() {
      active = null;
      sequence++;
    },
    async refresh(id: string, readers: Readers<S, L>, updates: Updates<S, L>): Promise<void> {
      if (active !== id) return;
      const ticket = ++sequence;
      const current = () => active === id && ticket === sequence;
      try {
        const status = await readers.status(id);
        if (!current()) return;
        updates.status(status);
        if (status.version > 0 && status.version !== version) {
          const layout = await readers.layout(id);
          if (!current()) return;
          version = status.version; // record a version only after its layout arrives
          updates.layout(layout);
        }
        updates.ok();
      } catch (error) {
        if (current()) updates.error(error);
      }
    },
  };
}
