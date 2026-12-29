// A response is meaningful only for the dump and trimmed query that produced it.
// Null hits means the server could not answer; an empty set is a valid zero-match answer.
export type SearchResult = { dump: string; query: string; hits: Set<string> | null };

export function searchView(dump: string, query: string, result: SearchResult | null) {
  const q = query.trim();
  const current = q && result?.dump === dump && result.query === q ? result : null;
  return {
    shown: current?.hits ?? null,
    looking: Boolean(q && !current),
    noAnswer: Boolean(current && current.hits === null),
  };
}
