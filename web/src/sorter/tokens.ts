// CLIP's tokenizer: text to the numbers its text model reads. Byte-pair encoding, English only, like the model.

const LENGTH = 77, START = 49406, END = 49407;

/** Bytes to printable characters, the way GPT-2 and CLIP write them in their merge lists. */
function byteNames(): string[] {
  const plain = [...range(33, 126), ...range(161, 172), ...range(174, 255)];
  const names = new Array<string>(256);
  plain.forEach((b) => { names[b] = String.fromCharCode(b); });
  let extra = 0;
  for (let b = 0; b < 256; b++) names[b] ??= String.fromCharCode(256 + extra++);
  return names;
}
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

export function tokenizer(merges: string): (text: string) => BigInt64Array {
  const names = byteNames(), pairs = merges.trim().split("\n");
  // the vocabulary's order: single bytes (printable first), the same ending a word, then each merge
  const singles = [...range(33, 126), ...range(161, 172), ...range(174, 255), ...range(0, 32), ...range(127, 160), 173].map((b) => names[b]);
  const vocab = new Map<string, number>();
  for (const s of [...singles, ...singles.map((s) => `${s}</w>`), ...pairs.map((p) => p.replace(" ", ""))]) vocab.set(s, vocab.size);
  const rank = new Map(pairs.map((p, i) => [p, i]));

  const word = (w: string): number[] => {
    let parts = [...new TextEncoder().encode(w)].map((b) => names[b]);
    parts[parts.length - 1] += "</w>";
    while (parts.length > 1) {
      let best = Infinity;
      for (let i = 1; i < parts.length; i++) best = Math.min(best, rank.get(`${parts[i - 1]} ${parts[i]}`) ?? Infinity);
      if (best === Infinity) break;
      const next: string[] = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && rank.get(`${parts[i]} ${parts[i + 1]}`) === best) next.push(parts[i] + parts[++i]);
        else next.push(parts[i]);
      }
      parts = next;
    }
    return parts.flatMap((p) => vocab.get(p) ?? []);
  };

  return (text) => {
    const words = text.normalize("NFC").toLowerCase().match(/'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu) ?? [];
    const ids = [START, ...words.flatMap(word).slice(0, LENGTH - 2), END];
    return BigInt64Array.from({ length: LENGTH }, (_, i) => BigInt(ids[i] ?? END));
  };
}
