// Saves the carousel from the browser: each photo cropped to a 4:5 slide, the same crop the page shows.
import { zipSync } from "fflate";
import { largeUrl } from "./api";
import { fileOf, MINE } from "./local";

const W = 1080, H = 1350; // px, what Instagram asks for

async function slide(dump: string, id: string): Promise<Blob> {
  const copy = async () => createImageBitmap(await (await fetch(largeUrl(dump, id))).blob());
  const own = dump === MINE ? fileOf(id) : undefined; // the visitor's original is sharper than the copy on screen
  const img = own ? await createImageBitmap(own).catch(copy) : await copy(); // not every browser opens every original (HEIC)
  const canvas = document.createElement("canvas"), k = Math.max(W / img.width, H / img.height);
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#fff"; // see-through PNGs lie on white
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, (W - img.width * k) / 2, (H - img.height * k) / 2, img.width * k, img.height * k);
  img.close();
  return new Promise((done, fail) => canvas.toBlob((b) => (b ? done(b) : fail(new Error("no slide"))), "image/jpeg", 0.92));
}

/** On a phone, open the share sheet, where the slides can go straight to Photos or Instagram. Elsewhere, download a zip. */
export async function saveSlides(dump: string, ids: string[]): Promise<void> {
  const files: File[] = [];
  for (const id of ids) // one at a time: ten full-size photos open at once is a lot for a phone
    files.push(new File([await slide(dump, id)], `dump-${String(files.length + 1).padStart(2, "0")}.jpg`, { type: "image/jpeg" }));
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files })) return navigator.share({ files });
  const parts = await Promise.all(files.map(async (f) => [f.name, new Uint8Array(await f.arrayBuffer())] as const));
  const url = URL.createObjectURL(new Blob([zipSync(Object.fromEntries(parts), { level: 0 }) as Uint8Array<ArrayBuffer>], { type: "application/zip" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "dump-carousel.zip";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000); // some browsers read it only after the click returns
}
