declare module "exifr/dist/lite.esm.mjs" {
  export { default } from "exifr";
}

declare module "libheif-js/libheif-wasm/libheif-bundle.mjs" {
  type Image = { get_width(): number; get_height(): number; display(into: ImageData, done: (ok: ImageData | null) => void): void; free(): void };
  export default function load(): Promise<{ HeifDecoder: new () => { decode(file: ArrayBuffer): Image[] } }>;
}
