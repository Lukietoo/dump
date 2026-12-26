// What the page and its workers say to each other.
import type { PhotoIn } from "./types.ts";

export type Job =
  | { kind: "look"; job: number; file: File; uploader: string }
  | { kind: "text"; job: number; text: string };

export type Answer =
  | { kind: "photo"; job: number; photo: PhotoIn; thumb: Blob; large: Blob }
  | { kind: "vector"; job: number; vec: Float32Array }
  | { kind: "error"; job: number; message: string; models: boolean }; // models: the models didn't load, so no other photo will work either
