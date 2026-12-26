// What the feature worker finds in one photo, before it is compared with the rest of the dump.
export type FaceIn = { box: [number, number, number, number]; score: number; vec: Float32Array };
export type Swatch = { hex: string; rgb: [number, number, number]; share: number };
export type PhotoIn = {
  id: string;
  file: string;
  uploader: string;
  time: string; // local time, "2026-07-17T18:28:35"
  width: number;
  height: number;
  colors: Swatch[];
  signature: [number, number, number];
  sharpness: number;
  faces: FaceIn[];
  vec: Float32Array; // CLIP, unit length
};
export type XY = [number, number];
/** One view: where each photo goes, where each group's label goes, and the size of one photo's cell. */
export type Placed<K = number> = { pos: XY[]; tops: Map<K, XY>; cell: number };
