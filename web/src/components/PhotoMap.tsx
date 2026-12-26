"use client";
// The map: every photo is one instance of a single instanced quad, textured from a shared atlas.
// Switching views never touches the DOM: we hand the GPU a "from" and "to" position per photo and
// the vertex shader tweens them, staggered, so 500 photos move at 60 fps.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { largeUrl, thumbUrl, type Layout, type MosaicPlan, type Photo, type View } from "@/lib/api";

const ATLAS = 4096;
const SLOT = 128; // px per thumbnail in the atlas -> 32 x 32 = 1024 photos
const GRID = ATLAS / SLOT;
const PAPER = "#ece9e3"; // an empty slot
const DURATION = 1.6; // seconds per transition
const PILE_HOLD = 0.5; // seconds the opening pile sits still before it sorts itself
const PILE_WAIT = 4000; // ms to wait for slow thumbnails before sorting anyway
const HALF = 1.15; // world units from the middle of the stage to its top edge
// layouts are in [-1, 1]; leave a margin around them
const FIT_X = 0.95, FIT_Y = 0.86;
const TALL_BELOW = 0.95; // stages narrower than this (width / height) get the worker's tall arrangement
const TALL_MARGIN = { side: 12, top: 68, bottom: 24 }; // px: a phone has no room to spare, only the toggle's corner stays clear
const MAX_TILE = 0.32; // world units (the window is 2.3 tall), so a five-photo dump isn't five posters
const UPLOADER_COLORS = ["#ff5d73", "#3ec7ff", "#ffd23f", "#7cff6b", "#c77dff", "#ff9f1c"];

/** "#rrggbb" -> 0..1 values as written. THREE.Color would convert to linear light, but this shader
 *  mixes and outputs plain sRGB, so that made every tint too dark. */
const rgb = (hex: string): [number, number, number] => {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
};

const opened = new Set<string>(); // dumps whose pile has played: coming back from another view skips it

const pileTile = (n: number, aspect: number) => Math.min(0.5, Math.sqrt((7 * aspect) / n));

/** Where photo i of n lies in the opening pile: spread evenly over the stage (R2 sequence), slightly askew. */
const pileSpot = (i: number, n: number, aspect: number): [number, number, number] => [
  (((0.5 + i * 0.754877666) % 1) * 2 - 1) * Math.min(aspect * 0.93, aspect * HALF - pileTile(n, aspect) * 0.65), // on the screen, even on a phone
  (((0.5 + i * 0.569840291) % 1) * 2 - 1) * 0.93,
  (((i * 0.618033989) % 1) - 0.5) * 0.9,
];

const vert = /* glsl */ `
  attribute vec2 aFrom; attribute vec2 aTo; attribute float aSlot; attribute float aDelay;
  attribute float aHi; attribute vec3 aTint; attribute float aTilt;
  uniform float uT; uniform float uSize; uniform float uSizeFrom; uniform float uGrid; uniform float uSpread;
  uniform float uTintAmt; uniform float uTintFrom; uniform float uEdge;
  varying vec2 vUv; varying vec2 vTile; varying float vHi; varying vec3 vTint; varying float vAmt; varying float vEdge;
  float ease(float t) { return t < 0.5 ? 4.0*t*t*t : 1.0 - pow(-2.0*t + 2.0, 3.0) / 2.0; }
  void main() {
    float t = ease(clamp((uT - aDelay * uSpread) / (1.0 - uSpread), 0.0, 1.0));
    vec2 p = mix(aFrom, aTo, t);
    float lift = 1.0 + 0.6 * sin(3.14159 * t);          // tiles swell mid-flight
    float a = aTilt * (1.0 - t);
    vec2 corner = mat2(cos(a), sin(a), -sin(a), cos(a)) * position.xy;
    vec3 world = vec3(p + corner * mix(uSizeFrom, uSize, t) * lift, t * 0.001 + aHi * 0.01);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 1.0);
    float col = mod(aSlot, uGrid), row = floor(aSlot / uGrid);
    vUv = (vec2(col, uGrid - 1.0 - row) + uv) / uGrid;
    vTile = uv; vEdge = uEdge * (1.0 - t);
    vHi = aHi; vTint = aTint; vAmt = mix(uTintFrom, uTintAmt, t);
  }`;

const frag = /* glsl */ `
  uniform sampler2D uAtlas; uniform float uDim; uniform float uAlpha;
  varying vec2 vUv; varying vec2 vTile; varying float vHi; varying vec3 vTint; varying float vAmt; varying float vEdge;
  void main() {
    vec4 c = texture2D(uAtlas, vUv);
    vec3 rgb = mix(c.rgb, c.rgb * 0.45 + vTint * 0.6, vAmt);
    vec2 in2 = min(vTile, 1.0 - vTile);
    if (min(in2.x, in2.y) < vEdge) rgb = vec3(1.0);     // a print's white border, while it lies in the pile
    float a = uAlpha * (uDim > 0.5 ? mix(0.12, 1.0, vHi) : 1.0);
    gl_FragColor = vec4(rgb, a);
  }`;

type Props = {
  dump: string;
  layout: Layout | null;
  view: View | "mosaic";
  highlight: Set<string> | null;
  mosaic: MosaicPlan | null;
  onPick?: (id: string) => void;
  onName?: (person: number, name: string) => void;
};

/** The part of the stage photos may fill, in world units: half its width, half its height, and its middle. */
function stageFit(aspect: number, height: number) {
  if (aspect >= TALL_BELOW) return { x: aspect * FIT_X, y: FIT_Y, middle: 0 };
  const px = (2 * HALF) / height;
  const { side, top, bottom } = TALL_MARGIN;
  return { x: aspect * HALF - side * px, y: HALF - ((top + bottom) / 2) * px, middle: ((bottom - top) / 2) * px };
}

type Mesh = THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
// where a label hangs from its point: over the middle of an island, left of a row, or over a row's left end
type Anchor = "top" | "left" | "row";
const SHIFT: Record<Anchor, string> = {
  top: "translate(-50%, calc(-100% - 5px))",
  left: "translate(calc(-100% - 14px), -50%)",
  row: "translate(0, calc(-100% - 2px))",
};
type Label = { el: HTMLDivElement; x: number; y: number; anchor: Anchor };

function makeMesh(count: number, atlas: THREE.Texture): Mesh {
  const base = new THREE.PlaneGeometry(1, 1);
  const geo = new THREE.InstancedBufferGeometry().copy(base as unknown as THREE.InstancedBufferGeometry);
  const attr = (name: string, size: number) =>
    geo.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(count * size), size));
  attr("aFrom", 2); attr("aTo", 2); attr("aSlot", 1); attr("aDelay", 1); attr("aHi", 1); attr("aTint", 3); attr("aTilt", 1);
  geo.instanceCount = count;
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    transparent: true,
    depthWrite: false,
    uniforms: {
      uAtlas: { value: atlas }, uT: { value: 1 }, uSize: { value: 0.05 }, uSizeFrom: { value: 0.05 }, uGrid: { value: GRID },
      uSpread: { value: 0.35 }, uDim: { value: 0 }, uTintAmt: { value: 0 }, uTintFrom: { value: 0 }, uEdge: { value: 0 }, uAlpha: { value: 1 },
    },
  });
  const mesh = new THREE.Mesh(geo, mat) as Mesh;
  mesh.frustumCulled = false;
  return mesh;
}

type Stage = { scene: THREE.Scene; photos: Mesh | null; tiles: Mesh | null; folding: boolean; plan: MosaicPlan | null };

/** Take the mosaic's tiles off the stage and, if they were folding back, put the photos there instead. */
function dropTiles(st: Stage) {
  if (st.tiles) {
    st.scene.remove(st.tiles);
    st.tiles.geometry.dispose();
    st.tiles.material.dispose();
    st.tiles = null;
  }
  if (st.folding && st.photos) st.photos.material.uniforms.uAlpha.value = 1;
  st.folding = false;
  st.plan = null;
}

/** Top-centre of the island made of the photos that match: where its label goes. */
function islandTop(photos: Photo[], match: (p: Photo) => boolean, at: (p: Photo) => [number, number]): [number, number] | null {
  const pts = photos.filter(match).map(at);
  if (!pts.length) return null;
  const xs = pts.map((q) => q[0]);
  return [(Math.min(...xs) + Math.max(...xs)) / 2, Math.max(...pts.map((q) => q[1]))];
}

/** Swap a person's label for a text box; Enter or clicking away saves, Escape puts the label back. */
function editName(label: HTMLElement, current: string, save: (name: string) => void) {
  const input = document.createElement("input");
  input.value = current;
  input.placeholder = "Who is this?";
  input.maxLength = 24;
  input.setAttribute("aria-label", "Name this person");
  input.className = "pointer-events-auto w-36 border-b border-paper/50 bg-ink/90 font-serif text-lg italic outline-none placeholder:text-muted";
  let done = false;
  const finish = (keep: boolean) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (keep && name && name !== current) label.textContent = name; // show it now, the saved layout follows
    if (input.isConnected) input.replaceWith(label);
    if (keep && name !== current) save(name);
  };
  input.onkeydown = (e) => {
    if (e.key === "Enter") finish(true);
    if (e.key === "Escape") finish(false);
  };
  input.onblur = () => finish(input.isConnected); // not when a re-sort removed the box mid-typing
  label.replaceWith(input);
  input.focus();
  input.select();
}

/** A round crop of one face, cut from the display copy with CSS so no extra image is made. */
function faceChip(dump: string, photo: Photo, box: number[], px: number): HTMLDivElement {
  const [x, y, w, h] = box;
  const side = Math.max(w, h) * 1.5; // a little room around the face
  const k = px / side;
  const chip = document.createElement("div");
  chip.className = "shrink-0 rounded-full ring-2 ring-white shadow-sm";
  Object.assign(chip.style, {
    width: `${px}px`, height: `${px}px`,
    backgroundImage: `url("${largeUrl(dump, photo.id)}")`,
    backgroundSize: `${photo.width * k}px ${photo.height * k}px`,
    backgroundPosition: `${-(x + w / 2) * k + px / 2}px ${-(y + h / 2) * k + px / 2}px`,
  });
  return chip;
}

export default function PhotoMap({ dump, layout, view, highlight, mosaic, onPick, onName }: Props) {
  const pickRef = useRef(onPick), nameRef = useRef(onName);
  useEffect(() => {
    pickRef.current = onPick;
    nameRef.current = onName;
  }, [onPick, onName]);
  const [aspect, setAspect] = useState(0); // of the stage once it settles; layouts are fitted to it
  const host = useRef<HTMLDivElement>(null);
  const labelHost = useRef<HTMLDivElement>(null);
  const labels = useRef<Label[]>([]);
  const s = useRef<{
    renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.OrthographicCamera;
    atlas: THREE.CanvasTexture; ctx: CanvasRenderingContext2D; slots: Map<string, number>;
    photos: Mesh | null; tiles: Mesh | null; order: string[]; current: Map<string, [number, number]>;
    clock: THREE.Clock; tStart: number; piled: boolean; waiting: boolean; loading: number; folding: boolean; plan: MosaicPlan | null; aspect: number; zoom: number; pan: [number, number]; home: () => void;
  } | null>(null);

  // --- one-time setup ---------------------------------------------------------------------
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = ATLAS;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = PAPER;
    ctx.fillRect(0, 0, ATLAS, ATLAS);
    const atlas = new THREE.CanvasTexture(canvas);
    // The shader writes texels straight to the screen, so keep them as the sRGB bytes they are:
    // tagging the atlas sRGB would linearize on sample and every photo would render too dark.
    atlas.colorSpace = THREE.NoColorSpace;
    atlas.anisotropy = 4;
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -10, 10);
    const st = {
      renderer, scene, camera, atlas, ctx, slots: new Map<string, number>(), photos: null as Mesh | null, tiles: null as Mesh | null,
      order: [] as string[], current: new Map<string, [number, number]>(), clock: new THREE.Clock(),
      tStart: Infinity, piled: true, waiting: false, loading: 0, folding: false, plan: null as MosaicPlan | null, aspect: 1, zoom: 1, pan: [0, 0] as [number, number],
      home: () => { st.zoom = 1; st.pan = [0, 0]; applyCamera(); },
    };
    s.current = st;

    let settle: ReturnType<typeof setTimeout> | undefined;
    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h);
      st.aspect = w / h;
      applyCamera();
      clearTimeout(settle); // the panel slides for half a second: refit once at the end, not every frame
      settle = setTimeout(() => setAspect(w / h), 120);
    };
    const applyCamera = () => {
      const half = HALF / st.zoom;
      camera.left = -half * st.aspect + st.pan[0]; camera.right = half * st.aspect + st.pan[0];
      camera.top = half + st.pan[1]; camera.bottom = -half + st.pan[1];
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    // drag to pan, wheel or pinch to zoom around the pointer
    const pointers = new Map<number, [number, number]>();
    let downAt: [number, number] | null = null;
    let tapped: string | null = null; // pointer type of a press that just ended without dragging
    const zoomAt = (k: number, cx: number, cy: number) => {
      const r = el.getBoundingClientRect();
      const nx = ((cx - r.left) / r.width) * 2 - 1, ny = 1 - ((cy - r.top) / r.height) * 2;
      const before = HALF / st.zoom;
      st.zoom = Math.min(12, Math.max(0.5, st.zoom * k));
      const d = before - HALF / st.zoom;
      st.pan = [st.pan[0] + nx * st.aspect * d, st.pan[1] + ny * d];
      applyCamera();
    };
    const down = (e: PointerEvent) => {
      if (e.button !== 0) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      downAt = pointers.size === 1 ? [e.clientX, e.clientY] : null; // a second finger means zoom, not a tap
    };
    const move = (e: PointerEvent) => {
      const was = pointers.get(e.pointerId);
      if (!was) return;
      const now: [number, number] = [e.clientX, e.clientY];
      const other = [...pointers].find(([k]) => k !== e.pointerId)?.[1];
      if (other) {
        const d0 = Math.hypot(was[0] - other[0], was[1] - other[1]), d1 = Math.hypot(now[0] - other[0], now[1] - other[1]);
        if (d0 > 0 && d1 > 0) zoomAt(d1 / d0, (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
      }
      const k = (2 * HALF) / st.zoom / el.clientHeight / pointers.size;
      st.pan = [st.pan[0] - (now[0] - was[0]) * k, st.pan[1] + (now[1] - was[1]) * k];
      pointers.set(e.pointerId, now);
      applyCamera();
    };
    const cancel = (e: PointerEvent) => {
      pointers.delete(e.pointerId);
      downAt = null;
    };
    const up = (e: PointerEvent) => {
      const from = pointers.delete(e.pointerId) ? downAt : null;
      downAt = null;
      const slack = e.pointerType === "touch" ? 10 : 4; // px: fingers wobble
      tapped = from && Math.hypot(e.clientX - from[0], e.clientY - from[1]) <= slack ? e.pointerType : null;
    };
    // Open the photo on click, not on pointerup: a finger's click arrives after its pointerup, so it
    // would land on the photo that had just opened and close it again.
    const click = (e: MouseEvent) => {
      if (!tapped || !st.photos || !pickRef.current) return;
      const finger = tapped === "touch";
      tapped = null;
      if ((st.photos.material.uniforms.uAlpha.value as number) < 0.5) return;
      const r = el.getBoundingClientRect();
      const v = new THREE.Vector3(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1, 0).unproject(camera);
      const to = st.photos.geometry.getAttribute("aTo");
      const reach = finger ? (16 * 2 * HALF) / st.zoom / r.height : 0; // 16 px, as a finger is wider than a small photo
      const half = Math.max((st.photos.material.uniforms.uSize.value as number) * 0.55, reach);
      let best = -1, bestD = Infinity;
      for (let i = 0; i < st.order.length; i++) {
        const dx = Math.abs(to.getX(i) - v.x), dy = Math.abs(to.getY(i) - v.y);
        if (dx < half && dy < half && dx + dy < bestD) { best = i; bestD = dx + dy; }
      }
      if (best >= 0) pickRef.current(st.order[best]);
    };
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY);
    };
    el.addEventListener("pointerdown", down);
    el.addEventListener("click", click);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", cancel);
    el.addEventListener("wheel", wheel, { passive: false });

    let raf = 0;
    const loop = () => {
      const t = Math.min(1, Math.max(0, (st.clock.getElapsedTime() - st.tStart) / DURATION));
      if (t > 0) st.piled = false; // from here on photos move from where they are
      if (st.photos) st.photos.material.uniforms.uT.value = t;
      if (st.tiles) st.tiles.material.uniforms.uT.value = st.folding ? 1 - t : t;
      if (st.folding && t === 1) dropTiles(st); // every tile is back on its photo: show the photos again
      renderer.render(scene, camera);
      // keep island labels pinned to their world position through pan/zoom
      const w = el.clientWidth, h = el.clientHeight, v = new THREE.Vector3();
      for (const l of labels.current) {
        v.set(l.x, l.y, 0).project(camera);
        let x = ((v.x + 1) / 2) * w;
        if (l.anchor === "top" && x > 0 && x < w) { // a label wider than its island mustn't run off the screen
          const room = l.el.offsetWidth / 2 + 6;
          x = Math.max(room, Math.min(w - room, x));
        }
        l.el.style.transform = `translate(${x}px, ${((1 - v.y) / 2) * h}px) ${SHIFT[l.anchor]}`;
        l.el.style.opacity = String(Math.max(0, (t - 0.6) / 0.4));
      }
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", cancel);
      el.removeEventListener("pointerdown", down);
      el.removeEventListener("click", click);
      el.removeEventListener("wheel", wheel);
      clearTimeout(settle);
      for (const m of [st.photos, st.tiles]) {
        m?.geometry.dispose();
        m?.material.dispose();
      }
      atlas.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      s.current = null;
    };
  }, []);

  // --- photos: (re)build when the layout changes, retarget when the view changes ------------
  useEffect(() => {
    const st = s.current;
    if (!st || !layout || !aspect) return;
    const photos = layout.photos;
    const n = photos.length;

    st.waiting = !!layout.waiting;
    // the first photos lie in a pile until their thumbnails are in, then sort themselves
    const sortPile = () => {
      if (st.waiting || !st.piled || st.tStart !== Infinity) return;
      st.tStart = st.clock.getElapsedTime() + PILE_HOLD;
      opened.add(dump);
    };
    // load any thumbnails we haven't drawn into the atlas yet
    photos.forEach((p) => {
      if (st.slots.has(p.id) || st.slots.size >= GRID * GRID) return;
      const slot = st.slots.size, x = (slot % GRID) * SLOT, y = Math.floor(slot / GRID) * SLOT;
      st.slots.set(p.id, slot);
      st.ctx.fillStyle = p.colors[0]?.hex ?? PAPER; // until it's here, a card in the photo's main color
      st.ctx.fillRect(x, y, SLOT, SLOT);
      st.atlas.needsUpdate = true;
      const img = new Image();
      img.crossOrigin = "anonymous";
      st.loading++;
      const settled = () => { if (--st.loading === 0) sortPile(); };
      img.onerror = settled;
      img.onload = () => {
        st.ctx.drawImage(img, x, y, SLOT, SLOT);
        st.atlas.needsUpdate = true;
        settled();
      };
      img.src = thumbUrl(dump, p.id);
    });

    // current on-screen position of each photo (where its tween is right now)
    const t = Math.min(1, Math.max(0, (st.clock.getElapsedTime() - st.tStart) / DURATION));
    const nowPos = new Map<string, [number, number]>(), nowTilt = new Map<string, number>();
    if (!st.photos && opened.has(dump)) st.piled = false;
    const pile = st.piled, back = !st.photos && !pile; // back: reopened, so everything is simply in place
    if (st.photos) {
      const g = st.photos.geometry, from = g.getAttribute("aFrom"), to = g.getAttribute("aTo"), dl = g.getAttribute("aDelay"), tilt = g.getAttribute("aTilt");
      st.order.forEach((id, i) => {
        const spread = 0.35, raw = Math.min(1, Math.max(0, (t - dl.getX(i) * spread) / (1 - spread)));
        const e = raw < 0.5 ? 4 * raw ** 3 : 1 - (-2 * raw + 2) ** 3 / 2;
        nowPos.set(id, [from.getX(i) + (to.getX(i) - from.getX(i)) * e, from.getY(i) + (to.getY(i) - from.getY(i)) * e]);
        nowTilt.set(id, tilt.getX(i) * (1 - e));
      });
    }

    const was = st.photos?.material.uniforms; // size and tint tween too, from what's on screen
    const e = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
    const now = (from: string, to: string) => (was ? was[from].value + (was[to].value - was[from].value) * e : 0);
    const sizeNow = now("uSizeFrom", "uSize"), tintNow = now("uTintFrom", "uTintAmt");
    if (!st.photos || st.order.length !== n || st.order.some((id, i) => id !== photos[i].id)) {
      if (st.photos) { st.scene.remove(st.photos); st.photos.geometry.dispose(); st.photos.material.dispose(); }
      st.photos = makeMesh(n, st.atlas);
      st.scene.add(st.photos);
      st.order = photos.map((p) => p.id);
    }
    const mesh = st.photos;
    const g = mesh.geometry;
    const key: View = view === "mosaic" ? "similarity" : view;
    const uploaders = layout.uploaders.map((u) => u.name);
    // One scale for both axes, so grids stay square and islands stay round: as big as fits, up to MAX_TILE.
    const tall = aspect < TALL_BELOW && !!layout.cells_tall;
    const at = (p: Photo) => (tall && p.pos_tall ? p.pos_tall : p.pos)[key];
    const unit = (tall ? layout.cells_tall! : layout.cells)[key];
    const box = labelHost.current!;
    const fit = stageFit(aspect, box.clientHeight);
    const edge = aspect < TALL_BELOW ? unit / 2 : 0; // the tight phone margins are measured from the photos' edges
    const maxX = Math.max(1e-3, ...photos.map((p) => Math.abs(at(p)[0]))) + edge;
    const maxY = Math.max(1e-3, ...photos.map((p) => Math.abs(at(p)[1]))) + edge;
    const scale = Math.min(fit.x / maxX, fit.y / maxY, MAX_TILE / unit);
    const world = photos.map((p) => [at(p)[0] * scale, at(p)[1] * scale + fit.middle] as [number, number]);
    let moved = false; // a rename or a refresh that leaves every photo in place shouldn't replay the move
    photos.forEach((p, i) => {
      const to = world[i];
      const spot = pileSpot(i, n, aspect);
      const from = pile ? nowPos.get(p.id) ?? spot : back ? to : nowPos.get(p.id) ?? [0, 0]; // photos added later burst out of the middle
      g.getAttribute("aTilt").setX(i, nowTilt.get(p.id) ?? (pile ? spot[2] : 0));
      moved ||= (!back && !nowPos.has(p.id)) || Math.hypot(to[0] - from[0], to[1] - from[1]) > 1e-3;
      g.getAttribute("aFrom").setXY(i, from[0], from[1]);
      g.getAttribute("aTo").setXY(i, to[0], to[1]);
      g.getAttribute("aSlot").setX(i, st.slots.get(p.id) ?? 0);
      // stagger along the destination so motion reads as a sweep
      g.getAttribute("aDelay").setX(i, (at(p)[0] + 1) / 2 * 0.7 + Math.random() * 0.3);
      g.getAttribute("aTint").setXYZ(i, ...rgb(UPLOADER_COLORS[Math.max(0, uploaders.indexOf(p.uploader)) % UPLOADER_COLORS.length]));
    });
    for (const a of ["aFrom", "aTo", "aSlot", "aDelay", "aTint", "aTilt"]) g.getAttribute(a).needsUpdate = true;
    const u = mesh.material.uniforms;
    u.uSize.value = 0.94 * unit * scale;
    u.uSizeFrom.value = pile ? pileTile(n, aspect) : sizeNow || u.uSize.value;
    u.uTintAmt.value = view === "uploader" ? 0.55 : 0;
    u.uTintFrom.value = tintNow;
    u.uEdge.value = pile ? 0.035 : 0;
    u.uAlpha.value = view === "mosaic" ? 0.0 : 1;
    let late: ReturnType<typeof setTimeout> | undefined;
    if (pile) {
      if (!st.loading) sortPile();
      else late = setTimeout(sortPile, PILE_WAIT);
    } else if (back) st.tStart = -Infinity;
    else if (moved) st.tStart = st.clock.getElapsedTime();

    // island labels (people / uploader), drawn as DOM so the text stays crisp
    box.replaceChildren();
    const small = box.clientWidth < 640 || box.clientHeight < 480;
    const when = (iso: string) => new Date(iso).toLocaleString("en-US", { weekday: "short", hour: "numeric", minute: "2-digit" });
    const byId = new Map(photos.map((p) => [p.id, p]));
    const above = (match: (p: Photo) => boolean) => {
      const c = islandTop(photos, match, at);
      return c && ([c[0], c[1] + unit / 2] as [number, number]);
    };
    type Item = { text: string; c: [number, number] | null; person?: Layout["people"][number] };
    const items: Item[] =
      view === "people"
        ? [
            ...layout.people.map((p) => ({ text: p.name, c: above((q) => q.person === p.id), person: p })),
            { text: "not sure who", c: above((q) => q.person < 0 && q.faces.length > 0) },
            { text: "no faces", c: above((q) => q.person < 0 && !q.faces.length) },
          ]
        : view === "uploader"
          ? layout.uploaders.map((u) => ({ text: u.name, c: above((q) => q.uploader === u.name) }))
          : view === "similarity"
            ? layout.regions.map((r) => ({ text: r.name ?? "", c: (tall && r.center_tall) || r.center }))
            : view === "time"
              ? layout.moments.map((m) => ({ text: m.name ? `${m.name}, ${when(m.start)}` : when(m.start), c: (tall && m.center_tall) || m.center }))
              : [];
    const anchor: Anchor = view !== "time" ? "top" : tall ? "row" : "left";
    // time labels are placed from the middle of the row's first photo, the others from their island's top edge
    const nudge = { top: [0, 0], left: [-unit / 2, 0], row: [-unit / 2, unit / 2] }[anchor];
    labels.current = items.flatMap(({ text, c, person }) => {
      if (!c) return [];
      const el = document.createElement("div");
      el.className = `absolute left-0 top-0 flex items-center whitespace-nowrap font-serif italic text-paper [text-shadow:0_0_6px_#fbfaf7,0_0_12px_#fbfaf7] ${small ? "gap-1 text-xs" : "gap-2 text-lg"}`;
      const cover = person && byId.get(person.cover_photo);
      if (cover) el.appendChild(faceChip(dump, cover, person.cover_box, small ? 20 : 34));
      const label = document.createElement(person ? "button" : "span");
      label.textContent = text; // user-provided names: textContent, never innerHTML
      if (person) {
        label.className = "pointer-events-auto -m-2 cursor-text p-2 decoration-muted decoration-dotted underline-offset-4 hover:underline";
        label.title = "Click to name";
        label.onclick = () => editName(label, person.named ? person.name : "", (name) => nameRef.current?.(person.id, name));
      }
      el.appendChild(label);
      box.appendChild(el);
      return [{ el, anchor, x: (c[0] + nudge[0]) * scale, y: (c[1] + nudge[1]) * scale + fit.middle }];
    });
    return () => clearTimeout(late);
  }, [dump, layout, view, aspect]);

  // a new view starts from the whole picture, not from wherever the last one was panned to
  useEffect(() => s.current?.home(), [view]);

  // search: fade everything that doesn't match, without moving anything
  useEffect(() => {
    const st = s.current;
    if (!st?.photos || !layout) return;
    const hi = st.photos.geometry.getAttribute("aHi");
    st.order.forEach((id, i) => hi.setX(i, !highlight || highlight.has(id) ? 1 : 0));
    hi.needsUpdate = true;
    st.photos.material.uniforms.uDim.value = highlight ? 1 : 0;
  }, [highlight, layout, view, aspect]);

  // --- mosaic: one tile instance per cell, each flying out of its source photo ---------------
  useEffect(() => {
    const st = s.current;
    if (!st || !layout || !aspect) return;
    if (view !== "mosaic" && st.tiles && !st.folding && st.photos) {
      // leaving the mosaic: play it backwards, each tile landing on its photo's place in the new view
      const tiles = st.tiles.geometry, from = tiles.getAttribute("aFrom"), slot = tiles.getAttribute("aSlot");
      const to = st.photos.geometry.getAttribute("aTo");
      const bySlot = new Map(st.order.map((id, i) => [st.slots.get(id) ?? 0, i]));
      for (let i = 0; i < from.count; i++) {
        const k = bySlot.get(slot.getX(i));
        if (k !== undefined) from.setXY(i, to.getX(k), to.getY(k));
      }
      from.needsUpdate = true;
      const u = st.photos.material.uniforms;
      st.tiles.material.uniforms.uSizeFrom.value = u.uSize.value;
      u.uAlpha.value = 0;
      st.folding = true;
      st.tStart = st.clock.getElapsedTime();
      return;
    }
    const refit = view === "mosaic" && st.plan === mosaic; // same picture, the stage only changed shape
    dropTiles(st);
    if (view !== "mosaic" || !mosaic) return;
    st.plan = mosaic;
    const n = mosaic.cells.length;
    const mesh = makeMesh(n, st.atlas);
    const g = mesh.geometry;
    // each tile peels off its photo where that photo was on screen, at that photo's size
    const src = st.photos!, at = src.geometry.getAttribute("aFrom");
    const index = new Map(st.order.map((id, i) => [id, i]));
    const fit = stageFit(aspect, host.current!.clientHeight);
    const side = Math.min((2 * fit.y) / mosaic.rows, (2 * fit.x) / mosaic.cols);
    const w0 = -(mosaic.cols * side) / 2, h0 = (mosaic.rows * side) / 2 + fit.middle;
    mosaic.cells.forEach((id, i) => {
      const r = Math.floor(i / mosaic.cols), c = i % mosaic.cols;
      const k = index.get(id);
      g.getAttribute("aFrom").setXY(i, k === undefined ? 0 : at.getX(k), k === undefined ? 0 : at.getY(k));
      g.getAttribute("aTo").setXY(i, w0 + (c + 0.5) * side, h0 - (r + 0.5) * side);
      g.getAttribute("aSlot").setX(i, st.slots.get(id) ?? 0);
      g.getAttribute("aDelay").setX(i, Math.random());
      g.getAttribute("aHi").setX(i, 1);
      // pull each tile toward its cell's color so the picture reads even from a small dump
      g.getAttribute("aTint").setXYZ(i, ...rgb(mosaic.colors[i]));
    });
    for (const a of ["aFrom", "aTo", "aSlot", "aDelay", "aTint"]) g.getAttribute(a).needsUpdate = true;
    mesh.material.uniforms.uTintAmt.value = Math.max(0.4, Math.min(0.75, 1.1 - layout.photos.length / 400));
    mesh.material.uniforms.uSize.value = side * 0.98;
    mesh.material.uniforms.uSizeFrom.value = src.material.uniforms.uSizeFrom.value;
    mesh.material.uniforms.uSpread.value = 0.6;
    st.tiles = mesh;
    st.scene.add(mesh);
    st.tStart = refit ? -Infinity : st.clock.getElapsedTime();
  }, [layout, view, mosaic, aspect]);

  return (
    <div className="absolute inset-0">
      <div ref={host} className="absolute inset-0 touch-none cursor-grab active:cursor-grabbing" />
      <div ref={labelHost} className="pointer-events-none absolute inset-0 overflow-hidden" />
    </div>
  );
}
