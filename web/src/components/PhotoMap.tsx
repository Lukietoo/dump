"use client";
// The map: every photo is one instance of a single instanced quad, textured from a shared atlas.
// Switching views never touches the DOM: we hand the GPU a "from" and "to" position per photo and
// the vertex shader tweens them, staggered, so 500 photos move at 60 fps.
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { largeUrl, thumbUrl, type Layout, type MosaicPlan, type Photo, type View } from "@/lib/api";

const ATLAS = 4096;
const SLOT = 128; // px per thumbnail in the atlas -> 32 x 32 = 1024 photos
const GRID = ATLAS / SLOT;
const DURATION = 1.6; // seconds per transition
// layouts are in [-1, 1]; keep them clear of the header and the view bar
const FIT_X = 0.82, FIT_Y = 0.74;
const UPLOADER_COLORS = ["#ff5d73", "#3ec7ff", "#ffd23f", "#7cff6b", "#c77dff", "#ff9f1c"];

const vert = /* glsl */ `
  attribute vec2 aFrom; attribute vec2 aTo; attribute float aSlot; attribute float aDelay;
  attribute float aHi; attribute vec3 aTint;
  uniform float uT; uniform float uSize; uniform float uGrid; uniform float uSpread;
  varying vec2 vUv; varying float vHi; varying vec3 vTint;
  float ease(float t) { return t < 0.5 ? 4.0*t*t*t : 1.0 - pow(-2.0*t + 2.0, 3.0) / 2.0; }
  void main() {
    float t = ease(clamp((uT - aDelay * uSpread) / (1.0 - uSpread), 0.0, 1.0));
    vec2 p = mix(aFrom, aTo, t);
    float lift = 1.0 + 0.6 * sin(3.14159 * t);          // tiles swell mid-flight
    vec3 world = vec3(p + position.xy * uSize * lift, t * 0.001 + aHi * 0.01);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 1.0);
    float col = mod(aSlot, uGrid), row = floor(aSlot / uGrid);
    vUv = (vec2(col, uGrid - 1.0 - row) + uv) / uGrid;
    vHi = aHi; vTint = aTint;
  }`;

const frag = /* glsl */ `
  uniform sampler2D uAtlas; uniform float uDim; uniform float uTintAmt; uniform float uAlpha;
  varying vec2 vUv; varying float vHi; varying vec3 vTint;
  void main() {
    vec4 c = texture2D(uAtlas, vUv);
    vec3 rgb = mix(c.rgb, c.rgb * 0.45 + vTint * 0.6, uTintAmt);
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
};

type Mesh = THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
type Label = { el: HTMLDivElement; x: number; y: number };

function makeMesh(count: number, atlas: THREE.Texture): Mesh {
  const base = new THREE.PlaneGeometry(1, 1);
  const geo = new THREE.InstancedBufferGeometry().copy(base as unknown as THREE.InstancedBufferGeometry);
  const attr = (name: string, size: number) =>
    geo.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(count * size), size));
  attr("aFrom", 2); attr("aTo", 2); attr("aSlot", 1); attr("aDelay", 1); attr("aHi", 1); attr("aTint", 3);
  geo.instanceCount = count;
  const mat = new THREE.ShaderMaterial({
    vertexShader: vert,
    fragmentShader: frag,
    transparent: true,
    depthWrite: false,
    uniforms: {
      uAtlas: { value: atlas }, uT: { value: 1 }, uSize: { value: 0.05 }, uGrid: { value: GRID },
      uSpread: { value: 0.35 }, uDim: { value: 0 }, uTintAmt: { value: 0 }, uAlpha: { value: 1 },
    },
  });
  const mesh = new THREE.Mesh(geo, mat) as Mesh;
  mesh.frustumCulled = false;
  return mesh;
}

/** Top-centre of the island made of the photos that match: where its label goes. */
function islandTop(photos: Photo[], match: (p: Photo) => boolean, key: View): [number, number] | null {
  const pts = photos.filter(match).map((p) => p.pos[key]);
  if (!pts.length) return null;
  const xs = pts.map((q) => q[0]);
  return [(Math.min(...xs) + Math.max(...xs)) / 2, Math.max(...pts.map((q) => q[1]))];
}

/** A round crop of one face, cut from the display copy with CSS so no extra image is made. */
function faceChip(dump: string, photo: Photo, box: number[], px = 34): HTMLDivElement {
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

/** Median distance to the nearest neighbour: the cell size of a grid layout. */
function nearestSpacing(pts: [number, number][]): number {
  if (pts.length < 2) return 0.2;
  const nn = pts.map((a, i) => {
    let best = Infinity;
    for (let j = 0; j < pts.length; j++) if (j !== i) best = Math.min(best, Math.hypot(a[0] - pts[j][0], a[1] - pts[j][1]));
    return best;
  });
  nn.sort((x, y) => x - y);
  return nn[Math.floor(nn.length / 2)];
}

export default function PhotoMap({ dump, layout, view, highlight, mosaic, onPick }: Props) {
  const pickRef = useRef(onPick);
  useEffect(() => {
    pickRef.current = onPick;
  }, [onPick]);
  const host = useRef<HTMLDivElement>(null);
  const labelHost = useRef<HTMLDivElement>(null);
  const labels = useRef<Label[]>([]);
  const s = useRef<{
    renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.OrthographicCamera;
    atlas: THREE.CanvasTexture; ctx: CanvasRenderingContext2D; slots: Map<string, number>;
    photos: Mesh | null; tiles: Mesh | null; order: string[]; current: Map<string, [number, number]>;
    clock: THREE.Clock; tStart: number; aspect: number; zoom: number; pan: [number, number];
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
    ctx.fillStyle = "#ece9e3";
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
      tStart: 0, aspect: 1, zoom: 1, pan: [0, 0] as [number, number],
    };
    s.current = st;

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h);
      st.aspect = w / h;
      applyCamera();
    };
    const applyCamera = () => {
      const half = 1.15 / st.zoom;
      camera.left = -half * st.aspect + st.pan[0]; camera.right = half * st.aspect + st.pan[0];
      camera.top = half + st.pan[1]; camera.bottom = -half + st.pan[1];
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(el);

    // pan + zoom
    let drag: [number, number] | null = null;
    let downAt: [number, number] | null = null;
    const down = (e: PointerEvent) => {
      drag = [e.clientX, e.clientY];
      downAt = [e.clientX, e.clientY];
    };
    const move = (e: PointerEvent) => {
      if (!drag) return;
      const k = (2.3 / st.zoom) / el.clientHeight;
      st.pan = [st.pan[0] - (e.clientX - drag[0]) * k, st.pan[1] + (e.clientY - drag[1]) * k];
      drag = [e.clientX, e.clientY];
      applyCamera();
    };
    const up = (e: PointerEvent) => {
      drag = null;
      if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || !st.photos || !pickRef.current) return;
      if ((st.photos.material.uniforms.uAlpha.value as number) < 0.5) return;
      const r = el.getBoundingClientRect();
      const v = new THREE.Vector3(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1, 0).unproject(camera);
      const to = st.photos.geometry.getAttribute("aTo");
      const half = (st.photos.material.uniforms.uSize.value as number) * 0.55;
      let best = -1, bestD = Infinity;
      for (let i = 0; i < st.order.length; i++) {
        const dx = Math.abs(to.getX(i) - v.x), dy = Math.abs(to.getY(i) - v.y);
        if (dx < half && dy < half && dx + dy < bestD) { best = i; bestD = dx + dy; }
      }
      if (best >= 0) pickRef.current(st.order[best]);
      downAt = null;
    };
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      st.zoom = Math.min(12, Math.max(0.5, st.zoom * Math.exp(-e.deltaY * 0.0015)));
      applyCamera();
    };
    el.addEventListener("pointerdown", down);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    el.addEventListener("wheel", wheel, { passive: false });

    let raf = 0;
    const loop = () => {
      const t = Math.min(1, (st.clock.getElapsedTime() - st.tStart) / DURATION);
      if (st.photos) st.photos.material.uniforms.uT.value = t;
      if (st.tiles) st.tiles.material.uniforms.uT.value = t;
      renderer.render(scene, camera);
      // keep island labels pinned to their world position through pan/zoom
      const w = el.clientWidth, h = el.clientHeight, v = new THREE.Vector3();
      for (const l of labels.current) {
        v.set(l.x, l.y, 0).project(camera);
        const shift = l.el.dataset.anchor === "right" ? "translate(calc(-100% - 14px), -20%)" : "translate(-50%, -50%)";
        l.el.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) ${shift}`;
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
      renderer.dispose();
      el.removeChild(renderer.domElement);
      s.current = null;
    };
  }, []);

  // --- photos: (re)build when the layout changes, retarget when the view changes ------------
  useEffect(() => {
    const st = s.current;
    if (!st || !layout) return;
    const photos = layout.photos;
    const n = photos.length;

    // load any thumbnails we haven't drawn into the atlas yet
    photos.forEach((p) => {
      if (st.slots.has(p.id) || st.slots.size >= GRID * GRID) return;
      const slot = st.slots.size;
      st.slots.set(p.id, slot);
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        st.ctx.drawImage(img, (slot % GRID) * SLOT, Math.floor(slot / GRID) * SLOT, SLOT, SLOT);
        st.atlas.needsUpdate = true;
      };
      img.src = thumbUrl(dump, p.id);
    });

    // current on-screen position of each photo (where its tween is right now)
    const t = st.photos ? (st.photos.material.uniforms.uT.value as number) : 1;
    const nowPos = new Map<string, [number, number]>();
    if (st.photos) {
      const g = st.photos.geometry, from = g.getAttribute("aFrom"), to = g.getAttribute("aTo"), dl = g.getAttribute("aDelay");
      st.order.forEach((id, i) => {
        const spread = 0.35, raw = Math.min(1, Math.max(0, (t - dl.getX(i) * spread) / (1 - spread)));
        const e = raw < 0.5 ? 4 * raw ** 3 : 1 - (-2 * raw + 2) ** 3 / 2;
        nowPos.set(id, [from.getX(i) + (to.getX(i) - from.getX(i)) * e, from.getY(i) + (to.getY(i) - from.getY(i)) * e]);
      });
    }

    if (!st.photos || st.order.length !== n || st.order.some((id, i) => id !== photos[i].id)) {
      if (st.photos) { st.scene.remove(st.photos); st.photos.geometry.dispose(); }
      st.photos = makeMesh(n, st.atlas);
      st.scene.add(st.photos);
      st.order = photos.map((p) => p.id);
    }
    const mesh = st.photos;
    const g = mesh.geometry;
    const key: View = view === "mosaic" ? "similarity" : view;
    const uploaders = layout.uploaders.map((u) => u.name);
    const tint = new THREE.Color();
    // Grids (time, color) and islands (look, people, who) keep their shape, so both axes get the
    // same scale and tiles can grow to fill their cell. Only the mosaic's backdrop stretches.
    const grid = key === "time" || key === "color";
    const uniform = view !== "mosaic";
    const maxX = Math.max(1e-3, ...photos.map((p) => Math.abs(p.pos[key][0])));
    const maxY = Math.max(1e-3, ...photos.map((p) => Math.abs(p.pos[key][1])));
    const sx = uniform ? Math.min((st.aspect * FIT_X) / (grid ? 1 : maxX), FIT_Y / maxY) : st.aspect * FIT_X;
    const sy = uniform ? sx : FIT_Y;
    const world = photos.map((p) => [p.pos[key][0] * sx, p.pos[key][1] * sy] as [number, number]);
    photos.forEach((p, i) => {
      const to = world[i];
      const from = nowPos.get(p.id) ?? [0, 0]; // brand-new photos burst out of the middle
      g.getAttribute("aFrom").setXY(i, from[0], from[1]);
      g.getAttribute("aTo").setXY(i, to[0], to[1]);
      g.getAttribute("aSlot").setX(i, st.slots.get(p.id) ?? 0);
      // stagger along the destination so motion reads as a sweep
      g.getAttribute("aDelay").setX(i, (p.pos[key][0] + 1) / 2 * 0.7 + Math.random() * 0.3);
      g.getAttribute("aHi").setX(i, highlight ? (highlight.has(p.id) ? 1 : 0) : 1);
      tint.set(UPLOADER_COLORS[Math.max(0, uploaders.indexOf(p.uploader)) % UPLOADER_COLORS.length]);
      g.getAttribute("aTint").setXYZ(i, tint.r, tint.g, tint.b);
    });
    for (const a of ["aFrom", "aTo", "aSlot", "aDelay", "aHi", "aTint"]) g.getAttribute(a).needsUpdate = true;
    const u = mesh.material.uniforms;
    const size = uniform ? Math.min(grid ? 1 : 0.22, (grid ? 0.9 : 0.94) * nearestSpacing(world)) : Math.min(0.2, 0.11 * Math.sqrt(120 / Math.max(n, 1)));
    u.uSize.value = size;
    u.uDim.value = highlight ? 1 : 0;
    u.uTintAmt.value = view === "uploader" ? 0.55 : 0;
    u.uAlpha.value = view === "mosaic" ? 0.0 : 1;
    st.tStart = st.clock.getElapsedTime();

    // island labels (people / uploader), drawn as DOM so the text stays crisp
    const box = labelHost.current!;
    box.replaceChildren();
    const place = (c: [number, number], right?: boolean) => ({ x: c[0] * sx, y: c[1] * sy + (right ? 0 : size * 0.9) });
    const when = (iso: string) => new Date(iso).toLocaleString("en-US", { weekday: "short", hour: "numeric", minute: "2-digit" });
    const byId = new Map(photos.map((p) => [p.id, p]));
    const items = (

      view === "people"
        ? [
            ...layout.people.map((p) => {
              const photo = byId.get(p.cover_photo);
              return { text: p.name, c: islandTop(photos, (q) => q.person === p.id, key), face: photo && p.cover_box ? { photo, box: p.cover_box } : undefined };
            }),
            { text: "no one", c: islandTop(photos, (q) => q.person < 0, key) },
          ].filter((l) => l.c)
        : view === "uploader"
          ? layout.uploaders.map((u) => ({ text: u.name, c: islandTop(photos, (q) => q.uploader === u.name, key) })).filter((l) => l.c)
          : view === "similarity"
            ? (layout.regions ?? []).map((r) => ({ text: r.name, c: r.center }))
            : view === "time"
              ? (layout.moments ?? []).map((m) => ({ text: m.name ? `${m.name}, ${when(m.start)}` : when(m.start), c: m.center, right: true }))
              : []
    ) as { text: string; c: [number, number]; right?: boolean; face?: { photo: Photo; box: number[] } }[];
    labels.current = items.map(({ text, c, right, face }) => {
      const el = document.createElement("div");
      if (right) el.dataset.anchor = "right";
      el.className = "absolute left-0 top-0 flex items-center gap-2 whitespace-nowrap font-serif text-lg italic text-paper [text-shadow:0_0_6px_#fbfaf7,0_0_12px_#fbfaf7]";
      if (face) el.appendChild(faceChip(dump, face.photo, face.box));
      const span = document.createElement("span");
      span.textContent = text; // user-provided names: textContent, never innerHTML
      el.appendChild(span);
      box.appendChild(el);
      return { el, ...place(c, right) };
    });
  }, [dump, layout, view, highlight]);

  // --- mosaic: one tile instance per cell, each flying out of its source photo ---------------
  useEffect(() => {
    const st = s.current;
    if (!st || !layout) return;
    if (st.tiles) { st.scene.remove(st.tiles); st.tiles.geometry.dispose(); st.tiles = null; }
    if (view !== "mosaic" || !mosaic) return;
    const n = mosaic.cells.length;
    const mesh = makeMesh(n, st.atlas);
    const g = mesh.geometry;
    const byId = new Map(layout.photos.map((p) => [p.id, p]));
    const cell = new THREE.Color();
    const side = (2 * FIT_Y) / mosaic.rows;
    const w0 = -(mosaic.cols * side) / 2, h0 = (mosaic.rows * side) / 2;
    mosaic.cells.forEach((id, i) => {
      const r = Math.floor(i / mosaic.cols), c = i % mosaic.cols;
      const src = byId.get(id)?.pos.similarity ?? [0, 0];
      g.getAttribute("aFrom").setXY(i, src[0] * st.aspect * FIT_X, src[1] * FIT_Y);
      g.getAttribute("aTo").setXY(i, w0 + (c + 0.5) * side, h0 - (r + 0.5) * side);
      g.getAttribute("aSlot").setX(i, st.slots.get(id) ?? 0);
      g.getAttribute("aDelay").setX(i, Math.random());
      g.getAttribute("aHi").setX(i, 1);
      // pull each tile toward its cell's color so the picture reads even from a small dump
      cell.set(mosaic.colors?.[i] ?? "#808080");
      g.getAttribute("aTint").setXYZ(i, cell.r, cell.g, cell.b);
    });
    for (const a of ["aFrom", "aTo", "aSlot", "aDelay", "aTint"]) g.getAttribute(a).needsUpdate = true;
    mesh.material.uniforms.uTintAmt.value = Math.max(0.3, Math.min(0.7, 0.8 - layout.photos.length / 400));
    mesh.material.uniforms.uSize.value = side * 0.98;
    mesh.material.uniforms.uSpread.value = 0.6;
    st.tiles = mesh;
    st.scene.add(mesh);
    st.tStart = st.clock.getElapsedTime();
  }, [layout, view, mosaic]);

  return (
    <div className="absolute inset-0">
      <div ref={host} className="absolute inset-0 touch-none cursor-grab active:cursor-grabbing" />
      <div ref={labelHost} className="pointer-events-none absolute inset-0 overflow-hidden" />
    </div>
  );
}
