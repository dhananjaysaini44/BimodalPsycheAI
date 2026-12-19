"use client";

import { useEffect, useId, useRef, useState, type RefObject } from "react";
import {
  AnimatePresence,
  animate,
  motion,
  useInView,
  useMotionValue,
  useMotionValueEvent,
  useReducedMotion,
  useScroll,
  useSpring,
  useTransform,
  type MotionValue,
  type Variants,
} from "framer-motion";
import { ArrowRight } from "lucide-react";

/* Pinned hero: a drone glides up one oversized aerial photo while four lines
   roll through line masks. A depth map drawn in WebGL lets the tree crowns
   slide against the forest floor, so the photo reads as a place, not a print.
   Mist sits on three depths: thin wisps on the floor, drifting clouds, and
   one soft bank close to the lens. Without WebGL the plain photo pans. */

const NIGHT = "#2F2F2F";
const SERIF = '"Instrument Serif", Georgia, serif';
const SANS = '"Albert Sans", ui-sans-serif, system-ui, sans-serif';
const EASE_OUT = [0.22, 1, 0.36, 1] as const;

const SCENE = {
  src: "https://cdn.21st.dev/assets/mirror/78/784ab470bca06110db5e7c8ebfec68b10c558d9d27fb0a0f120690565d8180e1.webp",
  // Grayscale, same framing as the photo: white is near (crowns), black far.
  depth: "https://cdn.21st.dev/assets/mirror/58/587d5a3a5ecd2b6961607ffe25b4804cabe8fc8f7f5a137860451e46d22ae2c3.webp",
  alt: "Aerial view of a footpath climbing through a misty spruce forest, past a pond and over a plank bridge, to a clearing with small cabins",
  ratio: 2160 / 3840,
  // Centre of the cabin cluster in photo coordinates; the landing zooms here.
  cabins: { u: 0.49, v: 0.17 },
};

const TRAVEL = { wide: 1.6, tall: 1.9 };

const CAMERA = {
  at: [0, 0.3, 0.55, 0.8, 0.96, 1],
  fx: [0.52, 0.48, 0.51, 0.53, 0.5, 0.5],
  fy: [1, 0.6875, 0.427, 0.167, 0, 0],
  zoom: [1, 1.03, 1.05, 1.08, 1.1, 1.1],
};

const DEPTH = {
  gain: 3.5,
  slope: 0.5,
  maxOffset: 0.035,
  lead: 0.09,
  leadMax: 0.03,
  sway: 0.007,
  swayPeriod: 9,
  pointer: 24,
  landFrom: 0.8,
  landZoom: 0.16,
  landBoost: 0.35,
  landPush: 0.032,
  landPitch: (4 * Math.PI) / 180,
  maxPixels: 4_200_000,
};

type Beat = { place: string; step: number; from: number; lines: string[]; description: string };

const BEATS: Beat[] = [
  {
    place: "STEP 01",
    step: 1,
    from: 0,
    lines: ["Start with a", "conversation."],
    description: "Explore an open-ended prompt designed to encourage natural, authentic responses.",
  },
  {
    place: "STEP 02",
    step: 2,
    from: 0.25,
    lines: ["Let your voice", "tell the story."],
    description: "Record your spoken response through a simple, participant-focused voice recording experience.",
  },
  {
    place: "STEP 03",
    step: 3,
    from: 0.5,
    lines: ["Behind every voice,", "there's science."],
    description: "Your audio is securely processed and transformed into meaningful acoustic features using advanced speech processing techniques.",
  },
  {
    place: "STEP 04",
    step: 4,
    from: 0.75,
    lines: ["Turn speech", "into insights."],
    description: "Machine learning analyzes the extracted features to generate structured insights from your voice.",
  },
];

const TOTAL_STEPS = 4;

type Puff = [rx: number, ry: number, x: number, y: number, alpha: number];

type Cloud = {
  band: "mid" | "near";
  from: number;
  to: number;
  left: number;
  width: number;
  height: number;
  drift: [number, number];
  peak: number;
  puffs: Puff[];
};

const CLOUDS: Cloud[] = [
  {
    band: "mid",
    from: 0.02,
    to: 0.36,
    left: 46,
    width: 58,
    height: 60,
    drift: [0, -5],
    peak: 0.45,
    puffs: [
      [30, 34, 42, 52, 0.9],
      [20, 24, 70, 40, 0.7],
      [15, 18, 22, 62, 0.55],
    ],
  },
  {
    band: "near",
    from: 0.3,
    to: 0.5,
    left: -12,
    width: 84,
    height: 84,
    drift: [-4, 8],
    peak: 0.38,
    puffs: [
      [26, 30, 40, 50, 0.85],
      [18, 22, 68, 60, 0.65],
      [14, 17, 18, 40, 0.5],
    ],
  },
  {
    band: "mid",
    from: 0.52,
    to: 0.88,
    left: 8,
    width: 64,
    height: 60,
    drift: [4, -4],
    peak: 0.42,
    puffs: [
      [28, 32, 58, 48, 0.85],
      [20, 26, 28, 58, 0.65],
      [13, 16, 84, 38, 0.5],
    ],
  },
];

type FloorWisp = {
  u: number;
  v: number;
  size: number;
  aspect: number;
  creep: number;
  puffs: Puff[];
};

const FLOOR_MIST: FloorWisp[] = [
  {
    u: 0.2,
    v: 0.7,
    size: 0.34,
    aspect: 0.5,
    creep: 0.03,
    puffs: [
      [34, 30, 40, 52, 0.9],
      [22, 22, 70, 44, 0.7],
      [16, 18, 18, 60, 0.6],
    ],
  },
  {
    u: 0.68,
    v: 0.81,
    size: 0.26,
    aspect: 0.55,
    creep: -0.025,
    puffs: [
      [32, 30, 46, 50, 0.85],
      [20, 22, 22, 58, 0.6],
    ],
  },
  {
    u: 0.3,
    v: 0.47,
    size: 0.24,
    aspect: 0.55,
    creep: 0.02,
    puffs: [
      [26, 24, 42, 54, 0.8],
      [16, 18, 70, 42, 0.6],
      [12, 14, 22, 40, 0.5],
      [10, 12, 60, 70, 0.45],
    ],
  },
  {
    u: 0.76,
    v: 0.24,
    size: 0.28,
    aspect: 0.55,
    creep: -0.02,
    puffs: [
      [30, 32, 44, 50, 0.85],
      [20, 22, 72, 58, 0.65],
      [14, 16, 20, 44, 0.5],
    ],
  },
];

const FLOOR_ALPHA = 0.28;

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

const piecewise = (v: number, xs: number[], ys: number[]) => {
  if (v <= xs[0]) return ys[0];
  for (let i = 0; i < xs.length - 1; i += 1) {
    if (v <= xs[i + 1]) return ys[i] + ((ys[i + 1] - ys[i]) * (v - xs[i])) / (xs[i + 1] - xs[i]);
  }
  return ys[ys.length - 1];
};

const beatAt = (p: number) => {
  let i = 0;
  while (i < BEATS.length - 1 && p >= BEATS[i + 1].from) i += 1;
  return i;
};

const boxFor = (w: number, h: number) => {
  const bh = Math.max(w / SCENE.ratio, h * (w >= h ? TRAVEL.wide : TRAVEL.tall));
  return { bw: bh * SCENE.ratio, bh };
};

type View = { u0: number; v0: number; du: number; dv: number };

const panView = (p: number, w: number, h: number): View => {
  const { bw, bh } = boxFor(w, h);
  const z = piecewise(p, CAMERA.at, CAMERA.zoom);
  const x = (w - bw * z) * piecewise(p, CAMERA.at, CAMERA.fx);
  const y = (h - bh * z) * piecewise(p, CAMERA.at, CAMERA.fy);
  return { u0: -x / (bw * z), v0: -y / (bh * z), du: w / (bw * z), dv: h / (bh * z) };
};

const landAt = (p: number) => {
  const t = clamp01((p - DEPTH.landFrom) / (1 - DEPTH.landFrom));
  return t * t * (3 - 2 * t);
};

const depthView = (p: number, w: number, h: number) => {
  const pan = panView(p, w, h);
  const land = landAt(p);
  const pitch = DEPTH.landPitch * Math.sin(Math.PI * land);
  const zoom = 1 + DEPTH.landZoom * land;
  const fx = clamp01((SCENE.cabins.u - pan.u0) / pan.du);
  const fy = clamp01((SCENE.cabins.v - pan.v0) / pan.dv);
  let du = pan.du / zoom;
  let dv = pan.dv / zoom;
  let u0 = pan.u0 + fx * (pan.du - du);
  let v0 = pan.v0 + fy * (pan.dv - dv);
  const focal = 1.4 * Math.max(w, h);
  const reach =
    0.5 * DEPTH.maxOffset * w * (1 + DEPTH.landBoost * land) +
    0.5 * DEPTH.landPush * land * Math.hypot(w, h) +
    (0.25 * w * h * Math.sin(pitch)) / focal +
    2;
  const mu = (reach * du) / w;
  const mv = (reach * dv) / h;
  const s = Math.min(1, 1 / (du + 2 * mu), 1 / (dv + 2 * mv));
  const cu = u0 + du / 2;
  const cv = v0 + dv / 2;
  du *= s;
  dv *= s;
  u0 = Math.min(Math.max(cu - du / 2, mu * s), 1 - mu * s - du);
  v0 = Math.min(Math.max(cv - dv / 2, mv * s), 1 - mv * s - dv);
  return { view: { u0, v0, du, dv }, land, pitch, focal, fx, fy };
};

function Camera({
  progress,
  sw,
  sh,
}: {
  progress: MotionValue<number>;
  sw: MotionValue<number>;
  sh: MotionValue<number>;
}) {
  const width = useTransform([sw, sh], ([w, h]: number[]) => boxFor(w, h).bw);
  const height = useTransform([sw, sh], ([w, h]: number[]) => boxFor(w, h).bh);
  const scale = useTransform(progress, (p) => piecewise(p, CAMERA.at, CAMERA.zoom));
  const x = useTransform([progress, sw, sh], ([p, w, h]: number[]) => {
    const z = piecewise(p, CAMERA.at, CAMERA.zoom);
    return (w - boxFor(w, h).bw * z) * piecewise(p, CAMERA.at, CAMERA.fx);
  });
  const y = useTransform([progress, sw, sh], ([p, w, h]: number[]) => {
    const z = piecewise(p, CAMERA.at, CAMERA.zoom);
    return (h - boxFor(w, h).bh * z) * piecewise(p, CAMERA.at, CAMERA.fy);
  });

  return (
    <motion.img
      src={SCENE.src}
      alt={SCENE.alt}
      crossOrigin="anonymous"
      draggable={false}
      decoding="async"
      className="absolute left-0 top-0 max-w-none select-none"
      style={{ width, height, x, y, scale, transformOrigin: "0 0", willChange: "transform" }}
    />
  );
}

const VERTEX = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAGMENT = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 vUv;
uniform sampler2D uPhoto;
uniform sampler2D uDepth;
uniform sampler2D uMean;
uniform vec2 uRelief;
uniform vec2 uStage;
uniform vec4 uView;
uniform vec2 uOffset;
uniform vec3 uPush;
uniform vec3 uPitch;
uniform vec2 uEdge;

float gap(vec2 base, vec2 off, float mean, float e) {
  float d = texture2D(uDepth, base - off * e).r;
  return clamp((d - mean) * uRelief.x + (mean - 0.5) * uRelief.y, -0.5, 0.5) - e;
}

void main() {
  vec2 q = vUv * uStage - 0.5 * uStage;
  float y = q.y * uPitch.z / (uPitch.y * uPitch.z + q.y * uPitch.x);
  float x = q.x * (uPitch.z - y * uPitch.x) / uPitch.z;
  q = vec2(x, y) + 0.5 * uStage;

  vec2 toUv = uView.zw / uStage;
  vec2 base = uView.xy + q * toUv;
  vec2 off = (uOffset + (q - uPush.xy) * uPush.z) * toUv;
  float mean = texture2D(uMean, base).r;

  const int STEPS = 6;
  float tA = 0.5;
  float gA = gap(base, off, mean, 0.5);
  float tB = 0.5;
  float gB = gA;
  if (gA < 0.0) {
    for (int i = 1; i < STEPS; i++) {
      float t = 0.5 - float(i) / float(STEPS - 1);
      float g = gap(base, off, mean, t);
      if (g >= 0.0) {
        tB = t;
        gB = g;
        break;
      }
      tA = t;
      gA = g;
    }
    for (int k = 0; k < 2; k++) {
      float t = mix(tA, tB, gA / (gA - gB));
      float g = gap(base, off, mean, t);
      if (g >= 0.0) {
        tB = t;
        gB = g;
      } else {
        tA = t;
        gA = g;
      }
    }
    tB = mix(tA, tB, gA / (gA - gB));
  }
  vec2 uv = clamp(base - off * tB, uEdge, 1.0 - uEdge);
  gl_FragColor = vec4(texture2D(uPhoto, uv).rgb, 1.0);
}`;

const loadImage = (src: string) =>
  new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => {
      img.decode().then(
        () => resolve(img),
        () => resolve(img),
      );
    };
    img.onerror = () => reject(new Error(src));
    img.src = src;
  });

const shrink = (img: HTMLImageElement | HTMLCanvasElement, w: number, h: number) => {
  let src: HTMLImageElement | HTMLCanvasElement = img;
  let cw = img.width;
  let ch = img.height;
  do {
    cw = Math.max(w, Math.round(cw / 2));
    ch = Math.max(h, Math.round(ch / 2));
    const c = document.createElement("canvas");
    c.width = cw;
    c.height = ch;
    c.getContext("2d")?.drawImage(src, 0, 0, cw, ch);
    src = c;
  } while (cw > w || ch > h);
  return src;
};

type Spring = { x: number; y: number; vx: number; vy: number };

const stepSpring = (s: Spring, tx: number, ty: number, k: number, dt: number) => {
  const c = 2 * Math.sqrt(k);
  s.vx += (k * (tx - s.x) - c * s.vx) * dt;
  s.vy += (k * (ty - s.y) - c * s.vy) * dt;
  s.x += s.vx * dt;
  s.y += s.vy * dt;
};

const softCap = (x: number, y: number, max: number) => {
  const len = Math.hypot(x, y);
  if (len < 1e-6 || max <= 0) return [0, 0];
  const k = (max * Math.tanh(len / max)) / len;
  return [x * k, y * k];
};

function DepthCamera({
  progress,
  stageRef,
  sw,
  sh,
  live,
}: {
  progress: MotionValue<number>;
  stageRef: RefObject<HTMLDivElement | null>;
  sw: MotionValue<number>;
  sh: MotionValue<number>;
  live: MotionValue<number>;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showImage, setShowImage] = useState(true);
  const [canvasOn, setCanvasOn] = useState(true);

  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    const attrs: WebGLContextAttributes = {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      powerPreference: "high-performance",
    };
    const gl2 = canvas.getContext("webgl2", attrs);
    const gl = (gl2 ?? canvas.getContext("webgl", attrs)) as WebGLRenderingContext | null;

    let disposed = false;
    let raf = 0;
    let visible = false;
    let ready = false;

    const fallBack = () => {
      if (disposed) return;
      disposed = true;
      cancelAnimationFrame(raf);
      live.set(0);
      setShowImage(true);
      setCanvasOn(false);
    };

    if (!gl) {
      fallBack();
      return;
    }

    const compile = (type: number, src: string) => {
      const shader = gl.createShader(type);
      if (!shader) return null;
      gl.shaderSource(shader, src);
      gl.compileShader(shader);
      return gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? shader : null;
    };
    const vs = compile(gl.VERTEX_SHADER, VERTEX);
    const fs = compile(gl.FRAGMENT_SHADER, FRAGMENT);
    const program = gl.createProgram();
    if (!vs || !fs || !program) {
      fallBack();
      return;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      fallBack();
      return;
    }
    gl.useProgram(program);

    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(program, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const u = (name: string) => gl.getUniformLocation(program, name);
    const uni = {
      photo: u("uPhoto"),
      depth: u("uDepth"),
      mean: u("uMean"),
      relief: u("uRelief"),
      stage: u("uStage"),
      view: u("uView"),
      offset: u("uOffset"),
      push: u("uPush"),
      pitch: u("uPitch"),
      edge: u("uEdge"),
    };
    gl.uniform1i(uni.photo, 0);
    gl.uniform1i(uni.depth, 1);
    gl.uniform1i(uni.mean, 2);
    gl.uniform2f(uni.relief, DEPTH.gain, DEPTH.slope);

    const textures: WebGLTexture[] = [];
    const maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    let photoSize = { w: 2160, h: 3840 };

    const upload = (unit: number, img: HTMLImageElement | HTMLCanvasElement, mips: boolean) => {
      let w = img.width;
      let h = img.height;
      const k = Math.min(1, maxSize / Math.max(w, h));
      const source = k < 1 ? shrink(img, Math.floor(w * k), Math.floor(h * k)) : img;
      w = source.width;
      h = source.height;
      const tex = gl.createTexture();
      if (!tex) return null;
      textures.push(tex);
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const mipmap = mips && gl2 !== null;
      gl.texParameteri(
        gl.TEXTURE_2D,
        gl.TEXTURE_MIN_FILTER,
        mipmap ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR,
      );
      if (mipmap) gl.generateMipmap(gl.TEXTURE_2D);
      return { w, h };
    };

    const coarse = window.matchMedia("(pointer: coarse)").matches;
    const fine = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
    const dprCap = coarse ? 1.5 : 2;

    const pointer = { x: 0, y: 0 };
    const tilt: Spring = { x: 0, y: 0, vx: 0, vy: 0 };
    const lead: Spring = { x: 0, y: 0, vx: 0, vy: 0 };
    let prev: { cu: number; cv: number } | null = null;
    let clock = 0;
    let last = 0;
    let size = { w: 0, h: 0 };

    const onPointer = (e: PointerEvent) => {
      if (e.pointerType === "touch") return;
      const r = stage.getBoundingClientRect();
      pointer.x = clamp01((e.clientX - r.left) / r.width) * 2 - 1;
      pointer.y = clamp01((e.clientY - r.top) / r.height) * 2 - 1;
    };
    const onLeave = () => {
      pointer.x = 0;
      pointer.y = 0;
    };
    if (fine) {
      stage.addEventListener("pointermove", onPointer);
      stage.addEventListener("pointerleave", onLeave);
    }

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
      last = now;
      clock += dt;

      const w = sw.get();
      const h = sh.get();
      if (w < 2 || h < 2) return;
      if (w !== size.w || h !== size.h) {
        const dpr = Math.min(
          window.devicePixelRatio || 1,
          dprCap,
          Math.sqrt(DEPTH.maxPixels / (w * h)),
        );
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        gl.viewport(0, 0, canvas.width, canvas.height);
        size = { w, h };
        prev = null;
      }

      const p = progress.get();
      const pan = panView(p, w, h);
      const { view, land, pitch, focal, fx, fy } = depthView(p, w, h);

      const cu = pan.u0 + pan.du / 2;
      const cv = pan.v0 + pan.dv / 2;
      let vx = 0;
      let vy = 0;
      if (prev && dt > 0) {
        vx = (-(cu - prev.cu) / pan.du) * (w / dt);
        vy = (-(cv - prev.cv) / pan.dv) * (h / dt);
      }
      prev = { cu, cv };
      const [lx, ly] = softCap(vx * DEPTH.lead, vy * DEPTH.lead, DEPTH.leadMax * w);
      stepSpring(lead, lx, ly, 60, dt);
      stepSpring(tilt, pointer.x, pointer.y, 28, dt);

      const phase = (clock / DEPTH.swayPeriod) * Math.PI * 2;
      const sway = DEPTH.sway * w;
      const [ox, oy] = softCap(
        lead.x + Math.cos(phase) * sway - tilt.x * DEPTH.pointer,
        lead.y + Math.sin(phase) * sway * 0.7 - tilt.y * DEPTH.pointer,
        DEPTH.maxOffset * w,
      );
      const strength = 1 + DEPTH.landBoost * land;

      gl.uniform2f(uni.stage, w, h);
      gl.uniform4f(uni.view, view.u0, view.v0, view.du, view.dv);
      gl.uniform2f(uni.offset, ox * strength, oy * strength);
      gl.uniform3f(uni.push, fx * w, fy * h, DEPTH.landPush * land);
      gl.uniform3f(uni.pitch, Math.sin(pitch), Math.cos(pitch), focal);
      gl.uniform2f(uni.edge, 0.5 / photoSize.w, 0.5 / photoSize.h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };

    const run = () => {
      cancelAnimationFrame(raf);
      if (disposed || !ready || !visible) return;
      last = 0;
      prev = null;
      raf = requestAnimationFrame(frame);
    };

    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      run();
    });
    io.observe(stage);

    const onLost = (e: Event) => {
      e.preventDefault();
      fallBack();
    };
    canvas.addEventListener("webglcontextlost", onLost);

    Promise.all([loadImage(SCENE.src), loadImage(SCENE.depth)]).then(([photo, depth]) => {
      if (disposed) return;
      const ps = upload(0, photo, true);
      const ds = upload(1, shrink(depth, 270, 480), false);
      const ms = upload(2, shrink(depth, 9, 16), false);
      if (!ps || !ds || !ms || gl.getError() !== gl.NO_ERROR) {
        fallBack();
        return;
      }
      photoSize = ps;
      ready = true;
      frame(performance.now());
      cancelAnimationFrame(raf);
      animate(live, 1, {
        duration: 0.6,
        ease: "easeOut",
        onComplete: () => {
          if (!disposed) setShowImage(false);
        },
      });
      run();
    }, fallBack);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      io.disconnect();
      canvas.removeEventListener("webglcontextlost", onLost);
      stage.removeEventListener("pointermove", onPointer);
      stage.removeEventListener("pointerleave", onLeave);
      textures.forEach((t) => gl.deleteTexture(t));
      gl.deleteBuffer(quad);
      gl.deleteProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
  }, [progress, stageRef, sw, sh, live]);

  return (
    <>
      {showImage ? <Camera progress={progress} sw={sw} sh={sh} /> : null}
      {canvasOn ? (
        <motion.canvas
          ref={canvasRef}
          role="img"
          aria-label={SCENE.alt}
          className="absolute inset-0 block h-full w-full"
          style={{ opacity: live }}
        />
      ) : null}
    </>
  );
}

const puff = ([rx, ry, x, y, a]: Puff) =>
  `radial-gradient(ellipse ${rx}% ${ry}% at ${x}% ${y}%, rgba(236,237,229,${a}), rgba(236,237,229,${a * 0.5}) 35%, rgba(236,237,229,0) 100%)`;

const crispPuff = ([rx, ry, x, y, a]: Puff) =>
  `radial-gradient(ellipse ${rx}% ${ry}% at ${x}% ${y}%, rgba(236,237,229,${a}), rgba(236,237,229,${a * 0.5}) 40%, rgba(236,237,229,${a * 0.14}) 72%, rgba(236,237,229,0) 100%)`;

function MistCloud({ cloud, progress }: { cloud: Cloud; progress: MotionValue<number> }) {
  const t = useTransform(progress, (p) => clamp01((p - cloud.from) / (cloud.to - cloud.from)));
  const start = 10000 / cloud.height;
  const y = useTransform(t, (v) => `${start - v * (start + 100)}%`);
  const x = useTransform(t, (v) => `${cloud.drift[0] + (cloud.drift[1] - cloud.drift[0]) * v}%`);
  const scale = useTransform(t, (v) => 0.94 + v * 0.12);
  const opacity = useTransform(t, (v) => cloud.peak * Math.sin(Math.PI * v));

  return (
    <motion.div
      aria-hidden
      className="pointer-events-none absolute top-0"
      style={{
        left: `${cloud.left}%`,
        width: `max(${cloud.width}%, 320px)`,
        height: `${cloud.height}%`,
        x,
        y,
        scale,
        opacity,
        filter: cloud.band === "near" ? "blur(3px)" : undefined,
        background: cloud.puffs.map(puff).join(", "),
        willChange: "transform, opacity",
      }}
    />
  );
}

function FloorMist({ wisp, frame }: { wisp: FloorWisp; frame: MotionValue<StageFrame> }) {
  const width = useTransform(frame, (f) => wisp.size * f.bw);
  const height = useTransform(frame, (f) => wisp.size * f.bw * wisp.aspect);
  const scale = useTransform(frame, (f) => f.w / f.view.du / f.bw);
  const x = useTransform(
    frame,
    (f) => ((wisp.u + wisp.creep * f.p - f.view.u0) / f.view.du) * f.w - (wisp.size * f.bw) / 2,
  );
  const y = useTransform(
    frame,
    (f) => ((wisp.v - f.view.v0) / f.view.dv) * f.h - (wisp.size * f.bw * wisp.aspect) / 2,
  );

  return (
    <motion.div
      aria-hidden
      className="pointer-events-none absolute left-0 top-0"
      style={{
        width,
        height,
        x,
        y,
        scale,
        opacity: FLOOR_ALPHA,
        background: wisp.puffs.map(crispPuff).join(", "),
        willChange: "transform",
      }}
    />
  );
}

type StageFrame = { p: number; w: number; h: number; bw: number; view: View };

function Wordmark() {
  return (
    <div id="methodology" className="flex flex-col gap-2 text-white pt-16 @3xl:pt-20">
      <span className="text-xs font-semibold uppercase tracking-[0.28em] text-blue-300/90" style={{ fontFamily: SANS }}>
        Workflow
      </span>
      <h2 className="text-3xl sm:text-5xl lg:text-6xl font-semibold tracking-tight text-white" style={{ fontFamily: SERIF }}>
        How PsycheAI Works
      </h2>
      <p className="max-w-xl text-sm sm:text-base text-[#A8B5D0] leading-relaxed" style={{ fontFamily: SANS }}>
        From your voice to meaningful insights — discover how PsycheAI transforms spoken responses into structured analysis.
      </p>
    </div>
  );
}

const INK = "#111111";
const CIRCLE_GAP = 10;
const CIRCLE_TUCK = 30;

function TrailButton({ label, href = "#" }: { label: string; href?: string }) {
  const reduce = useReducedMotion();
  const filterId = `fph-goo-${useId().replace(/:/g, "")}`;
  const spring = reduce
    ? { duration: 0 }
    : ({ type: "spring", stiffness: 240, damping: 20, mass: 0.9 } as const);
  const white = reduce ? "#e8e9e4" : "#ffffff";
  const pill: Variants = {
    rest: { backgroundColor: "#ffffff" },
    open: { backgroundColor: white },
  };
  const circle: Variants = { rest: { x: 0 }, open: { x: reduce ? 0 : -CIRCLE_TUCK } };
  const circleSurface: Variants = {
    rest: { x: 0, backgroundColor: "#ffffff" },
    open: { x: reduce ? 0 : -CIRCLE_TUCK, backgroundColor: white },
  };

  const row = (isSurface: boolean) => (
    <span
      className={`col-start-1 row-start-1 flex items-center ${isSurface ? "" : "relative z-[1]"}`}
      style={isSurface ? { filter: `url(#${filterId})` } : undefined}
      aria-hidden={isSurface || undefined}
    >
      <motion.span
        className="flex h-12 items-center whitespace-nowrap rounded-full px-6 text-[15px] font-medium"
        style={isSurface ? { color: "transparent" } : { color: INK }}
        variants={isSurface ? pill : undefined}
        transition={{ duration: 0.3, ease: EASE_OUT }}
      >
        {label}
      </motion.span>
      <motion.span
        className="grid h-12 w-12 shrink-0 place-items-center rounded-full"
        style={{ marginLeft: CIRCLE_GAP }}
        variants={isSurface ? circleSurface : circle}
        transition={spring}
      >
        {isSurface ? null : (
          <motion.span
            className="grid place-items-center"
            style={{ color: INK }}
            variants={{ rest: { x: 0 }, open: { x: reduce ? 0 : 2 } }}
            transition={{ duration: 0.45, ease: EASE_OUT }}
          >
            <ArrowRight size={17} strokeWidth={1.8} aria-hidden />
          </motion.span>
        )}
      </motion.span>
    </span>
  );

  return (
    <motion.a
      href={href}
      initial="rest"
      animate="rest"
      whileHover="open"
      whileFocus="open"
      whileTap="open"
      className="relative inline-grid rounded-full outline-none focus-visible:ring-2 focus-visible:ring-white focus-visible:ring-offset-2 focus-visible:ring-offset-black"
      style={{ fontFamily: SANS }}
    >
      <svg aria-hidden width="0" height="0" className="absolute">
        <defs>
          <filter id={filterId}>
            <feGaussianBlur in="SourceGraphic" stdDeviation="5" result="blur" />
            <feColorMatrix
              in="blur"
              mode="matrix"
              values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 22 -10"
              result="goo"
            />
            <feComposite in="SourceGraphic" in2="goo" operator="atop" />
          </filter>
        </defs>
      </svg>
      {row(true)}
      {row(false)}
    </motion.a>
  );
}

function Lines({ beat, lead, last }: { beat: Beat; lead: number; last: boolean }) {
  const group: Variants = {
    hidden: {},
    show: { transition: { delayChildren: lead, staggerChildren: 0.08 } },
    exit: { transition: { staggerChildren: 0.04 } },
  };
  const row: Variants = {
    hidden: { y: "105%" },
    show: { y: "0%", transition: { duration: 1, ease: EASE_OUT } },
    exit: { y: "-105%", transition: { duration: 0.42, ease: [0.5, 0, 0.75, 0] } },
  };

  return (
    <motion.div
      variants={group}
      initial="hidden"
      animate="show"
      exit="exit"
      className="col-start-1 row-start-1 self-end"
    >
      <p
        aria-hidden
        className="text-[clamp(34px,9.6cqw,44px)] leading-[1.04] tracking-[-0.01em] text-white @3xl:text-[clamp(50px,5.2cqw,84px)]"
        style={{ fontFamily: SERIF }}
      >
        {beat.lines.map((line) => (
          <span key={line} className="block overflow-hidden pb-[0.08em]">
            <motion.span variants={row} className="block">
              {line}
            </motion.span>
          </span>
        ))}
      </p>
      <p className="mt-3 max-w-md text-sm sm:text-base text-[#A8B5D0] leading-relaxed" style={{ fontFamily: SANS }}>
        {beat.description}
      </p>
      {last ? (
        <div className="-m-1.5 mt-[18px] overflow-hidden p-1.5 @3xl:mt-[26px]">
          <motion.div variants={row}>
            <TrailButton label="Explore the Technology" href="/dashboard" />
          </motion.div>
        </div>
      ) : null}
    </motion.div>
  );
}

function TrailLine({ progress, index }: { progress: MotionValue<number>; index: number }) {
  const end = BEATS[BEATS.length - 1].from;
  const fill = useTransform(progress, (p) => clamp01(p / end));
  const hint = useTransform(progress, (p) => 1 - clamp01(p / 0.04));

  return (
    <div className="w-full @5xl:w-[300px]" style={{ fontFamily: SANS }}>
      <div className="flex items-baseline justify-between gap-4 text-[12px] text-white/70">
        <span className="relative block h-[1.5em] flex-1 overflow-hidden">
          <AnimatePresence initial={false}>
            <motion.span
              key={BEATS[index].place}
              className="absolute inset-0 font-medium uppercase tracking-[0.16em] text-white"
              initial={{ y: "100%", opacity: 0 }}
              animate={{ y: "0%", opacity: 1 }}
              exit={{ y: "-100%", opacity: 0 }}
              transition={{ duration: 0.5, ease: EASE_OUT }}
            >
              {BEATS[index].place}
            </motion.span>
          </AnimatePresence>
        </span>
        <span className="tabular-nums">
          <span className="font-medium text-white">{BEATS[index].step}</span> of{" "}
          {TOTAL_STEPS}
        </span>
      </div>

      <div className="relative mt-3 h-[2px]">
        <span className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-white/30" />
        <motion.span className="absolute inset-0 origin-left bg-white" style={{ scaleX: fill }} />
      </div>

      <motion.p
        className="mt-3 hidden text-[12px] text-[#A8B5D0] @3xl:block"
        style={{ opacity: hint }}
      >
        Scroll to explore
      </motion.p>
    </div>
  );
}

function TopBar() {
  return (
    <div className="px-5 pt-5 @3xl:px-12 @3xl:pt-8">
      <Wordmark />
    </div>
  );
}

function Shade() {
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute inset-0"
      style={{
        backgroundColor: "rgba(6,8,6,0.24)",
        backgroundImage:
          "linear-gradient(to top, rgba(6,8,6,0.5) 0%, rgba(6,8,6,0.22) 28%, rgba(6,8,6,0.06) 52%, rgba(6,8,6,0) 70%)",
      }}
    />
  );
}

function ScreenReaderBeats() {
  return (
    <ol className="sr-only">
      {BEATS.map((beat) => (
        <li key={beat.place}>
          {beat.place}: {beat.lines.join(" ")} {beat.description}
        </li>
      ))}
    </ol>
  );
}

function StillVersion({ wrapRef }: { wrapRef: RefObject<HTMLDivElement | null> }) {
  return (
    <section
      aria-label="How PsycheAI Works"
      className="@container relative min-h-[100svh] w-full overflow-hidden"
      style={{ background: NIGHT }}
    >
      <img
        src={SCENE.src}
        alt={SCENE.alt}
        className="absolute inset-0 h-full w-full object-cover"
        style={{ objectPosition: "50% 30%" }}
      />
      <Shade />
      <div ref={wrapRef} className="relative flex min-h-[100svh] flex-col justify-between">
        <TopBar />
        <div className="px-5 pb-10 pt-24 @3xl:px-12 @3xl:pb-14">
          <ol className="grid gap-6 @3xl:grid-cols-2 @3xl:gap-x-16 @3xl:gap-y-10">
            {BEATS.map((beat) => (
              <li key={beat.place}>
                <p
                  className="text-[12px] font-medium uppercase tracking-[0.16em] text-blue-300/80"
                  style={{ fontFamily: SANS }}
                >
                  {beat.place}
                </p>
                <p
                  className="mt-2 max-w-[16em] text-balance text-[clamp(26px,7.4cqw,32px)] leading-[1.06] text-white @3xl:text-[clamp(32px,3cqw,46px)]"
                  style={{ fontFamily: SERIF }}
                >
                  {beat.lines.join(" ")}
                </p>
                <p className="mt-2 max-w-sm text-sm text-[#A8B5D0]">{beat.description}</p>
              </li>
            ))}
          </ol>
          <div className="mt-8">
            <TrailButton label="Explore the Technology" href="/dashboard" />
          </div>
        </div>
      </div>
    </section>
  );
}

export function ForestPassageHero() {
  const reduce = useReducedMotion();
  const wrapRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const opened = useInView(stageRef, { once: true, amount: 0.35 });
  const [introDone, setIntroDone] = useState(false);
  const [index, setIndex] = useState(0);
  const sw = useMotionValue(1440);
  const sh = useMotionValue(900);
  const live = useMotionValue(0);

  const { scrollYProgress } = useScroll({ target: wrapRef, offset: ["start start", "end end"] });
  const progress = useSpring(scrollYProgress, {
    stiffness: 70,
    damping: 22,
    mass: 0.5,
    restDelta: 0.0002,
  });

  useMotionValueEvent(progress, "change", (p) => {
    const next = beatAt(p);
    setIndex((prev) => (prev === next ? prev : next));
  });

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      sw.set(entry.contentRect.width);
      sh.set(entry.contentRect.height);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [reduce, sw, sh]);

  const stageFrame = useTransform([progress, sw, sh, live], ([p, w, h, g]: number[]) => {
    const pan = panView(p, w, h);
    const view =
      g > 0
        ? (() => {
            const d = depthView(p, w, h).view;
            return {
              u0: pan.u0 + (d.u0 - pan.u0) * g,
              v0: pan.v0 + (d.v0 - pan.v0) * g,
              du: pan.du + (d.du - pan.du) * g,
              dv: pan.dv + (d.dv - pan.dv) * g,
            };
          })()
        : pan;
    return { p, w, h, bw: boxFor(w, h).bw, view };
  });

  useEffect(() => {
    if (!opened) return;
    const t = window.setTimeout(() => setIntroDone(true), 1400);
    return () => window.clearTimeout(t);
  }, [opened]);

  if (reduce) return <StillVersion wrapRef={wrapRef} />;

  const chrome = {
    initial: { opacity: 0 },
    animate: opened ? { opacity: 1 } : { opacity: 0 },
    transition: { duration: 0.9, delay: 0.7, ease: "easeOut" as const },
  };

  return (
    <section aria-label="How PsycheAI Works" className="relative w-full" style={{ background: NIGHT }}>
      <ScreenReaderBeats />
      <div ref={wrapRef} data-track className="relative h-[660vh] w-full">
        <div
          ref={stageRef}
          className="@container sticky top-0 h-[100svh] w-full overflow-hidden"
          style={{ background: NIGHT }}
        >
          <motion.div
            className="absolute inset-0"
            initial={{ opacity: 0, scale: 1.08 }}
            animate={opened ? { opacity: 1, scale: 1 } : { opacity: 0, scale: 1.08 }}
            transition={{
              opacity: { duration: 0.9, ease: "easeOut" },
              scale: { duration: 2, ease: EASE_OUT },
            }}
          >
            <DepthCamera progress={progress} stageRef={stageRef} sw={sw} sh={sh} live={live} />
            {FLOOR_MIST.map((wisp) => (
              <FloorMist key={`${wisp.u}-${wisp.v}`} wisp={wisp} frame={stageFrame} />
            ))}
          </motion.div>
          {CLOUDS.map((cloud) =>
            cloud.band === "mid" ? (
              <MistCloud key={cloud.from} cloud={cloud} progress={progress} />
            ) : null,
          )}
          <Shade />

          <div className="relative flex h-full flex-col justify-between">
            <motion.div {...chrome}>
              <TopBar />
            </motion.div>

            <div className="flex flex-col gap-7 px-5 pb-7 @3xl:px-12 @3xl:pb-12 @5xl:flex-row @5xl:items-end @5xl:justify-between @5xl:gap-12">
              <div className="grid min-h-[200px] @5xl:min-h-0">
                <AnimatePresence>
                  {opened ? (
                    <Lines
                      key={BEATS[index].place}
                      beat={BEATS[index]}
                      lead={introDone ? 0.36 : 0.6}
                      last={index === BEATS.length - 1}
                    />
                  ) : null}
                </AnimatePresence>
              </div>
              <motion.div {...chrome} className="shrink-0">
                <TrailLine progress={progress} index={index} />
              </motion.div>
            </div>
          </div>

          {CLOUDS.map((cloud) =>
            cloud.band === "near" ? (
              <MistCloud key={cloud.from} cloud={cloud} progress={progress} />
            ) : null,
          )}
        </div>
      </div>
    </section>
  );
}

export default ForestPassageHero;
