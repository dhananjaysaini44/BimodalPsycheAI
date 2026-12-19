"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";

export type ZoomPhoto = { src: string; alt: string };

type Props = {
  /** The first photo is the one you fly into; up to twelve more float around it at different depths. */
  items: ZoomPhoto[];
  /** The headline, hung just in front of you above the middle photo; its words part as you pass between them. */
  headline: string;
  /** Shown over the first photo once it fills the screen. */
  children?: ReactNode;
  /** How much page scroll the flight takes, in screen heights. */
  length?: number;
  className?: string;
};

const P = 1000;
const START = P - P / 0.2;
const SLOTS = Array.from({ length: 12 }, (_, i) => {
  const d = 0.12 + i * 0.054;
  const reach = -START / P;
  const r = Math.max(0.17, (0.6 * (1 + reach * 0.05)) / (1 + reach * d));
  const a = i * 2.39996 + 0.6;
  return { x: Math.cos(a) * r, y: Math.sin(a) * r * 0.9, s: 0.12 - i * 0.0045, d };
});
const RADIUS = 10;
const QMAX = 2;
const FLIGHT = 0.9;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const out = (t: number) => 1 - (1 - t) ** 4;
const IN = { hero: 1.6, from: 0.25, gap: 0.08, photo: 1.7, words: 0.55, wordGap: 0.09, word: 1.2, hint: 1.6 };
const IN_END = Math.max(IN.from + 11 * IN.gap + IN.photo, IN.words + 2 * IN.wordGap + IN.word, IN.hint + 0.8);

export function ZoomThrough({ items, headline, children, length = 3, className = "" }: Props) {
  const host = useRef<HTMLElement>(null);
  const hero = useRef<HTMLDivElement>(null);
  const words = useRef<(HTMLSpanElement | null)[]>([]);
  const title = useRef<HTMLHeadingElement>(null);
  const hint = useRef<HTMLParagraphElement>(null);
  const floats = useRef<(HTMLDivElement | null)[]>([]);
  const [arrived, setArrived] = useState(false);
  const parts = headline.split(" ");

  useEffect(() => {
    const el = host.current!;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let p = 0;
    let frame = 0;
    let landed = false;
    let sized = 0;
    let then = performance.now();
    const look = { x: 0, y: 0, sx: 0, sy: 0 };
    const onMove = (e: PointerEvent) => {
      look.x = (e.clientX / window.innerWidth) * 2 - 1;
      look.y = (e.clientY / window.innerHeight) * 2 - 1;
      wake();
    };
    let onScreen = false;
    let running = false;
    const wake = () => {
      if (running || !onScreen) return;
      running = true;
      then = performance.now();
      frame = requestAnimationFrame(tick);
    };
    window.addEventListener("pointermove", onMove);
    addEventListener("scroll", wake, { passive: true });
    addEventListener("resize", wake);
    const io = new IntersectionObserver(([e]) => {
      onScreen = e.isIntersecting;
      wake();
    });
    io.observe(el);
    const t0 = performance.now();
    let begin = reduced ? 0 : Infinity;
    let skip = reduced;
    const imgs = [...el.querySelectorAll("img")];
    Promise.race([
      Promise.all(imgs.map((img) => img.decode().catch(() => undefined))),
      new Promise((r) => setTimeout(r, 1500)),
    ]).then(() => {
      if (begin === Infinity) begin = performance.now();
      wake();
    });

    function tick() {
      if (!onScreen || !hero.current || !title.current || !hint.current) {
        running = false;
        return;
      }
      const now = performance.now();
      const dt = Math.min(0.05, (now - then) / 1000);
      then = now;
      const b = el.getBoundingClientRect();
      const w = window.innerWidth;
      const h = window.innerHeight;
      const target = clamp(-b.top / Math.max(1, b.height - h), 0, 1);
      p = reduced || Math.abs(target - p) > 0.5 || Math.abs(target - p) < 0.0001 ? target : p + (target - p) * (1 - Math.exp(-dt * 7));
      const fp = clamp(p / FLIGHT, 0, 1);
      const k = fp * 0.8 + ease(fp) * 0.2;
      const move = -START * k;
      const f = 1 - Math.exp(-dt * 3);
      look.sx += (look.x - look.sx) * f;
      look.sy += (look.y - look.sy) * f;
      if (Math.abs(look.x - look.sx) < 0.001 && Math.abs(look.y - look.sy) < 0.001) {
        look.sx = look.x;
        look.sy = look.y;
      }
      let drifting = false;
      const idle = (now - t0) / 1000;
      if (!skip && begin === Infinity && target > 0.02) skip = true;
      const since = skip ? 1e3 : Math.max(0, (now - begin) / 1000);
      const entering = since < IN_END;
      const step = (delay: number, dur: number) => out(clamp((since - delay) / dur, 0, 1));

      const heroIn = step(0, IN.hero);
      const hz = START + move - (1 - heroIn) * P * 4;
      const near0 = P / (P - (START + move));
      const radius = RADIUS * clamp((1 - near0) / 0.15, 0, 1);
      const hs = P / (P - hz);
      hero.current!.style.transform = `translate(-50%, -50%) scale(${hs.toFixed(5)})`;
      hero.current!.style.borderRadius = `${(radius / hs).toFixed(2)}px`;
      hero.current!.style.opacity = clamp(heroIn * 3, 0, 1).toFixed(3);

      const z0 = -260;
      const tz = z0 + move;
      const near = P / Math.max(1, P - tz);
      const lift = -h * 0.27 * ((P - z0) / P) * near;
      title.current!.style.transform = `translate(-50%, calc(-50% + ${lift.toFixed(1)}px)) scale(${near.toFixed(4)})`;
      title.current!.style.opacity = (1 - clamp((tz - P * 0.15) / (P * 0.45), 0, 1)).toFixed(3);
      const spread = (near - P / (P - z0)) * w * 0.16;
      words.current.forEach((node, i) => {
        if (!node) return;
        const side = parts.length === 1 ? 0 : (i / (parts.length - 1)) * 2 - 1;
        const rise = 1 - step(IN.words + i * IN.wordGap, IN.word);
        node.style.transform = `translate(${(side * spread).toFixed(1)}px, ${(rise * 0.6).toFixed(3)}em)`;
        node.style.opacity = clamp(1 - rise * 1.4, 0, 1).toFixed(3);
      });
      hint.current!.style.opacity = (0.75 * step(IN.hint, 0.8) * (1 - clamp(p / 0.04, 0, 1))).toFixed(3);

      floats.current.forEach((node, i) => {
        if (!node) return;
        const s = SLOTS[i % SLOTS.length];
        const sz = START * s.d;
        const arrive = step(IN.from + i * IN.gap, IN.photo);
        const back = (1 - arrive) * P * 1.5;
        const z = sz + move - back;
        const grow = (P - sz) / P;
        const drift = reduced ? 0 : Math.sin(idle * 0.5 + i * 1.7) * 6;
        const depth = clamp(1.6 - s.d, 0.2, 1.4);
        const px = -look.sx * 28 * depth * grow;
        const py = -look.sy * 18 * depth * grow;
        const q = P / (P - Math.min(z, P * 0.95));
        node.style.transform = `translate(-50%, -50%) translate(${((s.x * w * grow + px) * q).toFixed(1)}px, ${((s.y * h * grow + py + drift * grow) * q).toFixed(1)}px) scale(${(q / QMAX).toFixed(5)})`;
        if (sized !== w) {
          node.style.width = `${(s.s * w * grow * (w < 640 ? 1.9 : 1) * QMAX).toFixed(1)}px`;
          node.style.borderRadius = `${(RADIUS * grow * QMAX).toFixed(2)}px`;
        }
        const fog = clamp((z + back + P * 1.35) / (P * 0.5), 0, 1) * clamp(arrive * 4, 0, 1);
        node.style.opacity = (fog * (1 - clamp((z - P * 0.25) / (P * 0.3), 0, 1))).toFixed(3);
        node.style.visibility = z > P * 0.55 || fog === 0 ? "hidden" : "";
        if (!reduced && z < P * 0.55 && fog > 0) drifting = true;
      });
      sized = w;

      if (!landed && fp > 0.999) {
        landed = true;
        setArrived(true);
      } else if (landed && fp < 0.99) {
        landed = false;
        setArrived(false);
      }
      if (!drifting && !entering && p === target && look.sx === look.x && look.sy === look.y) {
        running = false;
        return;
      }
      frame = requestAnimationFrame(tick);
    }
    return () => {
      cancelAnimationFrame(frame);
      io.disconnect();
      window.removeEventListener("pointermove", onMove);
      removeEventListener("scroll", wake);
      removeEventListener("resize", wake);
    };
  }, [items, parts.length]);

  return (
    <section ref={host} className={`relative ${className}`} style={{ height: `${(length + 1) * 100}svh` }}>
      <div className="sticky top-0 h-svh overflow-hidden">
        <div className="absolute inset-0 isolate">
          {items.slice(1, SLOTS.length + 1).map((it, i) => (
            <div
              key={i}
              ref={(el) => {
                floats.current[i] = el;
              }}
              className="absolute top-1/2 left-1/2 aspect-[4/5] overflow-hidden will-change-transform shadow-xl"
              style={{ opacity: 0, zIndex: SLOTS.length - i + 1 }}
            >
              <video
                src={it.src}
                aria-label={it.alt}
                autoPlay
                loop
                muted
                playsInline
                preload="metadata"
                className="size-full object-cover"
              />
            </div>
          ))}
          <div ref={hero} className="absolute top-1/2 left-1/2 z-0 h-svh w-screen overflow-hidden will-change-transform" style={{ opacity: 0 }}>
            <video
              src={items[0].src}
              aria-label={items[0].alt}
              autoPlay
              loop
              muted
              playsInline
              preload="auto"
              className="zoom-out-bg size-full object-cover"
            />
            <div className="pointer-events-none absolute inset-0 bg-[#F2EDE7]/25" />
          </div>
        </div>
        <h2
          ref={title}
          aria-label={headline}
          className="pointer-events-none absolute top-1/2 left-1/2 z-[5] w-[92vw] text-center text-[clamp(3rem,10vw,9.5rem)] leading-[0.9] font-semibold tracking-[-0.05em] whitespace-nowrap will-change-transform"
        >
          {parts.map((word, i) => (
            <span
              key={i}
              aria-hidden="true"
              ref={(el) => {
                words.current[i] = el;
              }}
              className="inline-block will-change-transform"
              style={{ opacity: 0 }}
            >
              {word}
              {i < parts.length - 1 ? "\u00a0" : null}
            </span>
          ))}
        </h2>
        <p ref={hint} aria-hidden="true" className="pointer-events-none absolute bottom-[5vh] left-1/2 z-[5] -translate-x-1/2 text-[13px] font-medium" style={{ opacity: 0 }}>
          Scroll
        </p>
        <div data-arrived={arrived} className="zoom-outro pointer-events-none absolute inset-0 z-10 [&_a,&_button]:pointer-events-auto">
          {children}
        </div>
        <style>{`
          .zoom-out-bg { animation: psyche-zoom-out 28s cubic-bezier(0.22, 1, 0.36, 1) infinite alternate; }
          @keyframes psyche-zoom-out { from { transform: scale(1.18); } to { transform: scale(1); } }
          .zoom-outro { opacity: 0; transition: opacity 0.18s cubic-bezier(0.22, 1, 0.36, 1); }
          .zoom-outro[data-arrived="true"] { opacity: 1; transition-duration: 0.6s; }
          .zoom-outro :is(h1, h2, h3, p, a, button) { transform: translateY(24px); opacity: 0; transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.18s cubic-bezier(0.22, 1, 0.36, 1); }
          .zoom-outro[data-arrived="true"] :is(h1, h2, h3, p, a, button) { transform: none; opacity: 1; transition: transform 1.1s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.9s cubic-bezier(0.16, 1, 0.3, 1); }
          .zoom-outro[data-arrived="true"] :is(p) { transition-delay: 0.12s; }
          .zoom-outro[data-arrived="true"] :is(a, button) { transition-delay: 0.22s; }
          @media (prefers-reduced-motion: reduce) { .zoom-out-bg { animation: none !important; } .zoom-outro, .zoom-outro * { transition: none !important; } }
        `}</style>
      </div>
    </section>
  );
}

export default ZoomThrough;
