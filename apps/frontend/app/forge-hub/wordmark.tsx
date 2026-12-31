import { useEffect, useRef } from 'react';

// Adapted from the supplied Murmuration Wordmark. The sphere owns the sky.
export default function Wordmark({ footer = false }: { footer?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const visibilityThreshold = footer ? 0.54 : 0;
    let alive = true,
      visible = false,
      frame = 0,
      time = 0,
      last = 0;
    let pointerX = -1000,
      pointerY = -1000;
    let birds: { x: number; y: number; phase: number; vx: number; vy: number }[] = [];
    function seed() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h || !ctx) return;
      const ratio = Math.min(devicePixelRatio, 2);
      checkView();
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      const mask = document.createElement('canvas');
      mask.width = w;
      mask.height = h;
      const ink = mask.getContext('2d');
      if (!ink) return;
      ink.font =
        '500 ' +
        Math.min(w * (footer ? 0.187 : 0.158), h * (footer ? 0.65 : 0.55)) +
        'px Melodrama, Georgia, serif';
      ink.textAlign = 'center';
      ink.textBaseline = 'middle';
      ink.lineWidth = footer ? Math.max(1.6, w / 630) : 1;
      ink.fillText('Forge Hub', w / 2, h * (footer ? 0.58 : 0.49));
      ink.strokeText('Forge Hub', w / 2, h * (footer ? 0.58 : 0.49));
      const data = ink.getImageData(0, 0, w, h).data;
      const points: number[] = [];
      for (let i = 3; i < data.length; i += 4) if (data[i] > 100) points.push((i - 3) / 4);
      const count = Math.min(
        footer ? 7600 : 3600,
        Math.ceil(w * (footer ? 5.6 : 4)),
        points.length
      );
      birds = Array.from({ length: count }, (_, i) => {
        const p = points[Math.floor(((i + Math.random()) * points.length) / count)];
        return { x: p % w, y: Math.floor(p / w), phase: Math.random() * Math.PI * 2, vx: 0, vy: 0 };
      });
      if (footer && birds.length) canvas.dataset.staged = '';
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      refresh();
    }
    function draw(now: number) {
      if (!ctx) return;
      time += Math.max(0, Math.min(60, now - last)) / 1000;
      last = now;
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      const cycle = footer ? Math.min(2.4, time) : time % 10;
      const gather = Math.min(1, cycle / 2.4, (10 - cycle) / 2.4);
      const free = 1 - gather * gather * (3 - 2 * gather);
      let moving = !footer || free > 0;
      const rise = footer ? Math.max(76, Math.min(136, innerHeight * 0.11)) : 0;
      const flight = time * 2.5;
      ctx.strokeStyle = footer ? '#24201c' : 'rgba(255,200,111,' + (0.94 - 0.43 * free) + ')';
      ctx.lineWidth = Math.max(0.75, Math.min(footer ? Math.max(1.65, w / 925) : 1.65, w / 550));
      ctx.beginPath();
      const radius = Math.min(68, w * 0.09);
      for (const bird of birds) {
        const a = bird.phase + time * 0.84;
        const lane = bird.x / w;
        const step = Math.min(lane, 1 - lane);
        const edge = step < 0.12 ? 0 : step < 0.21 ? 0.32 : 0.64;
        let x, y;
        if (footer) {
          // Delay each wave so the tail is still in flight as the first letters land.
          const t = Math.min(1, Math.max(0, (cycle - lane * 0.46 - bird.phase * 0.046) / 1.64));
          const landed = t * t * (3 - 2 * t);
          const arc = Math.sin(Math.PI * landed);
          const curl = lane * 8 - flight;
          x =
            bird.x +
            arc *
              w *
              (0.15 * Math.sin(curl * 0.65) * Math.sin(Math.PI * lane) + 0.062 * Math.cos(a));
          const start = 5 + rise * edge;
          y =
            start +
            (bird.y - start) * landed +
            arc * h * (0.11 + 0.14 * Math.cos(curl) + 0.092 * Math.sin(a + curl));
        } else {
          x = bird.x + free * w * (0.18 * Math.sin(a) + 0.054 * Math.sin(3 * a + bird.y / h));
          y = bird.y + free * h * (0.19 * Math.cos(2 * a) + 0.14 * Math.sin(time * 2 + x * 0.012));
        }
        const dx = x - pointerX,
          dy = y - pointerY;
        const dist = Math.sqrt(dx * dx + dy * dy) + 0.01;
        const repel = footer && bird.phase < 4 ? 0 : Math.max(0, radius / dist - 1);
        bird.vx += (dx * repel - bird.vx) * 0.16;
        bird.vy += (dy * repel - bird.vy) * 0.16;
        if (
          footer &&
          (Math.abs(dx * repel - bird.vx) > 0.15 || Math.abs(dy * repel - bird.vy) > 0.15)
        )
          moving = true;
        const cx = x + bird.vx,
          cy = y + bird.vy;
        const span = ctx.lineWidth * (1.35 + free * (footer ? 0.22 : 1.35));
        const wing = span * 0.65 * Math.sin(11 * cycle + bird.phase);
        ctx.moveTo(cx - span, cy - wing);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx + span, cy - wing);
      }
      ctx.stroke();
      canvas.dataset.ready = '';
      frame = moving ? requestAnimationFrame(draw) : 0;
    }
    function refresh() {
      cancelAnimationFrame(frame);
      frame = 0;
      if (!footer || reduced.matches || !visible) delete canvas.dataset.ready;
      if (!alive || reduced.matches || document.hidden || !visible || !birds.length) return;
      last = performance.now();
      frame = requestAnimationFrame(draw);
    }
    const size = new ResizeObserver(seed);
    // Resizing and jumping to the footer can deliver an old intersection after layout.
    // Use the current bounds, and only wake the animation on a visibility change.
    function checkView() {
      const { top, bottom, height } = canvas.getBoundingClientRect();
      const amount = Math.min(innerHeight, bottom) - Math.max(0, top);
      const next = height > 0 && amount > Math.min(height, innerHeight) * visibilityThreshold;
      if (footer && amount <= 0) time = 0;
      if (visible === next) return;
      visible = next;
      refresh();
    }
    window.addEventListener('scroll', checkView, { passive: true });
    window.addEventListener('resize', checkView);
    const view = new IntersectionObserver(checkView, { threshold: [0, visibilityThreshold] });
    view.observe(canvas);
    document.fonts.ready.then(() => {
      if (alive) size.observe(canvas);
    });
    function move(e: PointerEvent) {
      if (e.pointerType === 'touch') return;
      const box = canvas.getBoundingClientRect();
      pointerX = e.clientX - box.left;
      pointerY = e.clientY - box.top;
      if (footer && !frame) refresh();
    }
    function reset() {
      pointerX = pointerY = -1000;
      if (footer && !frame) refresh();
    }
    canvas.addEventListener('pointermove', move);
    canvas.addEventListener('pointerleave', reset);
    document.addEventListener('visibilitychange', refresh);
    reduced.addEventListener('change', refresh);
    return () => {
      alive = false;
      cancelAnimationFrame(frame);
      size.disconnect();
      view.disconnect();
      window.removeEventListener('scroll', checkView);
      window.removeEventListener('resize', checkView);
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerleave', reset);
      document.removeEventListener('visibilitychange', refresh);
      reduced.removeEventListener('change', refresh);
    };
  }, [footer]);
  return (
    <div className={footer ? 'flock footerFlock' : 'flock'}>
      <canvas ref={ref} aria-hidden="true" />
      <span>Forge Hub</span>
    </div>
  );
}
