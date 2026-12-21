import { useEffect, useRef } from 'react';

// Adapted from the supplied Murmuration Wordmark. The sphere owns the sky.
export default function Wordmark() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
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
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      const mask = document.createElement('canvas');
      mask.width = w;
      mask.height = h;
      const ink = mask.getContext('2d');
      if (!ink) return;
      ink.font = '500 ' + Math.min(w * 0.158, h * 0.55) + 'px Melodrama, Georgia, serif';
      ink.textAlign = 'center';
      ink.textBaseline = 'middle';
      ink.lineWidth = 1;
      ink.fillText('Forge Hub', w / 2, h * 0.49);
      ink.strokeText('Forge Hub', w / 2, h * 0.49);
      const data = ink.getImageData(0, 0, w, h).data;
      const points: number[] = [];
      for (let i = 3; i < data.length; i += 4) if (data[i] > 100) points.push((i - 3) / 4);
      const count = Math.min(3600, Math.ceil(w * 4), points.length);
      birds = Array.from({ length: count }, (_, i) => {
        const p = points[Math.floor(((i + Math.random()) * points.length) / count)];
        return { x: p % w, y: Math.floor(p / w), phase: Math.random() * Math.PI * 2, vx: 0, vy: 0 };
      });
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      refresh();
    }
    function draw(now: number) {
      if (!ctx) return;
      time += Math.min(60, now - last) / 1000;
      last = now;
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      const cycle = time % 10;
      const gather = Math.min(1, cycle / 2.4, (10 - cycle) / 2.4);
      const free = 1 - gather * gather * (3 - 2 * gather);
      ctx.strokeStyle = 'rgba(255,200,111,' + (0.94 - 0.43 * free) + ')';
      ctx.lineWidth = Math.max(0.75, Math.min(1.65, w / 550));
      ctx.beginPath();
      const radius = Math.min(68, w * 0.09);
      for (const bird of birds) {
        const a = bird.phase + time * 0.84;
        const x = bird.x + free * w * (0.18 * Math.sin(a) + 0.054 * Math.sin(3 * a + bird.y / h));
        const y =
          bird.y + free * h * (0.19 * Math.cos(2 * a) + 0.14 * Math.sin(time * 2 + x * 0.012));
        const dx = x - pointerX,
          dy = y - pointerY;
        const dist = Math.sqrt(dx * dx + dy * dy) + 0.01;
        const repel = Math.max(0, radius / dist - 1);
        bird.vx += (dx * repel - bird.vx) * 0.16;
        bird.vy += (dy * repel - bird.vy) * 0.16;
        const cx = x + bird.vx,
          cy = y + bird.vy;
        const span = ctx.lineWidth * (1.35 + free * 1.35);
        const wing = span * 0.65 * Math.sin(11 * time + bird.phase);
        ctx.moveTo(cx - span, cy - wing);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx + span, cy - wing);
      }
      ctx.stroke();
      canvas.dataset.ready = '';
      frame = requestAnimationFrame(draw);
    }
    function refresh() {
      cancelAnimationFrame(frame);
      delete canvas.dataset.ready;
      if (!alive || reduced.matches || document.hidden || !visible || !birds.length) return;
      last = performance.now();
      frame = requestAnimationFrame(draw);
    }
    const size = new ResizeObserver(seed);
    const view = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      refresh();
    });
    view.observe(canvas);
    document.fonts.ready.then(() => {
      if (alive) size.observe(canvas);
    });
    function move(e: PointerEvent) {
      if (e.pointerType === 'touch') return;
      const box = canvas.getBoundingClientRect();
      pointerX = e.clientX - box.left;
      pointerY = e.clientY - box.top;
    }
    function reset() {
      pointerX = pointerY = -1000;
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
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerleave', reset);
      document.removeEventListener('visibilitychange', refresh);
      reduced.removeEventListener('change', refresh);
    };
  }, []);
  return (
    <div className="flock">
      <canvas ref={ref} aria-hidden="true" />
      <span>Forge Hub</span>
    </div>
  );
}
