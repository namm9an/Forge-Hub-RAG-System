'use client';
import { useEffect, useRef } from 'react';
import { cn } from '@/lib/utils';

type MagneticTextProps = { text: string; hoverText?: string; className?: string };

export function MagneticText({ text, hoverText = text, className }: MagneticTextProps) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const media = matchMedia(
      '(hover:hover) and (pointer:fine) and (prefers-reduced-motion:no-preference)'
    );
    let frame = 0,
      x = 0,
      y = 0,
      tx = 0,
      ty = 0;
    function animate() {
      x += (tx - x) * 0.15;
      y += (ty - y) * 0.15;
      el.style.setProperty('--x', x + 'px');
      el.style.setProperty('--y', y + 'px');
      frame = Math.abs(tx - x) + Math.abs(ty - y) > 0.1 ? requestAnimationFrame(animate) : 0;
    }
    function move(e: PointerEvent) {
      if (!media.matches || e.pointerType === 'touch') return;
      const box = el.getBoundingClientRect();
      el.style.setProperty('--word-width', box.width + 'px');
      el.style.setProperty('--word-height', box.height + 'px');
      tx = e.clientX - box.left;
      ty = e.clientY - box.top;
      if (!el.hasAttribute('data-active')) {
        x = tx;
        y = ty;
        el.setAttribute('data-active', '');
      }
      if (!frame) animate();
    }
    function leave() {
      el.removeAttribute('data-active');
      cancelAnimationFrame(frame);
      frame = 0;
    }
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerenter', move);
    el.addEventListener('pointerleave', leave);
    el.addEventListener('pointercancel', leave);
    media.addEventListener('change', leave);
    return () => {
      leave();
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerenter', move);
      el.removeEventListener('pointerleave', leave);
      el.removeEventListener('pointercancel', leave);
      media.removeEventListener('change', leave);
    };
  }, []);
  return (
    <span
      ref={ref}
      className={cn('magnetic relative inline-flex items-center justify-center', className)}
    >
      {text}
      <span
        aria-hidden="true"
        className="lens absolute pointer-events-none rounded-full overflow-hidden bg-foreground"
      >
        <span className="absolute whitespace-nowrap text-background">{hoverText}</span>
      </span>
    </span>
  );
}
