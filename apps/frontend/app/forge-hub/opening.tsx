'use client';
import { useEffect, useRef, useState } from 'react';
import { Volume2, VolumeX } from 'lucide-react';

export default function Opening() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const surface = canvas.current!;
    let mounted = true,
      dispose: (() => void) | undefined;
    import('./sphere')
      .then(({ mountSphere }) => {
        if (mounted) dispose = mountSphere(surface);
      })
      .catch(() => {
        surface.removeAttribute('data-ready');
      });
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const player = audio.current!;
    function scroll() {
      const y = Math.min(1, Math.max(0, scrollY / innerHeight));
      if (!reduced.matches) {
        surface.style.transform = 'translateY(' + y * 42 + '%)';
        surface.style.opacity = String(1 - y * y);
      } else {
        surface.style.transform = '';
        surface.style.opacity = '';
      }
      player.volume = 0.26 * (1 - y);
      if (y === 1 && !player.paused) player.pause();
    }
    function hide() {
      if (document.hidden) player.pause();
    }
    document.addEventListener('visibilitychange', hide);
    window.addEventListener('scroll', scroll, { passive: true });
    reduced.addEventListener('change', scroll);
    window.addEventListener('resize', scroll);
    scroll();
    return () => {
      mounted = false;
      dispose?.();
      reduced.removeEventListener('change', scroll);
      window.removeEventListener('resize', scroll);
      player.pause();
      window.removeEventListener('scroll', scroll);
      document.removeEventListener('visibilitychange', hide);
    };
  }, []);
  async function toggle() {
    const player = audio.current!;
    if (!player.paused) {
      player.pause();
      return;
    }
    setFailed(false);
    try {
      await player.play();
    } catch {
      setFailed(true);
    }
  }
  return (
    <div className="opening relative isolate h-[100svh] overflow-hidden">
      <canvas
        ref={canvas}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full"
      />
      <audio
        ref={audio}
        loop
        preload="none"
        src={process.env.NEXT_PUBLIC_INTRO_AUDIO}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
      />
      {process.env.NEXT_PUBLIC_INTRO_AUDIO && (
        <button
          type="button"
          aria-label={playing ? 'Mute music' : 'Play music'}
          onClick={toggle}
          className="absolute bottom-8 right-8 inline-flex h-11 w-11 items-center justify-center rounded-full transition-transform hover:scale-110 active:scale-95 motion-reduce:transition-none"
        >
          {playing ? (
            <Volume2 size={20} strokeWidth={1.5} />
          ) : (
            <VolumeX size={20} strokeWidth={1.5} />
          )}
        </button>
      )}
      {failed && (
        <span role="status" className="absolute bottom-10 right-24">
          Audio unavailable
        </span>
      )}
    </div>
  );
}
