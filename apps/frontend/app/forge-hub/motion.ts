import Lenis from 'lenis';
export function mountMotion(root: HTMLElement, setRevealed: (v: boolean) => void) {
  const $ = (sel: string) => root.querySelector<HTMLElement>(sel)!;
  const header = $('header'),
    footer = $('footer'),
    problem = $('.problem'),
    pair = $('.pair'),
    clips = $('.clips');
  const figure = $('figure');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const art = new Image();
  art.onload = () => {
    const canvas = root.querySelector<HTMLCanvasElement>('.cover canvas')!,
      ink = canvas.getContext('2d')!;
    ink.filter = 'grayscale(1) contrast(1.38) brightness(1.1)';
    ink.drawImage(art, 430, 85, 1080, 1130, 0, 0, 1080, 1350);
    ink.filter = 'none';
    ink.globalCompositeOperation = 'multiply';
    ink.fillStyle = '#eae7dc';
    ink.fillRect(0, 0, 1080, 1350);
    ink.globalCompositeOperation = 'source-over';
    const mist = ink.createLinearGradient(0, 0, 0, 1350);
    for (const [at, alpha] of [
      [0, 1],
      [0.16, 0.94],
      [0.38, 0.03],
      [0.75, 0],
      [1, 0.75],
    ])
      mist.addColorStop(at, 'rgba(234,231,220,' + alpha + ')');
    ink.fillStyle = mist;
    ink.fillRect(0, 0, 1080, 1350);
    const glass = root.querySelector<HTMLCanvasElement>('.glass canvas')!.getContext('2d')!;
    glass.filter = 'blur(2px)';
    for (let rib = 0; rib < 20; rib++) {
      const x = rib * 24.75;
      glass.drawImage(canvas, 585 + x - 14, 0, 53, 1350, x - 2, 0, 29, 1350);
    }
    figure.classList.add('ready');
  };
  art.src = '/forge-hub/pines.webp';
  let lenis: Lenis | null,
    requested = location.hash === '#hero-image';
  const steps = [...root.querySelectorAll<HTMLElement>('.stairs i')];
  const clamp = (v: number) => Math.max(0, Math.min(v, 1));
  const smooth = (v: number) => v * v * (3 - 2 * v);
  function update() {
    const h = innerHeight;
    const approach = h - footer.getBoundingClientRect().top;
    const remaining = document.documentElement.scrollHeight - scrollY - h;
    const distance = problem.getBoundingClientRect().top;
    const still = reduced.matches;
    const progress = clamp(-header.getBoundingClientRect().top / (0.9 * h));
    const reveal = requested ? 1 : still ? Number(progress > 0.28) : smooth(clamp(progress / 0.35));
    figure.classList.toggle('revealed', reveal === 1);
    figure.classList.toggle('scrolling', !requested);
    figure.style.setProperty('--advance', String(reveal));
    pair.style.transform = still
      ? 'none'
      : 'scale(' + (0.92 + 0.08 * smooth(clamp((progress - 0.35) / 0.45))) + ')';
    clips.style.transform = still
      ? 'none'
      : 'scale(' + (0.94 + 0.06 * smooth(clamp((0.85 * h - distance) / (0.55 * h)))) + ')';
    steps.forEach((step, i) => {
      const travel = i < 3 ? approach - i * 60 : 60 * (i - 2) - remaining;
      const p = still ? 1 : smooth(clamp(travel / 60));
      step.style.transform = 'translateY(' + -12 * (1 - p) + 'px)';
      step.style.opacity = String(p);
    });
  }
  function setup() {
    lenis?.destroy();
    lenis = !reduced.matches ? new Lenis({ autoRaf: true, lerp: 0.1, anchors: false }) : null;
    update();
  }
  setRevealed(requested);
  setup();
  reduced.addEventListener('change', setup);
  window.addEventListener('scroll', update, { passive: true });

  const observer = new ResizeObserver(update);
  observer.observe(root);
  function restore() {
    requested = location.hash === '#hero-image';
    setRevealed(requested);
    update();
  }
  window.addEventListener('popstate', restore);
  function navigate(e: MouseEvent) {
    const a =
      e.target instanceof Element ? e.target.closest<HTMLAnchorElement>('a[href^="#"]') : null;
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.defaultPrevented) return;
    const target = document.getElementById(a.hash.slice(1));
    if (!target) return;
    e.preventDefault();
    requested = target === figure;
    setRevealed(requested);
    const pos = requested ? header : target;
    if (location.hash !== a.hash) history.pushState(null, '', a.hash);
    if (!target.hasAttribute('tabindex')) target.tabIndex = -1;
    target.focus({ preventScroll: true });
    update();
    if (lenis) lenis.scrollTo(pos, { immediate: !e.detail });
    else pos.scrollIntoView();
  }
  root.addEventListener('click', navigate);
  return () => {
    art.onload = null;
    root.removeEventListener('click', navigate);
    observer.disconnect();
    reduced.removeEventListener('change', setup);
    window.removeEventListener('popstate', restore);
    window.removeEventListener('scroll', update);
    lenis?.destroy();
  };
}
