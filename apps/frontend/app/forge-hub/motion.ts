import { mountGlass } from './glass';
import Lenis from 'lenis';
export function mountMotion(root: HTMLElement) {
  const $ = (sel: string) => root.querySelector<HTMLElement>(sel)!;
  const header = $('header'),
    footer = $('footer');
  const hero = $('#start');
  const glass = mountGlass($('.pane'));
  const closing = $('.close');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let lenis: Lenis | null;
  const steps = [...root.querySelectorAll<HTMLElement>('.stairs i')];
  const clamp = (v: number) => Math.max(0, Math.min(v, 1));
  const smooth = (v: number) => v * v * (3 - 2 * v);
  function update() {
    if (document.hidden) return;
    const h = innerHeight;
    const approach = h - footer.getBoundingClientRect().top;
    const remaining = document.documentElement.scrollHeight - scrollY - h;

    const box = closing.getBoundingClientRect();
    const still = reduced.matches;
    const travel = still ? 0 : clamp(-hero.getBoundingClientRect().top / h);
    glass.seek(travel);
    hero.style.setProperty('--drift', travel * 18 + 'svh');
    const opening = still ? 1 : smooth(clamp((h - box.top) / (h * 0.84)));
    closing.style.setProperty('--open', String(opening));
    steps.forEach((step, i) => {
      const travel =
        i < 3 ? (approach / h + 0.15) * 5 - i * 0.27 : 1 - remaining / (h * 0.14) + (5 - i) * 0.26;
      step.style.transform = 'scaleY(' + (still ? 1 : smooth(clamp(travel))) + ')';
    });
  }
  function setup() {
    lenis?.destroy();
    lenis = !reduced.matches ? new Lenis({ autoRaf: true, lerp: 0.1, anchors: false }) : null;
    update();
  }

  setup();
  reduced.addEventListener('change', setup);
  window.addEventListener('scroll', update, { passive: true });

  const observer = new ResizeObserver(update);
  for (const target of [root, header]) observer.observe(target);
  window.addEventListener('resize', update);
  document.addEventListener('visibilitychange', update);
  update();
  function restore() {
    lenis?.reset();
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
    const keyboard = !e.detail;
    if (location.hash !== a.hash) history.pushState(null, '', a.hash);
    if (!target.hasAttribute('tabindex')) target.tabIndex = -1;
    target.focus({ preventScroll: true });
    // Keyboard focus may have scrolled the header into view before Lenis saw the event.
    restore();
    if (lenis) lenis.scrollTo(target, { duration: 0.86, easing, immediate: keyboard });
    else target.scrollIntoView();
  }
  const easing = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
  root.addEventListener('click', navigate);
  return () => {
    glass.dispose();
    root.removeEventListener('click', navigate);
    observer.disconnect();
    window.removeEventListener('resize', update);
    document.removeEventListener('visibilitychange', update);
    reduced.removeEventListener('change', setup);
    window.removeEventListener('popstate', restore);
    window.removeEventListener('scroll', update);
    lenis?.destroy();
  };
}
