import Lenis from 'lenis';
export function mountMotion(root: HTMLElement) {
  const $ = (sel: string) => root.querySelector<HTMLElement>(sel)!;
  const header = $('header'),
    footer = $('footer');
  const closing = $('.close');
  const figure = $('figure');
  const headline = $('.intro');
  const library = $('#library');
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
    measure();
  };
  art.src = '/forge-hub/pines.webp';
  let lenis: Lenis | null;
  const steps = [...root.querySelectorAll<HTMLElement>('.stairs i')];
  const clamp = (v: number) => Math.max(0, Math.min(v, 1));
  const smooth = (v: number) => v * v * (3 - 2 * v);
  function measure() {
    ledge = Math.max(1, steps[3].offsetHeight - 1);
    update();
  }
  let ledge = 24;

  function update() {
    if (document.hidden) return;
    const h = innerHeight;
    const approach = h - footer.getBoundingClientRect().top;
    const remaining = document.documentElement.scrollHeight - scrollY - h;

    const box = closing.getBoundingClientRect();
    const still = reduced.matches;
    const exit = still ? 0 : clamp(1 - library.getBoundingClientRect().top / h);
    headline.style.transform = 'translateY(' + exit * h * 0.23 + 'px)';
    figure.style.transform =
      'translateY(' + exit * h * 0.48 + 'px) scale(' + (1 - exit * 0.16) + ')';
    const offset = clamp((h - box.top) / (h + box.height));
    closing.style.setProperty('--travel', String(still ? 0.5 : offset));
    steps.forEach((step, i) => {
      // The inverted lower steps have only their own visible height left to travel.
      const travel = i < 3 ? approach / 60 - i : 6 - i - remaining / ledge;
      const p = still ? 1 : smooth(clamp(travel));
      step.style.transform = 'translateY(' + -12 * (1 - p) + 'px)';
      step.style.opacity = String(p);
    });
  }
  function resetTilt() {
    figure.style.removeProperty('--pitch');
    figure.style.removeProperty('--yaw');
  }
  function tilt(e: PointerEvent) {
    if (reduced.matches || e.pointerType === 'touch') return;
    const rect = figure.getBoundingClientRect();
    figure.style.setProperty('--yaw', 8 * ((e.clientX - rect.left) / rect.width - 0.5) + 'deg');
    figure.style.setProperty('--pitch', -7 * ((e.clientY - rect.top) / rect.height - 0.5) + 'deg');
  }
  figure.addEventListener('pointermove', tilt);
  figure.addEventListener('pointerleave', resetTilt);
  const paper = root.querySelector<HTMLButtonElement>('.paper')!;
  let flight: AbortController | undefined;
  function cancelFlight() {
    flight?.abort();
    flight = undefined;
    paper.style.removeProperty('opacity');
    paper.removeAttribute('aria-busy');
  }
  function fly() {
    if (flight) return;
    if (reduced.matches) {
      root.querySelector<HTMLAnchorElement>('nav a[href="#library"]')?.click();
      return;
    }
    flight = new AbortController();
    const { signal } = flight;
    paper.setAttribute('aria-busy', 'true');
    for (const event of ['scroll', 'resize', 'pagehide'])
      window.addEventListener(event, cancelFlight, { signal });
    document.addEventListener('visibilitychange', cancelFlight, { signal });
    const finish = () => {
      if (!signal.aborted) cancelFlight();
    };
    import('./pages')
      .then(({ scatter }) => {
        if (!signal.aborted) scatter(paper, signal, finish);
      })
      .catch(finish);
  }
  paper.addEventListener('click', fly);
  function setup() {
    resetTilt();
    cancelFlight();
    lenis?.destroy();
    lenis = !reduced.matches ? new Lenis({ autoRaf: true, lerp: 0.1, anchors: false }) : null;
    update();
  }

  setup();
  reduced.addEventListener('change', setup);
  window.addEventListener('scroll', update, { passive: true });

  const observer = new ResizeObserver(measure);
  for (const target of [root, header, figure]) observer.observe(target);
  window.addEventListener('resize', measure);
  document.addEventListener('visibilitychange', measure);
  measure();
  function restore() {
    lenis?.scrollTo(scrollY, { immediate: true, force: true });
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
    update();
    if (lenis) lenis.scrollTo(target, { duration: 0.86, easing, immediate: keyboard });
    else target.scrollIntoView();
  }
  const results = $('#how-it-works');
  const easing = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
  let frame = 0;
  const numbers = Array.from(results.querySelectorAll<HTMLElement>('.measure'));
  const saved = numbers.map((n) => n.textContent!);
  const enter = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) {
        results.classList.remove('arrived');
        cancelAnimationFrame(frame);
        numbers.forEach((n, i) => (n.textContent = saved[i]));
      } else if (
        entry.intersectionRatio >= 0.16 &&
        !results.classList.contains('arrived') &&
        !reduced.matches
      ) {
        results.classList.add('arrived');
        const start = performance.now();
        function count(now: number) {
          const t = reduced.matches ? 1 : clamp((now - start - 320) / 1250);
          numbers.forEach(
            (n, i) =>
              (n.textContent = (Number(saved[i]) * (1 - (1 - t) ** 3)).toFixed(
                saved[i].split('.')[1]?.length ?? 0
              ))
          );
          if (t < 1) frame = requestAnimationFrame(count);
        }
        frame = requestAnimationFrame(count);
      }
    },
    { threshold: [0, 0.16] }
  );
  enter.observe(results);
  root.addEventListener('click', navigate);
  return () => {
    cancelFlight();
    paper.removeEventListener('click', fly);
    cancelAnimationFrame(frame);
    enter.disconnect();
    figure.removeEventListener('pointermove', tilt);
    figure.removeEventListener('pointerleave', resetTilt);
    art.onload = null;
    root.removeEventListener('click', navigate);
    observer.disconnect();
    window.removeEventListener('resize', measure);
    document.removeEventListener('visibilitychange', measure);
    reduced.removeEventListener('change', setup);
    window.removeEventListener('popstate', restore);
    window.removeEventListener('scroll', update);
    lenis?.destroy();
  };
}
