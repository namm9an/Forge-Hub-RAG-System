const $ = (s) => document.querySelector(s);
const figure = $('figure'),
  source = $('#source'),
  cite = $('#cite'),
  action = $('.hero .action');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const art = new Image();
art.onload = () => {
  const canvas = $('.cover canvas'),
    ink = canvas.getContext('2d');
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
  const glass = $('.glass canvas').getContext('2d');
  glass.filter = 'blur(2px)';
  for (let rib = 0; rib < 20; rib++) {
    const x = rib * 24.75;
    glass.drawImage(canvas, 585 + x - 14, 0, 53, 1350, x - 2, 0, 29, 1350);
  }
  figure.classList.add('ready');
};
art.src = 'pines.webp';
cite.onclick = () => {
  cite.setAttribute('aria-pressed', 'true');
  source.classList.add('selected');
  $('#source span').textContent = 'Selected source 1';
  if (source.getBoundingClientRect().bottom > innerHeight)
    source.scrollIntoView({ block: 'center' });
};
let lenis,
  requested = location.hash === '#hero-image';
const steps = [...document.querySelectorAll('.stairs i')];
const clamp = (v) => Math.max(0, Math.min(v, 1));
const smooth = (v) => v * v * (3 - 2 * v);
function update() {
  const h = innerHeight;
  const approach = h - $('footer').getBoundingClientRect().top;
  const remaining = document.documentElement.scrollHeight - scrollY - h;
  const distance = $('.problem').getBoundingClientRect().top;
  const still = reduced.matches;
  const progress = clamp(scrollY / (0.9 * h));
  const reveal = requested ? 1 : still ? Number(progress > 0.28) : smooth(clamp(progress / 0.35));
  if ((action.hash === '#proof') !== requested) {
    action.href = requested ? '#proof' : '#hero-image';
    action.firstChild.textContent = requested ? 'Read the answer ' : 'Reveal the source ';
    action.lastChild.textContent = requested ? '↓' : '↗';
  }
  figure.classList.toggle('revealed', reveal === 1);
  figure.classList.toggle('scrolling', !requested);
  figure.style.setProperty('--advance', reveal);
  $('.pair').style.transform = still
    ? 'none'
    : 'scale(' + (0.92 + 0.08 * smooth(clamp((progress - 0.35) / 0.45))) + ')';
  $('.clips').style.transform = still
    ? 'none'
    : 'scale(' + (0.94 + 0.06 * smooth(clamp((0.85 * h - distance) / (0.55 * h)))) + ')';
  steps.forEach((step, i) => {
    const travel = i < 3 ? approach - i * 60 : 60 * (i - 2) - remaining;
    const p = still ? 1 : smooth(clamp(travel / 60));
    step.style.transform = 'translateY(' + -12 * (1 - p) + 'px)';
    step.style.opacity = p;
  });
}
function setup() {
  lenis?.destroy();
  lenis =
    !reduced.matches && window.Lenis
      ? new Lenis({ autoRaf: true, lerp: 0.1, anchors: false })
      : null;
  update();
}
setup();
reduced.addEventListener('change', setup);
window.addEventListener('popstate', () => {
  requested = location.hash === '#hero-image';
  update();
});
window.addEventListener('scroll', update, { passive: true });
new ResizeObserver(update).observe(document.body);
document.querySelectorAll('a[href^="#"]').forEach((a) =>
  a.addEventListener('click', (e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    const target = $(a.hash);
    if (!target) return;
    e.preventDefault();
    requested = target === figure;
    const pos = requested ? 0 : scrollY + target.getBoundingClientRect().top;
    if (location.hash !== a.hash) history.pushState(null, '', a.hash);
    if (!target.hasAttribute('tabindex')) target.tabIndex = -1;
    target.focus({ preventScroll: true });
    update();
    if (lenis) lenis.scrollTo(pos, { immediate: !e.detail });
    else window.scrollTo(0, pos);
  })
);
