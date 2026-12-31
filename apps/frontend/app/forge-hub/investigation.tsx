import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Research } from './research';
import { AnswerBook } from './answer-book';
import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import { evidence } from './evidence';

gsap.registerPlugin(SplitText);

const passages = [
  'Ask in your own words.',
  'Find the original page.',
  'Even when the wording differs.',
  'Each citation names the PDF.',
  'Follow the citation to the original page.',
];

const questions = [
  'Tired of missing sources?',
  'Wrong citations?',
  'Invented answers?',
  'Data leakage?',
];

function libraryMotion(panel: HTMLElement) {
  const titles = panel.querySelectorAll('h2');
  const words = Array.from(
    titles,
    (line) => SplitText.create(line, { type: 'words', mask: 'words', aria: 'none' }).words
  );
  const photo = panel.querySelector('.photo')!;
  const frames = gsap
    .timeline({ paused: true })
    .fromTo(photo, { yPercent: -13 }, { yPercent: 0, duration: 1, ease: 'none' })
    .to(panel, { scale: 0.78, duration: 0.46, ease: 'power1.inOut' }, 1)
    .to(panel, { scale: 0.55, duration: 0.46, ease: 'power1.inOut' }, 1.46)
    .to(panel, { scale: 0.32, duration: 0.46, ease: 'power1.inOut' }, 1.92)
    .to(photo, { scale: 1.43, duration: 1.38, ease: 'none' }, 1)
    .fromTo(
      panel.querySelector('.viewfinder'),
      { opacity: 0 },
      { opacity: 1, duration: 0.62 },
      1.4
    );
  let current = -1;
  titles.forEach((title) => (title.style.visibility = 'hidden'));
  return (distance: number) => {
    frames.time(Math.max(0, distance + 1));
    const next =
      distance < -0.44 || distance > 2.4
        ? -1
        : Math.min(3, Math.max(0, Math.round(distance / 0.46)));
    if (next === current) return;
    const direction = next < current && current !== -1 ? -1 : 1;
    const previous = current;
    current = next;
    words.forEach((line, i) => {
      const title = titles[i];
      gsap.killTweensOf(line);
      if (i === previous && next >= 0) {
        gsap.to(line, {
          yPercent: -112 * direction,
          duration: 0.22,
          ease: 'power2.out',
          onComplete: () => {
            title.style.visibility = 'hidden';
          },
        });
      } else if (i !== next) {
        title.style.visibility = 'hidden';
      } else {
        title.style.visibility = 'visible';
        gsap.fromTo(
          line,
          { yPercent: direction * 110 },
          {
            yPercent: 0,
            duration: 0.73,
            stagger: { amount: 0.09 },
            ease: 'power3.out',
            overwrite: true,
          }
        );
      }
    });
  };
}

function Film({ stage, active }: { stage: number; active: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const film = useRef<ReturnType<typeof import('./film').mountFilm>>(undefined);
  const latest = useRef(stage);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    latest.current = stage;
    film.current?.show(stage);
  }, [stage]);
  useEffect(() => {
    if (!active) return;
    const el = canvas.current!;
    const media = matchMedia('(prefers-reduced-motion: reduce)');
    let mounted = true;
    function release() {
      film.current?.dispose();
      film.current = undefined;
      setReady(false);
    }
    async function prepare() {
      if (media.matches) return release();
      try {
        const images = ['/forge-hub/photos/pages-960.jpg', '/forge-hub/paper-light.webp'].map(
          (src) => {
            const image = new Image();
            image.src = src;
            return image;
          }
        );
        const [module] = await Promise.all([
          import('./film'),
          document.fonts.ready,
          ...images.map((img) => img.decode()),
        ]);
        if (!mounted || film.current || media.matches) return;
        film.current = module.mountFilm(el, latest.current, images);
        setReady(!!film.current);
      } catch {
        release();
      }
    }
    media.addEventListener('change', prepare);
    el.addEventListener('webglcontextlost', release);
    el.addEventListener('webglcontextrestored', prepare);
    void prepare();
    return () => {
      mounted = false;
      media.removeEventListener('change', prepare);
      el.removeEventListener('webglcontextlost', release);
      el.removeEventListener('webglcontextrestored', prepare);
      release();
    };
  }, [active]);
  return (
    <div className="film" aria-hidden="true">
      <canvas ref={canvas} data-ready={ready} />
      {!ready && (
        <span>
          {stage === 3 ? (
            <>
              <small>Citation guide · p. 2</small>
              {evidence.quote.join(' ')}
            </>
          ) : (
            (stage === 2
              ? evidence.shortlist
              : stage === 1
                ? evidence.keywords
                : evidence.meaning
            ).map(([label, phrase]) => (
              <div key={label}>
                <small>{label}</small>
                {phrase}
              </div>
            ))
          )}
        </span>
      )}
    </div>
  );
}

const stages = [
  [
    'Semantic search',
    'BGE-M3 · 1,024-dimensional embeddings',
    'BGE-M3 connects “forget the exact wording” with “even when the wording differs.”',
  ],
  [
    'Keyword search',
    'PostgreSQL full-text search',
    'The words “page” and “wording” point to passages in two different guides.',
  ],
  [
    'Rank fusion',
    'Weighted reciprocal rank fusion',
    'Both rankings feed one shortlist, weighted 60% for meaning and 40% for keywords.',
  ],
  [
    'Reranking',
    'Qwen3',
    'Qwen3 checks the passages against the full question and brings the page reference forward.',
  ],
];
function Inside({
  stage,
  select,
  active,
}: {
  stage: number;
  select: (index: number) => void;
  active: boolean;
}) {
  const [name, method, detail] = stages[stage];
  return (
    <div className="insideView">
      <div className="explanation">
        <h2>Inside Forge Hub</h2>
        <div key={stage} className="stepText" aria-live="polite">
          <h3>{name}</h3>
          <strong>{method}</strong>
          <p>{detail}</p>
        </div>
      </div>
      <Film stage={stage} active={active} />
      <div className="stepRail" role="group" aria-label="Retrieval stages">
        {stages.map(([title], i) => (
          <button key={title} aria-pressed={stage === i} onClick={() => select(i)}>
            <span>0{i + 1}</span>
            {title}
          </button>
        ))}
        <i style={{ transform: 'translateX(' + stage * 100 + '%)' }} />
      </div>
    </div>
  );
}
export function Investigation({ children }: { children: ReactNode }) {
  const [active, setActive] = useState(false);
  const [stage, select] = useState(0);
  const [spread, rememberSpread] = useState(0);
  const root = useRef<HTMLDivElement>(null);
  const inside = useRef<HTMLDivElement>(null);
  const edge = useRef<HTMLElement>(null);
  function chooseStage(index: number) {
    select(index);
    // Align subsequent wheel input with the chosen stage only while the scene is fully pinned.
    const section = inside.current!;
    const { top, bottom } = section.getBoundingClientRect();
    if (top <= 1 && bottom >= innerHeight && section.offsetHeight > innerHeight) {
      window.scrollBy({
        top: top + 0.62 * (index + 0.5) * innerHeight,
        behavior: 'instant',
      });
    }
  }
  useEffect(() => {
    const section = root.current!;
    const scene = section.parentElement!.querySelector<HTMLElement>('.living')!;
    const paper = scene.querySelector<HTMLElement>('.comparison')!;
    const film = inside.current!;
    const line = edge.current!;
    const filmFrame = film.querySelector<HTMLElement>('.living')!;
    const archive = scene.querySelector<HTMLElement>('.archiveIntro')!;
    const visible = new IntersectionObserver(([entry]) => setActive(entry.isIntersecting), {
      rootMargin: '75% 0px',
    });
    visible.observe(film);
    const mm = gsap.matchMedia();
    mm.add('(prefers-reduced-motion: no-preference)', () => {
      const library = libraryMotion(archive);
      // The book begins at exactly the bounds of the last library exposure.
      const reveal = gsap
        .timeline({ paused: true, defaults: { ease: 'power2.inOut' } })
        .fromTo(
          paper,
          { scale: 0.32, clipPath: 'inset(50% 0%)' },
          { clipPath: 'inset(0% 0%)', duration: 0.26 },
          0
        )
        .to(paper, { scale: 1, duration: 0.65 }, 0.17)
        .fromTo(
          paper.querySelector('.desk'),
          { rotationX: 16, scale: 0.84 },
          { rotationX: 0, scale: 1, duration: 0.64 },
          0.18
        )
        .to(paper.querySelector('.desk'), { scale: 0.82, rotationX: 9, duration: 0.88 }, 1.45);
      let last = -1;
      function sync() {
        const distance = -section.getBoundingClientRect().top / innerHeight;

        library(distance);
        const reading = (distance - 1.58) / 0.82;
        const bounds = film.getBoundingClientRect();
        const progress = -bounds.top / innerHeight;
        const release = gsap.utils.clamp(0, 1, 1 - bounds.bottom / innerHeight);
        filmFrame.style.transform = release
          ? `scale(${1 - 0.1 * release * release * (3 - 2 * release)})`
          : '';
        if (progress >= -1.6 && progress <= 0) {
          const reach = gsap.utils.clamp(0, 1, (progress + 0.94) / 0.6);
          line.style.setProperty('--reach', String(reach * reach * (3 - 2 * reach)));
        }
        // One timeline owns the book scale even when a link skips several poses.
        reveal.time(Math.max(0, distance - 1.58));
        const next = gsap.utils.clamp(0, 3, Math.floor(progress / 0.62));
        if (next !== last) {
          last = next;
          select(next);
        }
        const covered = reading >= 0.32;
        if (archive.hidden !== covered) archive.hidden = covered;
        const readingPaper = reading >= 0.7;
        if (paper.inert === readingPaper) paper.inert = !readingPaper;
      }
      sync();
      window.addEventListener('scroll', sync, { passive: true });
      window.addEventListener('resize', sync);
      return () => {
        window.removeEventListener('scroll', sync);
        window.removeEventListener('resize', sync);
        line.style.removeProperty('--reach');
        filmFrame.style.removeProperty('transform');
        archive.hidden = paper.inert = false;
        gsap.killTweensOf(archive.querySelectorAll('h2 div'));
        archive.querySelectorAll('h2').forEach((line) => line.style.removeProperty('visibility'));
      };
    });
    return () => {
      visible.disconnect();
      mm.revert();
    };
  }, []);
  return (
    <>
      <div className="journey">
        <div id="library" ref={root}>
          <div id="compare" tabIndex={-1} />
        </div>
        <div className="living">
          <a className="skip" href="#compare">
            Anatomy of an Answer
          </a>
          <div className="archiveIntro" aria-hidden="true">
            {children}

            <div className="viewfinder" />
            {questions.map((q) => (
              <h2 key={q}>{q}</h2>
            ))}
          </div>
          <AnswerBook spread={spread} onTurn={rememberSpread} />
        </div>
      </div>
      <div className="quietCut">
        <p>{passages[spread]}</p>
        <i ref={edge} aria-hidden="true" />
      </div>
      <div id="inside" ref={inside}>
        <div className="living">
          <Inside active={active} stage={stage} select={chooseStage} />
        </div>
      </div>
      <Research />
    </>
  );
}
