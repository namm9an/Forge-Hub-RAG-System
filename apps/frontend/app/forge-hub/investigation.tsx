import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import { MoveHorizontal } from 'lucide-react';

gsap.registerPlugin(SplitText);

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

const notes = [
  {
    title: 'New locations',
    score: '71%',
    text: 'Accuracy fell to 71% at camera sites excluded from training.',
  },
  {
    title: 'Random split',
    score: '96%',
    text: 'Accuracy reached 96%. Training and test images came from the same cameras.',
  },
];
const question = 'Why did wildlife ID accuracy drop from 96% to 71%?';

function Sheet({ holdout }: { holdout: boolean }) {
  const note = notes[holdout ? 0 : 1];
  const [before, after] = note.text.split(note.score);
  return (
    <article className="revision" aria-hidden="true">
      <div className="letterhead">
        <span>Wildlife ID</span>
        <span>{holdout ? '02' : '01'} / Camera traps</span>
      </div>
      <div className="printPhoto">
        <div className="updatePhoto" />
      </div>
      <div className="letterBody" key={String(holdout)}>
        <div>{note.title}</div>
        <blockquote>
          {before}
          <mark>{note.score}</mark>
          {after}
        </blockquote>
      </div>
      <div className="revisionFoot">
        <span>Sample report</span>
        <span>{holdout ? 'Site holdout' : 'Image split'}</span>
      </div>
    </article>
  );
}

type ComparisonProps = { holdout: boolean; onChange: (value: boolean) => void };

function Comparison({ holdout, onChange }: ComparisonProps) {
  const desk = useRef<HTMLDivElement>(null);
  const range = useRef<HTMLInputElement>(null);
  const dragging = useRef(false);
  const previous = useRef(true);
  const cancelled = useRef(false);
  const settle = useRef<gsap.core.Tween | null>(null);
  function place(value: number) {
    desk.current!.style.setProperty('--seam', 6 + value * 0.88 + '%');
  }
  const choose = useCallback(
    (isHoldout: boolean) => {
      dragging.current = false;
      desk.current!.removeAttribute('data-held');
      const control = range.current!;
      const value = isHoldout ? 100 : 0;
      const position = {
        x: (parseFloat(desk.current!.style.getPropertyValue('--seam') || '94') - 6) / 0.88,
      };
      control.value = String(value);
      onChange(isHoldout);
      settle.current?.kill();
      settle.current = gsap.to(position, {
        x: value,
        duration: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 0.44,
        ease: 'power3.out',
        onUpdate: () => place(position.x),
      });
    },
    [onChange]
  );
  const cancel = useCallback(() => {
    if (!dragging.current) return;
    cancelled.current = true;
    choose(previous.current);
  }, [choose]);
  useEffect(() => {
    window.addEventListener('blur', cancel);
    window.addEventListener('wheel', cancel, { passive: true });
    return () => {
      settle.current?.kill();
      window.removeEventListener('blur', cancel);
      window.removeEventListener('wheel', cancel);
    };
  }, [cancel]);

  return (
    <div className="comparison" data-version={holdout ? 'holdout' : 'random'}>
      <div className="answerColumn">
        <h2>{question}</h2>
        <div className="answerMask" aria-live="polite" aria-atomic="true">
          <div className="scoreLine" key={String(holdout)}>
            {notes[holdout ? 0 : 1].score}
          </div>
          <p>
            {holdout
              ? 'The model had never seen these locations.'
              : 'The test reused training locations.'}
          </p>
        </div>
        <div className="sourceSwitch" aria-label="Compare sample documents" role="group">
          {[false, true].map((isHoldout, i) => (
            <button key={i} aria-pressed={holdout === isHoldout} onClick={() => choose(isHoldout)}>
              {notes[isHoldout ? 0 : 1].title}
            </button>
          ))}
        </div>
        <span className="assist">{notes[holdout ? 0 : 1].text}</span>
      </div>
      <div className="desk" ref={desk}>
        <div className="leaf">
          <Sheet holdout={holdout} />
          <div className="crease" aria-hidden="true">
            <span>
              <MoveHorizontal size={26} strokeWidth={1.4} />
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="100"
            defaultValue="100"
            ref={range}
            aria-label="Compare the random split with new locations"
            aria-valuetext={holdout ? 'New locations, 71% accuracy' : 'Random split, 96% accuracy'}
            onPointerDown={(e) => {
              if (!e.isPrimary || e.button !== 0) return;
              settle.current?.kill();
              previous.current = holdout;
              cancelled.current = false;
              dragging.current = true;
              desk.current!.setAttribute('data-held', '');
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onInput={(e) => {
              if (cancelled.current) {
                e.currentTarget.value = previous.current ? '100' : '0';
                return;
              }
              const value = e.currentTarget.valueAsNumber;
              if (dragging.current)
                desk.current!.style.setProperty('--bend', (50 - value) * 0.075 + 'deg');
              place(value);
              onChange(value >= 50);
            }}
            onPointerUp={(e) => {
              if (dragging.current) choose(e.currentTarget.valueAsNumber >= 50);
            }}
            onLostPointerCapture={cancel}
            onPointerCancel={cancel}
            onKeyDown={(e) => {
              if (e.key === 'Escape') cancel();
              if (
                ['ArrowLeft', 'ArrowDown', 'Home', 'ArrowRight', 'ArrowUp', 'End'].includes(e.key)
              ) {
                cancelled.current = false;
                e.preventDefault();
                choose(['ArrowRight', 'ArrowUp', 'End'].includes(e.key));
              }
            }}
          />
        </div>
      </div>
    </div>
  );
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
        const images = ['/forge-hub/photos/forest-960.jpg', '/forge-hub/pines.webp'].map((src) => {
          const image = new Image();
          image.src = src;
          return image;
        });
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
        <span>{['Unseen sites', '96% and 71%', 'Two reports', 'Same cameras'][stage]}</span>
      )}
    </div>
  );
}

const stages = [
  [
    'Semantic search',
    'BGE-M3 · 1,024-dimensional embeddings',
    'BGE-M3 connects “new locations” with “camera sites excluded from training.”',
  ],
  [
    'Keyword search',
    'PostgreSQL full-text search',
    'The scores 96% and 71% lead back to the two evaluation reports.',
  ],
  [
    'Rank fusion',
    'Weighted reciprocal rank fusion',
    'Both rankings feed one shortlist, weighted 60% for meaning and 40% for keywords.',
  ],
  [
    'Reranking',
    'Qwen3-Reranker-0.6B',
    'Qwen3 ranks passages by relevance. The key detail here is which camera sites the model had seen during training.',
  ],
];
function Inside({
  stage,
  select,
  active,
  holdout,
}: {
  stage: number;
  select: (index: number) => void;
  active: boolean;
  holdout: boolean;
}) {
  const [name, method, detail] = stages[stage];
  return (
    <div className="insideView">
      <div className="explanation">
        <h2>Inside Forge Hub</h2>
        <div key={stage} className="stepText" aria-live="polite">
          <h3>{name}</h3>
          <strong>{method}</strong>
          <p>
            {stage === 0 && !holdout
              ? 'BGE-M3 connects “familiar locations” with “the same cameras.”'
              : detail}
          </p>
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
  const [holdout, setHoldout] = useState(true);
  const [active, setActive] = useState(false);
  const [stage, select] = useState(0);
  const root = useRef<HTMLElement>(null);
  function chooseStage(index: number) {
    select(index);
    // Align subsequent wheel input with the chosen stage only while the scene is fully pinned.
    const section = root.current!;
    const { top, bottom } = section.getBoundingClientRect();
    if (top <= -3.85 * innerHeight + 1 && bottom >= innerHeight) {
      window.scrollBy({
        top: top + (3.85 + 0.62 * (index + 0.5)) * innerHeight,
        behavior: 'instant',
      });
    }
  }
  useEffect(() => {
    const section = root.current!;
    const scene = section.querySelector<HTMLElement>('.living')!;
    const paper = scene.querySelector<HTMLElement>('.comparison')!;
    const behind = scene.querySelector<HTMLElement>('.insideView')!;
    const archive = scene.querySelector<HTMLElement>('.archiveIntro')!;
    const visible = new IntersectionObserver(([entry]) => setActive(entry.isIntersecting), {
      rootMargin: '75% 0px',
    });
    visible.observe(section);
    const mm = gsap.matchMedia();
    mm.add('(prefers-reduced-motion: no-preference)', () => {
      const library = libraryMotion(archive);
      // The report begins at exactly the bounds of the last library exposure.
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
        .to(paper, { scale: 0.32, duration: 0.43 }, 1.45)
        .fromTo(
          behind,
          { scale: 0.32, clipPath: 'inset(50% 0%)' },
          { clipPath: 'inset(0% 0%)', duration: 0.2 },
          1.81
        )
        .to(behind, { scale: 1, duration: 0.44 }, 1.83);
      let last = -1;
      function sync() {
        const distance = -section.getBoundingClientRect().top / innerHeight;
        library(distance);
        const reading = (distance - 1.58) / 0.82;
        const progress = (distance - 3.03) / 0.82;
        // One timeline owns the report scale even when a link skips several poses.
        reveal.time(Math.max(0, distance - 1.58));
        const next = gsap.utils.clamp(0, 3, Math.floor((distance - 3.85) / 0.62));
        if (next !== last) {
          last = next;
          select(next);
        }
        const covered = reading >= 0.32;
        const beforeInside = progress <= 0;
        const insideCoversPaper = progress >= 0.69;
        if (paper.hidden !== insideCoversPaper) paper.hidden = insideCoversPaper;
        if (archive.hidden !== covered) archive.hidden = covered;
        if (behind.hidden !== beforeInside) behind.hidden = beforeInside;
        const readingPaper = reading >= 0.7 && progress <= 0.22;
        if (paper.inert === readingPaper) paper.inert = !readingPaper;
        const readingInside = progress >= 0.82;
        if (behind.inert === readingInside) behind.inert = !readingInside;
      }
      sync();
      window.addEventListener('scroll', sync, { passive: true });
      window.addEventListener('resize', sync);
      return () => {
        window.removeEventListener('scroll', sync);
        window.removeEventListener('resize', sync);
        paper.hidden = behind.hidden = archive.hidden = paper.inert = behind.inert = false;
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
    <section id="library" ref={root} aria-label="Wildlife classifier evaluation example">
      <div id="compare" tabIndex={-1} />
      <div id="inside" />
      <div className="living">
        <a className="skip" href="#compare">
          Compare reports
        </a>
        <div className="archiveIntro" aria-hidden="true">
          {children}
          <div className="viewfinder" />
          {questions.map((q) => (
            <h2 key={q}>{q}</h2>
          ))}
        </div>
        <Comparison holdout={holdout} onChange={setHoldout} />
        <a className="skip" href="#inside">
          Inside Forge Hub
        </a>
        <Inside active={active} holdout={holdout} stage={stage} select={chooseStage} />
      </div>
    </section>
  );
}
