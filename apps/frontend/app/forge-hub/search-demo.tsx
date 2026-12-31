import { useEffect, useRef, useState } from 'react';

const question = 'When is the final draft due?';
const answers = [
  { day: 'Tuesday', quote: 'Review the draft on Tuesday.', page: 2 },
  { day: 'Thursday', quote: 'Edit the draft on Thursday.', page: 4 },
  { day: 'Friday', quote: 'Send the final version by Friday.', page: 6 },
];

// One continuous shot. All timings are relative to the previous cue, in ms.
const cues = [
  ['find', 1820],
  ['review', 1210],
  ['rejectReview', 1090],
  ['edits', 1250],
  ['rejectEdits', 950],
  ['move', 720],
  ['click', 210],
  ['ask', 1830],
  ['answer', 0],
] as const;

export function SearchDemo() {
  const root = useRef<HTMLDivElement>(null);
  const [step, setStep] = useState(0);
  const [visible, setVisible] = useState(false);
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const section = root.current!;
    const canvas = section.querySelector<HTMLCanvasElement>('.crt canvas')!;

    const screen = section.querySelector<HTMLElement>('.crtScreen')!;
    const media = matchMedia('(prefers-reduced-motion: reduce)');
    let terminal: ReturnType<typeof import('./terminal').mountTerminal>;
    let disposed = false;
    function resize() {
      screen.style.setProperty(
        '--fallback-scale',
        String((canvas.clientWidth * 0.46) / screen.offsetWidth)
      );
      update();
    }
    function update() {
      if (!terminal) return;
      const firstDraw = !canvas.hasAttribute('data-ready');
      if (firstDraw && canvas.getContext('webgl2')?.isContextLost()) return;
      const { top, height } = section.getBoundingClientRect();
      if (top >= innerHeight || top + height <= 0) return;
      const t = media.matches ? 1 : Math.min(1, Math.max(0, (1 - top / innerHeight) * 1.22));
      terminal.draw(t * t * (3 - 2 * t), firstDraw);
      if (firstDraw) canvas.dataset.ready = '';
    }
    function preference() {
      setReduced(media.matches);
      update();
    }
    function lose(event: Event) {
      event.preventDefault();
      delete canvas.dataset.ready;
      screen.style.removeProperty('transform');
      update();
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        setVisible(entry.intersectionRatio >= 0.7);
        if (entry.intersectionRatio < 0.04) setStep(0);
        update();
      },
      { threshold: [0.04, 0.7] }
    );
    observer.observe(section);
    const prepare = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        prepare.disconnect();
        void import('./terminal')
          .then(({ mountTerminal }) => {
            if (disposed) return;
            terminal = mountTerminal(canvas, screen);
            // Three must restore its renderer before we repaint the paused scene.
            canvas.addEventListener('webglcontextrestored', update);
            update();
          })
          .catch(() => {
            delete canvas.dataset.ready;
          });
      },
      { rootMargin: '100% 0px' }
    );
    prepare.observe(section);
    resize();
    preference();
    media.addEventListener('change', preference);
    window.addEventListener('resize', resize);
    window.addEventListener('scroll', update, { passive: true });
    canvas.addEventListener('webglcontextlost', lose);
    return () => {
      disposed = true;
      observer.disconnect();
      prepare.disconnect();
      media.removeEventListener('change', preference);
      window.removeEventListener('scroll', update);
      window.removeEventListener('resize', resize);
      canvas.removeEventListener('webglcontextlost', lose);
      canvas.removeEventListener('webglcontextrestored', update);
      terminal?.dispose();
    };
  }, []);
  const [cue, duration] = reduced ? cues[cues.length - 1] : cues[step];
  useEffect(() => {
    if (!visible || !duration) return;
    const timer = window.setTimeout(() => setStep(step + 1), duration);
    return () => clearTimeout(timer);
  }, [step, visible, duration]);

  const forge = cue === 'ask' || cue === 'answer';
  const match =
    cue === 'review' || cue === 'rejectReview' ? answers[0] : forge ? answers[2] : answers[1];
  const typing = cue === 'find' || cue === 'ask';
  const rejected = !typing && !forge && cue !== 'review' && cue !== 'edits';
  return (
    <div
      id="overview"
      ref={root}
      className="overview"
      data-cue={cue}
      data-visible={visible}
      role="img"
      aria-label="When is the final draft due? A PDF search shows two dates. Tuesday is for review. Thursday is for edits. Forge Hub finds the deadline on page 6. Send the final version by Friday."
    >
      <div className="computerScene" aria-hidden="true">
        <div className="crt">
          <canvas />
          <div className="crtScreen">
            <div key={forge ? 'hub' : 'pdf'} className="crtWindow">
              <div className="crtTitle">{forge ? 'Forge Hub' : 'Project notes.pdf'}</div>
              <div className="crtQuery">
                <span>{question}</span>
              </div>
              {!typing && (
                <div className="crtMatch" key={match.day}>
                  <div className="crtDay" data-rejected={rejected}>
                    {match.day}
                  </div>
                  <div className="crtQuote">“{match.quote}”</div>
                  <div className="crtPage">
                    {forge ? 'Project notes.pdf · ' : ''}p. {match.page}
                  </div>
                </div>
              )}
              {!forge && <div className="crtShortcut">Forge Hub</div>}
            </div>
            <div className="crtPointer" />
          </div>
        </div>
      </div>
    </div>
  );
}
