import Image from 'next/image';
import { type CSSProperties, useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight } from 'lucide-react';

// The four comparisons follow results/RESULTS.md on backend-hardening.
const studies = [
  {
    label: 'Linked passages',
    photo: 'pages',
    question: 'What if one passage is only half the answer?',
    text: 'We tried ranking passages one at a time. When an answer depended on a second source, following the reference helped us keep both.',
    caption: 'Follow the reference.',
  },
  {
    label: 'Headings',
    photo: 'ribbon',
    question: 'What gets lost when a page is split?',
    text: 'A paragraph can leave its subject in the heading. Keeping the two together helped us find passages that made little sense on their own.',
    caption: 'Keep the heading.',
  },
  {
    label: 'Rank fusion',
    photo: 'lens',
    question: 'Can a higher score hide a worse result?',
    text: 'One scoring method won overall but missed more of the hardest rephrased questions. We kept the approach that balanced meaning with exact terms.',
    caption: 'Look beyond the score.',
  },
  {
    label: 'Model choice',
    photo: 'library',
    question: 'Which model found more?',
    text: 'We gave two rerankers the same search results. Qwen3 kept all the evidence for 53 of 56 questions. BGE was faster and kept it for 51.',
    caption: 'A closer read.',
  },
] as const;

export function Research() {
  const [index, setIndex] = useState(0);
  const group = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        observer.disconnect();
        setNear(true);
      },
      { rootMargin: '75% 0px' }
    );
    observer.observe(group.current!);
    return () => observer.disconnect();
  }, []);
  const study = studies[index];
  function choose(n: number) {
    const target = (n + studies.length) % studies.length;
    setIndex(target);
    group.current?.querySelectorAll('button')[target].focus({ preventScroll: true });
  }
  return (
    <div id="research">
      <div className="studyLead">
        <div className="studyPortrait">
          <div className="archivePhoto" aria-hidden="true">
            <Image
              src="/forge-hub/photos/archive-reader.jpg"
              alt=""
              fill
              sizes="max(100vw, 150vh)"
            />
          </div>
          <h2>
            Research &amp;
            <br />
            experiments
          </h2>
        </div>
        <div className="studyCopy">
          <p>What if the answer starts in one PDF and ends in another?</p>
          <p>We tried different ways to keep both passages in view.</p>
          <a href="#studies">
            Explore the experiments <ArrowDown aria-hidden="true" />
          </a>
        </div>
      </div>
      <div className="studySheets">
        <div
          className="research"
          id="studies"
          tabIndex={-1}
          role="region"
          aria-labelledby="researchLabel"
          onKeyDown={(e) => {
            if (e.altKey || e.ctrlKey || e.metaKey) return;
            if (e.key === 'Escape') choose(0);
            else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              choose(index + (e.key === 'ArrowRight' ? 1 : -1));
            }
          }}
        >
          <div className="researchLayout">
            <div className="researchText">
              <p className="studyLabel" id="researchLabel">
                Four experiments
              </p>
              <div key={index} className="finding" aria-live="polite" aria-atomic="true">
                <h2>{study.question}</h2>
                <p>{study.text}</p>
              </div>
              <div className="studyNav">
                <button
                  aria-label="Previous experiment"
                  onClick={() => setIndex((index + studies.length - 1) % studies.length)}
                >
                  <ArrowLeft />
                </button>
                <span>0{index + 1} / 04</span>
                <button
                  aria-label="Next experiment"
                  onClick={() => setIndex((index + 1) % studies.length)}
                >
                  <ArrowRight />
                </button>
              </div>
            </div>
            <div
              className="exposures"
              role="group"
              ref={group}
              data-near={near}
              aria-label="Choose an experiment"
            >
              {studies.map((s, i) => (
                <button
                  key={s.label}
                  type="button"
                  aria-label={s.label}
                  aria-pressed={i === index}
                  onClick={() => setIndex(i)}
                  onPointerMove={(event) => {
                    if (i !== index || event.pointerType !== 'mouse') return;
                    const print = event.currentTarget;
                    const bounds = print.getBoundingClientRect();
                    print.style.setProperty('--focus-x', event.clientX - bounds.left + 'px');
                    print.style.setProperty('--focus-y', event.clientY - bounds.top + 'px');
                  }}
                  style={
                    {
                      '--print': 'url(/forge-hub/photos/' + s.photo + '-1920.jpg)',
                    } as CSSProperties
                  }
                >
                  <span className="printIndex">0{i + 1}</span>
                  <span className="printName">{s.label}</span>
                  <span className="printData" aria-hidden="true">
                    {s.caption}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
