import Image from 'next/image';
import { useEffect, useRef, useState } from 'react';

const path = '/forge-hub/anatomy/';
const pages = [
  'Anatomy of an Answer. Four chapters.',
  'What happens when you ask? Forge Hub searches your PDFs. Follow one question through two guides.',
  'Can I find the original page if I forget the exact wording?',
  'What if the words don’t match? Describe what you remember. Forge Hub looks for passages with the same meaning.',
  'Your words “I forget the exact wording” match “even when the wording differs” in the search guide, page 1.',
  'What if it takes two PDFs? One guide explains how to find a passage. The other shows how to get back to its page.',
  'Search guide, page 1. Search by meaning can find a passage even when the wording differs. Citation guide, page 2. Each citation names the PDF and gives the page number.',
  'Where did that answer come from? Select a citation in Workspace to read the supporting passage.',
  'Ask in your own words. Then follow the citation to the original page. Search guide, page 1 and Citation guide, page 2.',
];
const last = (pages.length - 1) / 2;
const sheets = Array.from({ length: last + 1 }, (_, index) => index);

export function AnswerBook({
  spread,
  onTurn,
}: {
  spread: number;
  onTurn: (spread: number) => void;
}) {
  const desk = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  const animator = useRef<ReturnType<typeof import('./turn').pageTurn>>(undefined);
  useEffect(() => {
    const el = desk.current!;
    let disposed = false;
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        setNear(true);
        void import('./turn')
          .then(({ pageTurn }) => {
            if (!disposed) animator.current = pageTurn(el);
          })
          .catch(() => {
            /* CSS handles the turn without WebGL. */
          });
      },
      { rootMargin: '50% 0px' }
    );
    // The desk starts clipped inside the sticky scene. Watch its scroll target instead.
    observer.observe(el.closest('.journey')?.querySelector('#compare') ?? el);
    observer.observe(el);
    return () => {
      disposed = true;
      observer.disconnect();
      animator.current?.dispose();
      animator.current = undefined;
    };
  }, []);
  function turn(direction: number) {
    const next = spread + direction;
    if (next < 0 || next > last) return;
    animator.current?.flip(Math.min(spread, next), direction);
    // Keep keyboard focus on a visible page at either end of the book.
    if (next === 0 || next === last) {
      const buttons = desk.current?.querySelectorAll('button');
      buttons?.[next === 0 ? 1 : 0].focus({ preventScroll: true });
    }
    onTurn(next);
  }
  return (
    <div
      className="comparison"
      role="region"
      aria-label="Anatomy of an Answer"
      onKeyDown={(e) => {
        if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          turn(e.key === 'ArrowRight' ? 1 : -1);
        }
      }}
    >
      <div className="bookLayout">
        <div className="desk" ref={desk}>
          <div className="volume" data-closed={spread === 0}>
            {sheets.map((i) => (
              <div
                className="folio"
                key={i}
                data-left={i < spread}
                style={{ zIndex: i < spread ? i + 1 : last + 1 - i }}
                aria-hidden="true"
              >
                {i === 0 && (
                  <noscript>
                    <Image
                      src={path + 'cover.webp'}
                      alt=""
                      unoptimized
                      width={1280}
                      height={1600}
                    />
                  </noscript>
                )}
                {[2 * i, 2 * i + 1].map(
                  (n) =>
                    n < pages.length &&
                    (near || spread > 0) && (
                      <Image
                        key={n}
                        src={path + (n === 0 ? 'cover.webp' : n + 1 + '.jpg')}
                        alt=""
                        unoptimized
                        loading="eager"
                        width={1280}
                        height={1600}
                      />
                    )
                )}
              </div>
            ))}
            <canvas aria-hidden="true" className="turningPage" hidden />
            <div className="turnControls">
              <button
                type="button"
                aria-label="Previous page"
                disabled={spread === 0}
                onClick={() => turn(-1)}
              />
              <button
                type="button"
                aria-label={spread === 0 ? 'Open book' : 'Next page'}
                disabled={spread === last}
                onClick={() => turn(1)}
              />
            </div>
          </div>
        </div>
        <span aria-live="polite" aria-atomic="true" className="assist">
          {spread === 0 ? pages[0] : pages[2 * spread - 1] + ' ' + pages[2 * spread]}
        </span>
      </div>
    </div>
  );
}
