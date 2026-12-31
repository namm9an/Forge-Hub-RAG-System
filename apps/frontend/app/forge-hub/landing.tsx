'use client';
import Image from 'next/image';
import { useEffect, useRef } from 'react';
import { MagneticText } from '@/components/ui/morphing-cursor';
import { mountMotion } from './motion';
import { Investigation } from './investigation';
import Opening from './opening';
import Wordmark from './wordmark';
import { SearchDemo } from './search-demo';

const photoHeights = { library: 729, ribbon: 2880 };
function Photo({ name }: { name: keyof typeof photoHeights }) {
  const base = '/forge-hub/photos/' + name + '-';
  const sizes = [960, 1920, 3840];
  return (
    <picture className="photo">
      <source
        srcSet={sizes.map((w) => base + w + '.jpg ' + w + 'w').join(', ')}
        sizes={name === 'library' ? 'max(100vw, 230vh)' : 'max(100vw, min(1440px, 140vh))'}
      />
      <Image
        loading="lazy"
        src={base + '1920.jpg'}
        alt=""
        width={1920}
        height={photoHeights[name]}
        unoptimized
      />
    </picture>
  );
}

function Results() {
  return (
    <section id="how-it-works" aria-labelledby="result-title">
      <div className="archiveSpread">
        <h2 id="result-title">
          <span>What did</span>{' '}
          <span className="readerFrame" aria-hidden="true">
            <Image
              src="/forge-hub/photos/archive-reader.jpg"
              alt=""
              fill
              sizes="(max-aspect-ratio: 3/2) 53vw, 83vh"
            />
          </span>
          <span>we find?</span>
        </h2>
        <a href="/forge-hub/method">
          Explore the results and methodology <span aria-hidden="true">↗</span>
        </a>
      </div>
    </section>
  );
}
export default function Landing() {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => mountMotion(root.current!), []);
  return (
    <div className="landing" id="top" ref={root}>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Opening />
      <main id="main">
        <div id="start" className="hero">
          <div className="pane" aria-hidden="true">
            <Image
              src="/forge-hub/photos/page-turn.jpg"
              alt=""
              width={3239}
              height={4050}
              loading="eager"
              fetchPriority="high"
              unoptimized
            />
            <canvas className="fluidGlass" />
          </div>
          <header>
            <a className="brand" href="#top">
              <Image width={40} height={40} unoptimized src="/forge-hub/mark.svg" alt="" />
              Forge Hub
            </a>
            <nav aria-label="Main">
              <a href="#overview">Explore</a>
              <a href="#inside">Inside</a>
              <a href="#research">Research</a>
              <a href="#how-it-works">Results</a>
              <a href="#faq">FAQs</a>
              <a className="workspaceLink" href="/workspace">
                Workspace <span aria-hidden="true">↗</span>
              </a>
            </nav>
          </header>

          <div className="intro">
            <h1>
              <MagneticText text="Every answer" />
              <br />
              has a source.
            </h1>
            <p>AI search for your PDFs.</p>
          </div>
        </div>
        <SearchDemo />
        <Investigation>
          <Photo name="library" />
        </Investigation>
        <Results />
        <section id="faq">
          <h2>Common questions</h2>
          <div>
            <details>
              <summary>Which PDFs work?</summary>
              <p>
                Use PDFs with selectable text. A workspace accepts up to three files totalling 50
                MiB, with up to 500 pages per file. Image-only scans need text recognition first.
              </p>
            </details>
            <details>
              <summary>What if the answer is missing?</summary>
              <p>Forge Hub can decline to answer. Rephrase the question or add another PDF.</p>
            </details>

            <details>
              <summary>What goes to the answer provider?</summary>
              <p>
                When generation is needed, the configured provider receives your question, relevant
                conversation context and selected excerpts. Try a public document first.
              </p>
            </details>
            <details>
              <summary>How long does a session last?</summary>
              <p>
                The default timeout is one hour of inactivity. Use Reset to delete a workspace and
                its contents yourself.
              </p>
            </details>
          </div>
        </section>
        <section className="close">
          <Photo name="ribbon" />
          <h2>Read it in context.</h2>
          <a className="action" href="/workspace">
            Open workspace <span aria-hidden="true">↗</span>
          </a>
          <div className="stairs" aria-hidden="true">
            <i />
            <i />
            <i />
          </div>
        </section>
      </main>
      <footer id="footer">
        <Wordmark footer />
        <div className="foot">
          <a className="brand" href="#top">
            <Image width={40} height={40} unoptimized src="/forge-hub/mark.svg" alt="" />
            <MagneticText text="Back to top ↑" />
          </a>
          <nav aria-label="Footer">
            <a href="/workspace">Workspace</a>
            <a href="https://github.com/namm9an/Forge-Hub-RAG-System">GitHub ↗</a>
          </nav>
        </div>
        <div className="stairs bottom" aria-hidden="true">
          <i></i>
          <i></i>
          <i></i>
        </div>
      </footer>
    </div>
  );
}
