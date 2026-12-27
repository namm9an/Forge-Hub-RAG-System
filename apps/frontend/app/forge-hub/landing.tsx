'use client';
import Image from 'next/image';
import { useEffect, useRef } from 'react';
import { MagneticText } from '@/components/ui/morphing-cursor';
import { mountMotion } from './motion';
import { Investigation } from './investigation';
import Opening from './opening';

const photoHeights = { forest: 1280, library: 729, pages: 1209, lens: 1280, ribbon: 2880 };
function Photo({ name, wide = false }: { name: keyof typeof photoHeights; wide?: boolean }) {
  const base = '/forge-hub/photos/' + name + '-';
  const sizes = name === 'library' ? [960, 1920, 3840, 7901] : [960, 1920, 3840];
  return (
    <picture className="photo">
      <source
        srcSet={sizes.map((w) => base + w + '.jpg ' + w + 'w').join(', ')}
        sizes={
          wide
            ? name === 'library'
              ? 'max(100vw, min(1900px, 180vh))'
              : 'max(100vw, min(1440px, 140vh))'
            : '(max-width: 850px) 90vw, 33vw'
        }
      />
      <Image src={base + '1920.jpg'} alt="" width={1920} height={photoHeights[name]} unoptimized />
    </picture>
  );
}

const results = 'https://github.com/namm9an/Forge-Hub-RAG-System/blob/ce195c7d9b3263c589b86831140f22a34950779c/results/RESULTS.md';
export default function Landing() {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => mountMotion(root.current!), []);
  return (
    <div className="landing" id="top" ref={root}>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Opening />
      <header id="start">
        <a className="brand" href="#top">
          <Image width={40} height={40} unoptimized src="/forge-hub/mark.svg" alt="" />
          Forge Hub
        </a>
        <nav aria-label="Main">
          <a href="#library">Explore</a>
          <a href="#inside">Inside</a>
          <a href="#how-it-works">Results</a>
          <a href="#faq">FAQs</a>
          <a href="/workspace">Workspace ↗</a>
        </nav>
      </header>
      <main id="main">
        <section className="hero">
          <div className="intro">
            <h1>
              <MagneticText text="Every answer" />
              <br />
              has a source.
            </h1>
            <p>Ask your PDFs a question. Follow the answer back to the lines that support it.</p>
          </div>
          <figure id="hero-image" aria-label="Wildlife identification model, sample evaluation">
            <button type="button" className="paper" aria-label="Fan out the evaluation pages">
              <span className="cover" aria-hidden="true">
                <canvas width="1080" height="1350"></canvas>
                <span className="coverTitle">
                  Wildlife<small>Camera trap study</small>
                </span>
                <span className="publisher">Field archive &nbsp; / &nbsp; 01</span>
              </span>
              <span className="glass" aria-hidden="true">
                <canvas width="495" height="1350"></canvas>
              </span>
            </button>
          </figure>
        </section>
        <Investigation>
          <Photo name="library" wide />
        </Investigation>
        <section id="how-it-works">
          <div className="resultIntro">
            <h2>Did the right passages surface?</h2>
            <p>
              We checked whether Forge Hub found every passage needed to answer a question,
              before it wrote a single word.
            </p>
          </div>
          <ol>
            <li>
              <Photo name="pages" />
              <span className="measure">97.5</span>%
              <small>Search found all required passages for 195 of 200 HotpotQA questions.</small>
            </li>
            <li>
              <Photo name="lens" />
              <span className="measure">95</span>%
              <small>
                After reranking and selection, the top five passages still held all the evidence
                for 190 of those 200 questions.
              </small>
            </li>
            <li>
              <Photo name="ribbon" />
              <span className="measure">66</span> of 70 pairs
              <small>
                In a separate test, both wordings of a question found all the evidence in 66 pairs.
                After filtering, 60 pairs still had it.
              </small>
            </li>
          </ol>
        </section>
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
          <Photo name="forest" wide />
          <h2>
            <MagneticText text="Read it in context." />
          </h2>
          <a className="action" href="/workspace">
            Open workspace <span aria-hidden="true">↗</span>
          </a>
        </section>
      </main>
      <footer>
        <div className="stairs" aria-hidden="true">
          <i></i>
          <i></i>
          <i></i>
        </div>
        <div className="foot">
          <a className="brand" href="#top">
            <Image width={40} height={40} unoptimized src="/forge-hub/mark.svg" alt="" />
            <MagneticText text="Forge Hub" hoverText="Back to top" />
          </a>
          <nav aria-label="Footer">
            <a href="/workspace">Workspace</a>
            <a href={results}>Benchmark notes ↗</a>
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
