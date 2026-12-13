'use client';
import Image from 'next/image';
import { useEffect, useRef, useState } from 'react';
import { MagneticText } from '@/components/ui/morphing-cursor';
import { mountMotion } from './motion';
import Opening from './opening';

export default function Landing() {
  const root = useRef<HTMLDivElement>(null);
  const source = useRef<HTMLElement>(null);
  const [selected, setSelected] = useState(false);
  const [revealed, setRevealed] = useState(false);
  useEffect(() => mountMotion(root.current!, setRevealed), []);
  function selectSource() {
    setSelected(true);
    if (source.current && source.current.getBoundingClientRect().bottom > innerHeight)
      source.current.scrollIntoView({ block: 'center' });
  }
  return (
    <div className="landing" id="top" ref={root}>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Opening />
      <header id="start">
        <a className="brand" href="#start">
          <Image width={40} height={40} unoptimized src="/forge-hub/mark.svg" alt="" />
          Forge Hub
        </a>
        <nav aria-label="Main">
          <a href="#proof">Example</a>
          <a href="#how-it-works">How it works</a>
          <a href="#faq">FAQs</a>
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
            <a className="action" href={revealed ? '#proof' : '#hero-image'}>
              {revealed ? 'Read the answer' : 'Reveal the source'}{' '}
              <span aria-hidden="true">{revealed ? '↓' : '↗'}</span>
            </a>
          </div>
          <figure
            id="hero-image"
            tabIndex={-1}
            aria-label="RFC 6585, page 3, section 4. The response may include a Retry-After header."
          >
            <div className="paper">
              <Image
                className="scan"
                width={1530}
                height={1980}
                unoptimized
                src="/forge-hub/page.png"
                alt="Page 3 of RFC 6585, with section 4 on 429 Too Many Requests."
              />
              <div className="line"></div>
              <div className="cover" aria-hidden="true">
                <canvas width="1080" height="1350"></canvas>
                <div className="coverTitle">
                  RFC 6585<small>Additional HTTP Status Codes</small>
                </div>
                <span className="publisher">IETF &nbsp; / &nbsp; April 2012</span>
              </div>
              <div className="glass" aria-hidden="true">
                <canvas width="495" height="1350"></canvas>
              </div>
            </div>
            <figcaption>
              RFC 6585 <span>Page 3 &nbsp; / &nbsp; §4</span>
            </figcaption>
          </figure>
        </section>
        <section id="proof">
          <div className="pair">
            <div>
              <h2>Which header may tell a client how long to wait after a 429?</h2>
              <p className="answer">
                The 429 Too Many Requests response may include a <strong>Retry‑After</strong> header
                that tells the client how long to wait before sending another request
                <button
                  id="cite"
                  aria-label="Highlight source 1, RFC 6585, page 3"
                  aria-controls="source"
                  aria-pressed={selected}
                  onClick={selectSource}
                >
                  [1]
                </button>
                .
              </p>
              <small>Recorded answer</small>
            </div>
            <article id="source" ref={source} className={selected ? 'selected' : undefined}>
              <a
                href="https://www.ietf.org/ietf-ftp/rfc/rfc6585.txt.pdf#page=3"
                target="_blank"
                rel="noopener"
              >
                RFC 6585 · Page 3 · §4 ↗
              </a>
              <blockquote>
                “The response representations SHOULD include details explaining the condition, and
                <mark>
                  MAY include a Retry-After header indicating how long to wait before making a new
                  request.
                </mark>
                ”
              </blockquote>
              <span role="status">{selected && 'Selected source 1'}</span>
            </article>
          </div>
          <div className="metrics">
            <div>
              <b>68% Recall@5</b>50 independent technical questions
            </div>
            <div>
              <b>25 of 25 refused</b>Unanswerable questions across two technical sets
            </div>
          </div>
          <details>
            <summary>How we measured this</summary>
            <p>
              Recall@5 measures the share of labelled passages found in the first five results,
              averaged over questions on GNU sed, RFC 9111 and NIST SP 330. Refusals were measured
              separately during live generation across both technical sets.
              <a href="https://github.com/namm9an/Forge-Hub-RAG-System/blob/dad58ca3b5ddc1c0d12d1ad91a3be9a2f402f0b4/results/RAG_RESULTS.md">
                Read the methodology ↗
              </a>
            </p>
          </details>
        </section>
        <section className="problem">
          <h2>Must you wait an hour?</h2>
          <div className="clips">
            <div>
              Example
              <div
                className="crop"
                role="img"
                aria-label="Example response. Retry-After: 3600"
              ></div>
            </div>
            <div>
              Rule
              <div
                className="crop rule"
                role="img"
                aria-label="The rule says MAY include a Retry-After header"
              ></div>
            </div>
          </div>
          <p>One hour is the example. The wait can vary.</p>
        </section>
        <section className="inside">
          <h2>Inside Forge Hub</h2>
          <div className="excerpt">
            <div>
              RFC-6585.pdf <span>Page 3 &nbsp; / &nbsp; §4</span>
            </div>
            <h3>429 Too Many Requests</h3>
            <p>
              The 429 status code indicates that the user has sent too many requests in a given
              amount of time (“rate limiting”).
            </p>
            <p>
              The response representations SHOULD include details explaining the condition, and
              <mark>
                MAY include a Retry-After header indicating how long to wait before making a new
                request.
              </mark>
            </p>
            <a
              href="https://www.ietf.org/ietf-ftp/rfc/rfc6585.txt.pdf#page=3"
              target="_blank"
              rel="noopener"
            >
              Read the original PDF ↗
            </a>
          </div>
        </section>
        <section id="how-it-works">
          <h2>
            <MagneticText text="How it works" />
          </h2>
          <ol>
            <li>Add a PDF</li>
            <li>Ask a question</li>
            <li>Check the citation</li>
          </ol>
        </section>
        <section id="faq">
          <h2>Common questions</h2>
          <div>
            <details>
              <summary>Which PDFs work?</summary>
              <p>Use a PDF with selectable text. Image-only scans need text recognition first.</p>
            </details>
            <details>
              <summary>What if the answer is missing?</summary>
              <p>Forge Hub can decline to answer. Rephrase the question or add another PDF.</p>
            </details>
            <details>
              <summary>What does [1] open?</summary>
              <p>The cited excerpt, its filename and the page number when available.</p>
            </details>
            <details>
              <summary>How long does a session last?</summary>
              <p>By default, it expires after an hour of inactivity.</p>
            </details>
          </div>
        </section>
        <section className="close">
          <h2>
            <MagneticText text="Read it in context." />
          </h2>
          <a className="action" href="#hero-image">
            Back to the source <span aria-hidden="true">↑</span>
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
            <a href="https://github.com/namm9an/Forge-Hub-RAG-System/blob/dad58ca3b5ddc1c0d12d1ad91a3be9a2f402f0b4/results/RAG_RESULTS.md">
              Technical results ↗
            </a>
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
