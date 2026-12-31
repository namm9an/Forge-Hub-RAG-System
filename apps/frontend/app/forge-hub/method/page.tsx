import type { Metadata } from 'next';
import Image from 'next/image';
import { ArrowLeft, ArrowUpRight, RefreshCw } from 'lucide-react';
import './method.css';

export const metadata: Metadata = {
  title: 'Retrieval results and methodology — Forge Hub',
  description:
    'Compare how often Forge Hub found the evidence across sources and reworded questions.',
  icons: { icon: '/forge-hub/mark.svg' },
};

const source = 'https://github.com/namm9an/Forge-Hub-RAG-System/blob/backend-hardening';
const studies = [
  {
    name: 'Across sources',
    earlier: 183,
    current: 190,
    total: 200,
    unit: 'questions',
    rule: 'The first five passages had to cover every fact needed to answer the question.',
  },
  {
    name: 'In different words',
    earlier: 54,
    current: 60,
    total: 70,
    unit: 'pairs',
    rule: 'We asked each question two ways. Both versions had to keep all the evidence after filtering.',
  },
];

export default function Method() {
  return (
    <main className="proof">
      <header>
        <a className="proofBrand" href="/forge-hub#start">
          <Image width={32} height={32} unoptimized src="/forge-hub/mark.svg" alt="" />
          Forge Hub
        </a>
        <a href="/forge-hub#how-it-works">
          <ArrowLeft />
          Back to site
        </a>
      </header>
      <div className="proofIntro">
        <h1>Retrieval results</h1>
        <p>How often did Forge Hub find all the evidence before writing an answer?</p>
      </div>
      <input
        type="checkbox"
        id="earlierRun"
        aria-label="Show earlier run"
        aria-controls="comparison"
      />
      <label htmlFor="earlierRun" className="proofPrint" id="comparison">
        <span className="shutters" aria-hidden="true">
          {Array.from({ length: 24 }, (_, i) => (
            <span
              key={i}
              style={{ backgroundPositionX: (i / 23) * 100 + '%', transitionDelay: i * 12 + 'ms' }}
            />
          ))}
        </span>
        <span className="runTitle">
          <span className="currentRun">Current run</span>
          <span className="earlierRun">Earlier run</span>
        </span>
        <span className="printFigures">
          {studies.map((study) => (
            <span className="printFigure" key={study.name}>
              <span>{study.name}</span>
              {(['current', 'earlier'] as const).map((run) => (
                <span key={run} className={run + 'Run'}>
                  <strong>
                    {Math.round((study[run] * 1000) / study.total) / 10}
                    <span>%</span>
                  </strong>
                  <span>
                    {study[run]} of {study.total} {study.unit}
                  </span>
                </span>
              ))}
            </span>
          ))}
        </span>
        <span className="turnProof">
          <RefreshCw aria-hidden="true" />
          <span className="currentRun">See earlier run</span>
          <span className="earlierRun">See current run</span>
        </span>
      </label>
      <section className="proofMethod">
        <h2>How we measured it</h2>
        {studies.map((study) => (
          <div key={study.name}>
            <h3>{study.name}</h3>
            <p>{study.rule}</p>
            <span>
              {study.earlier} → {study.current} of {study.total} {study.unit}
            </span>
          </div>
        ))}
      </section>
      <footer>
        <span>Both studies informed development.</span>
        <a href={source + '/results/RESULTS.md'}>
          Full results <ArrowUpRight />
        </a>
        <a href={source + '/methodology/METHODOLOGY.md'}>
          Methodology <ArrowUpRight />
        </a>
      </footer>
    </main>
  );
}
