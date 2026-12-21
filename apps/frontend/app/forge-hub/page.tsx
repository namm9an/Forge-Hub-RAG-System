import type { Metadata } from 'next';
import Landing from './landing';
import 'lenis/dist/lenis.css';
import './landing.css';
import './investigation.css';

export const metadata: Metadata = {
  title: 'Forge Hub — Answers from your PDFs',
  description:
    'Ask a question about a PDF and check the passage behind the answer. Follow a claim back to the research that supports it.',
  icons: { icon: '/forge-hub/mark.svg' },
};
export default function Page() {
  return <Landing />;
}
