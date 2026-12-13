import type { Metadata } from 'next';
import Landing from './landing';
import 'lenis/dist/lenis.css';
import './landing.css';

export const metadata: Metadata = {
  title: 'Forge Hub — Answers from your PDFs',
  description:
    'Ask a question about a PDF and check the passage behind the answer. Explore a recorded example from RFC 6585.',
  icons: { icon: '/forge-hub/mark.svg' },
};
export default function Page() {
  return <Landing />;
}
