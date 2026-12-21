import Workspace from './workspace';
import './workspace.css';

export const metadata = {
  title: 'Workspace · Forge Hub',
  icons: { icon: '/forge-hub/mark.svg' },
  robots: { index: false, follow: false },
};
export default function Page() {
  return <Workspace passkeys={Boolean(process.env.FORGE_PASSKEY_DIR)} />;
}
