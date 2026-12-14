"use client";

import VercelBadge from './VercelBadge';

const links = [
  ['Blog', 'https://trpc.io/blog'],
  ['GitHub', 'https://github.com/trpc/trpc'],
  ['Sponsor', 'https://trpc.io/sponsor'],
  ['llms.txt', 'https://trpc.io/llms.txt'],
];

export default function App() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <p>tRPC is MIT licensed.</p>
        <div className="footer-links">
          <nav aria-label="Footer">
            {links.map(([label, href]) => <a key={label} href={href}>{label}</a>)}
          </nav>
          <a className="vercel-badge" href="https://vercel.com/?utm_source=trpc&utm_campaign=oss">
            <VercelBadge />
          </a>
        </div>
      </div>
    </footer>
  );
}
