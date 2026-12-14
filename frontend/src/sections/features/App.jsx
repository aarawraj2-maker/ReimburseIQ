"use client";

const features = [
  { title: 'Automatic typesafety', description: 'Made a server side change? TypeScript will warn you of errors on your client before you even save the file!', icon: 'lock' },
  { title: 'Snappy DX', description: 'tRPC has no build or compile steps, meaning no code generation, runtime bloat or build step.', icon: 'zap' },
  { title: 'Framework agnostic', description: "Compatible with all JavaScript frameworks and runtimes. It's easy to add to your existing projects.", icon: 'briefcase' },
  { title: 'Autocompletion', description: "Using tRPC is like using an SDK for your API's server code, giving you confidence in your endpoints.", icon: 'terminal' },
  { title: 'Light bundle size', description: 'tRPC has zero dependencies and a tiny client-side footprint making it lightweight.', icon: 'sprout' },
  { title: 'Batteries included', description: 'We provide adapters for React, Next.js, Express, Fastify, AWS Lambda, Solid, Svelte, and more.', icon: 'battery' },
];

function Icon({ name }) {
  const shapes = {
    lock: <><rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></>,
    zap: <path d="M15.914 4a1.5 1.5 0 00-2.474-1.561l-9 9A1.5 1.5 0 005.5 14h4.002a.5.5 0 01.471.666L8.086 20a1.5 1.5 0 002.475 1.56l9-9A1.5 1.5 0 0018.5 10h-3.997a.5.5 0 01-.472-.667z"/>,
    briefcase: <><path d="M16 20V4a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/><rect width="20" height="14" x="2" y="6" rx="2"/></>,
    terminal: <><path d="M12 19h8"/><path d="m4 17 6-6-6-6"/></>,
    sprout: <><path d="M14 9.536V7a4 4 0 0 1 4-4h1.5a.5.5 0 0 1 .5.5V5a4 4 0 0 1-4 4 4 4 0 0 0-4 4c0 2 1 3 1 5a5 5 0 0 1-1 3"/><path d="M4 9a5 5 0 0 1 8 4 5 5 0 0 1-8-4"/><path d="M5 21h14"/></>,
    battery: <><path d="M10 10v4"/><path d="M14 10v4"/><path d="M22 14v-4"/><path d="M6 10v4"/><rect x="2" y="6" width="16" height="12" rx="2"/></>,
  };
  return <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{shapes[name]}</svg>;
}

export default function App() {
  return <main><section className="features-section" aria-labelledby="features">
    <h2 id="features"><a className="heading-link" href="#features">Features<span aria-hidden="true">#</span></a></h2>
    <div className="feature-grid-wrap"><ul className="feature-grid">
      {features.map(feature => <li key={feature.icon}><div className="feature-card">
        <span className="feature-icon"><Icon name={feature.icon}/></span>
        <span className="feature-title">{feature.title}</span>
        <span className="feature-description">{feature.description}</span>
      </div></li>)}
    </ul></div>
  </section></main>;
}
