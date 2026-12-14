"use client";

import React from 'react';
import logos from './logoData.json';
import './style.css';

function LogoList({ duplicate = false }) {
  return <ul className="logo-list" aria-hidden={duplicate || undefined}>
    {logos.map(logo => <li key={logo.id}>
      <svg role="img" aria-label={logo.name} width={logo.width} height={logo.height}
        viewBox={logo.viewBox} fill="currentColor" style={logo.translate ? {translate: logo.translate} : undefined}>
        <title>{logo.name}</title>
        <g dangerouslySetInnerHTML={{__html: logo.body}} />
      </svg>
    </li>)}
  </ul>;
}

export default function App() {
  return <main>
    <section className="used-by" aria-labelledby="used-by">
      <h2 id="used-by">As used by</h2>
      <div className="logo-window">
        <div className="logo-track"><LogoList /><LogoList duplicate /></div>
      </div>
    </section>
  </main>;
}
