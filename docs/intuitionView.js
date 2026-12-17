/** "How It Works" view: KPIs, 80 ms real-time latency budget, mental models, and v1->v4 benchmarks. */

import { MODEL_VARIANTS } from './data.js';
import { clear, el, fmtMetric } from './dom.js';

const MENTAL_MODELS = [
  {
    eyebrow: '1 · Decoupled Inference (v4)',
    title: 'Why Separate Pitch From Fretboard?',
    body: 'End-to-end HCQT models overfit to the bright/dark pickup EQ of training guitars. On a blind Telecaster (EGSet12), Basic Pitch alone hits 0.824 Multipitch F1 while v3 drops to 0.765. Blending 60% Basic Pitch + 40% v3 recovers pitch recall (+4.8 pts) while letting Stage 2 use v3’s string-timbre head only to pick between valid strings for the same note.',
    conceptId: 'viterbi',
  },
  {
    eyebrow: '2 · 6-Harmonic CQT (50 Hz)',
    title: 'Why 6 Harmonics Beat a Plain CQT',
    body: 'An open high-e string (e0) and the 5th fret of the B string (B5) play the exact same 329.6 Hz pitch (E4), but the thicker wound/fretted string has slightly sharper upper overtones (inharmonicity). Stacking 0.5×..5× harmonics as 6 image channels aligns those overtones vertically so a small 2D ResNet can tell them apart.',
    conceptId: 'hcqt',
  },
  {
    eyebrow: '3 · 8,000-Song Guitar Pro Pretraining',
    title: 'Why Real Tablature Diversity Matters',
    body: 'Audio tab datasets only contain a few hundred performances. Parsing 8,000 clean/acoustic/jazz Standard-E Guitar Pro tracks (224 hours, >4M notes) taught our Stage-2 Transformer real guitarist hand habits — jumping pure-symbolic zero-audio TDR from 61.0% → 78.6% on blind EGSet12.',
    conceptId: 'guitarpro',
  },
];

export function createIntuitionView(container, callbacks) {
  let variantId = 'v4_decoupled';

  function render() {
    clear(container);
    const v = MODEL_VARIANTS[variantId];
    const totalMs = Object.values(v.latencyMs).reduce((a, b) => a + b, 0);

    const page = el('div', { className: 'page-container' },
      buildHeroCard(v, totalMs),
      buildLatencyCard(v, totalMs),
      buildMentalModelGrid(),
      buildBenchmarkCard(),
    );
    container.appendChild(page);
  }

  function buildHeroCard(v, totalMs) {
    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, `${v.badge} · ${v.params} · ${v.fps} Hz`),
      el('h2', { style: { fontSize: '22px', marginTop: '6px' } }, v.name),
      el('p', { className: 'muted', style: { marginBottom: '14px' } }, v.summary),
      el('div', { className: 'kpi-grid' },
        kpi('Unseen Telecaster (EGSet12)', fmtMetric(v.benchmarks.egset12.frameTab), `MP F1 ${fmtMetric(v.benchmarks.egset12.mp)} · TDR ${fmtMetric(v.benchmarks.egset12.tdr)}`),
        kpi('Clean Electric DI (EGDB)', fmtMetric(v.benchmarks.egdb.frameTab), `Note Tab ${fmtMetric(v.benchmarks.egdb.noteTab)} · TDR ${fmtMetric(v.benchmarks.egdb.tdr)}`),
        kpi('Acoustic (GuitarSet)', fmtMetric(v.benchmarks.guitarset.frameTab), `Note Tab ${fmtMetric(v.benchmarks.guitarset.noteTab)} · TDR ${fmtMetric(v.benchmarks.guitarset.tdr)}`),
        kpi('Live Inference Hop', `${totalMs.toFixed(1)} ms`, `${(2000 / totalMs).toFixed(0)}× faster than 2.0 s audio window`),
      ),
    );
  }

  function kpi(label, value, sub) {
    return el('div', { className: 'kpi-tile' },
      el('div', { className: 'lbl' }, label),
      el('div', { className: 'val' }, value),
      el('div', { className: 'lbl', style: { marginTop: '4px', fontFamily: 'var(--font-mono)' } }, sub),
    );
  }

  function buildLatencyCard(v, totalMs) {
    const segs = [
      { label: 'Basic Pitch ONNX', ms: v.latencyMs.bp, bg: '#ffdc70' },
      { label: '6-Harmonic CQT', ms: v.latencyMs.hcqt, bg: '#64dfcc' },
      { label: 'ResNet + Conformer (MPS)', ms: v.latencyMs.backbone, bg: '#d2aaff' },
      { label: 'Stage 2 + Stabilizer', ms: v.latencyMs.tracker, bg: '#77e29c' },
    ];

    const bar = el('div', { className: 'latency-bar', role: 'img', 'aria-label': `Total live hop latency ${totalMs.toFixed(1)} ms` });
    const legend = el('div', { className: 'pill-row' });

    for (const seg of segs) {
      const pct = (seg.ms / totalMs) * 100;
      bar.appendChild(el('div', {
        className: 'latency-seg',
        style: { width: `${pct.toFixed(1)}%`, background: seg.bg },
        title: `${seg.label}: ${seg.ms.toFixed(1)} ms`,
      }, pct > 12 ? `${seg.ms.toFixed(1)} ms` : ''));
      legend.appendChild(el('span', { className: 'tag-pill' },
        el('span', { style: { width: '8px', height: '8px', borderRadius: '50%', background: seg.bg, display: 'inline-block' } }),
        `${seg.label}: ${seg.ms.toFixed(1)} ms (${pct.toFixed(0)}%)`,
      ));
    }

    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Apple Silicon Real-Time Budget'),
      el('h3', { style: { marginTop: '4px' } }, `Total ${totalMs.toFixed(1)} ms per 2.0 s Rolling Window (~${(1000 / Math.max(80, totalMs)).toFixed(1)} Hz UI Update)`),
      el('p', { className: 'muted', style: { margin: '0 0 8px' } }, 'Basic Pitch ONNX on CPU is the single largest cost (58%), while the 3.11M-parameter PyTorch ResNet-Conformer finishes in 10.7 ms on Metal (MPS).'),
      bar,
      legend,
    );
  }

  function buildMentalModelGrid() {
    return el('section', { className: 'two-col' },
      ...MENTAL_MODELS.map((m) => el('article', { className: 'studio-card' },
        el('div', { className: 'eyebrow' }, m.eyebrow),
        el('h3', { style: { marginTop: '6px' } }, m.title),
        el('p', { className: 'muted' }, m.body),
        el('button', {
          className: 'btn-chip concepts-btn', type: 'button',
          onClick: () => callbacks.onOpenConcept?.(m.conceptId),
        }, 'Deep Dive in Concept Studio →'),
      )),
    );
  }

  function buildBenchmarkCard() {
    const table = el('table', { className: 'bench-table' },
      el('thead', {},
        el('tr', {},
          el('th', {}, 'Architecture Variant'),
          el('th', {}, 'EGSet12 Frame'),
          el('th', {}, 'EGSet12 MP'),
          el('th', {}, 'EGDB DI Frame'),
          el('th', {}, 'EGDB TDR'),
          el('th', {}, 'GuitarSet Frame'),
        ),
      ),
      el('tbody', {},
        ...Object.values(MODEL_VARIANTS).map((row) => el('tr', {
          className: row.id === variantId ? 'active-row' : '',
          style: { cursor: 'pointer' },
          onClick: () => callbacks.onSelectVariant?.(row.id),
        },
          el('td', {}, el('strong', {}, row.name)),
          el('td', { className: 'mono' }, fmtMetric(row.benchmarks.egset12.frameTab)),
          el('td', { className: 'mono' }, fmtMetric(row.benchmarks.egset12.mp)),
          el('td', { className: 'mono' }, fmtMetric(row.benchmarks.egdb.frameTab)),
          el('td', { className: 'mono' }, fmtMetric(row.benchmarks.egdb.tdr)),
          el('td', { className: 'mono' }, fmtMetric(row.benchmarks.guitarset.frameTab)),
        )),
      ),
    );

    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Measured Across 3 Clean Guitar Splits'),
      el('h3', { style: { marginTop: '4px' } }, 'Evolution From v1 Baseline to v4 Decoupled (Click Any Row to Switch Variant)'),
      el('div', { style: { overflowX: 'auto' } }, table),
    );
  }

  render();
  return {
    setVariant(nextId) {
      variantId = nextId;
      render();
    },
  };
}
