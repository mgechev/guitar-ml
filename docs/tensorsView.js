/** Interactive Tensors view: HCQT heatmap, Macaron Conformer, Pitch->Fretboard routing, Stage-1 blend. */

import { LEARNED_PITCH_ALPHA, STRING_NAMES } from './data.js';
import { clear, el, svgEl } from './dom.js';

const OPEN_MIDI = [40, 45, 50, 55, 59, 64];
const CHORD_SPECS = {
  Am7: { label: 'Am7 (x02010)', notes: [45, 52, 55, 60, 64] },
  C5: { label: 'C5 Power (x355xx)', notes: [48, 55, 60] },
  E5: { label: 'E5 Open (022xxx)', notes: [40, 47, 52] },
  'D/F#': { label: 'D/F# (200232)', notes: [42, 45, 50, 57, 62, 66] },
};
const ROUTE_NOTES = [
  { name: 'E4 (MIDI 64)', midi: 64 },
  { name: 'A3 (MIDI 57)', midi: 57 },
  { name: 'D4 (MIDI 62)', midi: 62 },
  { name: 'G4 (MIDI 67)', midi: 67 },
  { name: 'C4 (MIDI 60)', midi: 60 },
];
const BLEND_ANCHORS = [
  { w: 0.0, egset: 0.664, egdb: 0.765, mp: 0.765 },
  { w: 0.3, egset: 0.682, egdb: 0.764, mp: 0.793 },
  { w: 0.6, egset: 0.694, egdb: 0.760, mp: 0.813 },
  { w: 0.8, egset: 0.699, egdb: 0.736, mp: 0.820 },
  { w: 1.0, egset: 0.703, egdb: 0.695, mp: 0.824 },
];

export function createTensorsView(container) {
  const state = { tab: 'hcqt', chord: 'Am7', layer: 2, routeMidi: 64, bpWeight: 60 };

  function render() {
    clear(container);
    const tabs = [
      { id: 'hcqt', label: '6-Harmonic CQT' },
      { id: 'conformer', label: 'Macaron Conformer' },
      { id: 'routing', label: 'Pitch→Fretboard α Routing' },
      { id: 'blend', label: 'Stage-1 Blend Slider' },
    ];
    const bar = el('div', { className: 'mode-tabs', role: 'tablist', 'aria-label': 'Tensor lab tabs' },
      ...tabs.map((t) => el('button', {
        type: 'button', role: 'tab',
        className: `mode-tab ${state.tab === t.id ? 'active' : ''}`,
        'aria-selected': state.tab === t.id ? 'true' : 'false',
        onClick: () => { state.tab = t.id; render(); },
      }, t.label)),
    );

    let body;
    if (state.tab === 'hcqt') body = buildHcqtLab();
    else if (state.tab === 'conformer') body = buildConformerLab();
    else if (state.tab === 'routing') body = buildRoutingLab();
    else body = buildBlendLab();

    container.appendChild(el('div', { className: 'page-container' },
      el('div', { style: { display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px', alignItems: 'center' } },
        el('div', {},
          el('div', { className: 'eyebrow' }, 'Tensor & Routing Inspector'),
          el('h2', { style: { margin: '2px 0 0', fontSize: '20px' } }, 'Inside the 50 Hz Acoustic Backbone & Stage-1 Fusion'),
        ),
        bar,
      ),
      body,
    ));
  }

  function buildHcqtLab() {
    const canvas = el('canvas', { width: 880, height: 270 });
    drawHcqtCanvas(canvas, CHORD_SPECS[state.chord]);
    const buttons = Object.entries(CHORD_SPECS).map(([id, spec]) => el('button', {
      type: 'button',
      className: `btn-chip ${state.chord === id ? 'btn-primary-studio' : ''}`,
      onClick: () => { state.chord = id; render(); },
    }, spec.label));

    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Input Tensor: [100 frames, 6 harmonics, 144 CQT bins]'),
      el('h3', { style: { marginTop: '4px' } }, '6-Harmonic Stack Aligns Overtones Vertically'),
      el('p', { className: 'muted' }, 'Each horizontal band is one harmonic slice (0.5× sub-harmonic through 5× overtone). Thicker wound strings show slight upper-harmonic sharpness (inharmonicity) that tells ResNet which string produced a pitch.'),
      el('div', { className: 'pill-row', style: { marginBottom: '12px' } }, ...buttons),
      el('div', { className: 'canvas-frame' }, canvas),
    );
  }

  function drawHcqtCanvas(canvas, chord) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = '#12171b';
    ctx.fillRect(0, 0, W, H);
    const harmonics = [0.5, 1, 2, 3, 4, 5];
    const rowH = Math.floor((H - 28) / harmonics.length);
    const leftPad = 56;

    harmonics.forEach((h, rIdx) => {
      const y0 = 12 + rIdx * rowH;
      ctx.fillStyle = '#9eb0b6';
      ctx.font = '11px JetBrains Mono, monospace';
      ctx.fillText(`${h}×`, 14, y0 + rowH * 0.62);
      for (let t = 0; t < 74; t++) {
        const x = leftPad + t * ((W - leftPad - 14) / 74);
        const attack = t < 8 ? 0.15 : Math.exp(-(t - 8) / (38 - rIdx * 4));
        const inharm = rIdx * 0.018;
        let energy = 0.05;
        for (const midi of chord.notes) {
          const strength = h === 0.5 ? 0.25 : 1 / Math.pow(h, 0.55);
          energy += attack * strength * (0.22 + 0.18 * Math.sin(t * 0.25 + midi * 0.3 + inharm * 10));
        }
        const v = Math.min(1, energy * 0.58);
        ctx.fillStyle = `rgba(100, 223, 204, ${(0.07 + v * 0.85).toFixed(2)})`;
        ctx.fillRect(x, y0 + 4, (W - leftPad - 14) / 74 - 1.5, rowH - 8);
      }
    });
    ctx.fillStyle = '#9eb0b6';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillText('0.0 s (Pick Attack @ 0.16 s) → 2.0 s @ 50 Hz', leftPad, H - 5);
  }

  function buildConformerLab() {
    const canvas = el('canvas', { width: 880, height: 240 });
    drawConformerCanvas(canvas, state.layer);
    const layerBtns = [0, 1, 2, 3].map((l) => el('button', {
      type: 'button',
      className: `btn-chip ${state.layer === l ? 'btn-primary-studio' : ''}`,
      onClick: () => { state.layer = l; render(); },
    }, `Layer ${l + 1} / 4`));

    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Macaron Conformer · 4 Layers · d_model = 192 · 6 Heads · k = 15 (300 ms)'),
      el('h3', { style: { marginTop: '4px' } }, 'Global Neck-Position Attention + Local 300 ms Pick-Attack Convolution'),
      el('p', { className: 'muted' }, 'Early layers focus tightly on local 20–300 ms attack/decay transients; deeper layers (L3–L4) attend across the entire 2-second chord phrase to keep fret choices consistent.'),
      el('div', { className: 'pill-row', style: { marginBottom: '12px' } }, ...layerBtns),
      el('div', { className: 'canvas-frame' }, canvas),
    );
  }

  function drawConformerCanvas(canvas, layer) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = '#12171b';
    ctx.fillRect(0, 0, W, H);
    const N = 28, cell = 6.8, ox = 36, oy = 24;
    const spread = 2.4 + layer * 3.1;

    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const dist = Math.abs(i - j);
        const chordAnchor = (j === 4 || j === 14 || j === 22) ? 0.22 * (layer + 1) * 0.35 : 0;
        const w = Math.min(1, Math.exp(-(dist * dist) / (2 * spread * spread)) + chordAnchor);
        ctx.fillStyle = `rgba(210, 170, 255, ${(0.08 + w * 0.88).toFixed(2)})`;
        ctx.fillRect(ox + j * cell, oy + i * cell, cell - 1, cell - 1);
      }
    }
    ctx.fillStyle = '#eef4f5';
    ctx.font = '12px JetBrains Mono, monospace';
    ctx.fillText(`6-Head Self-Attention (Layer ${layer + 1})`, ox, 16);

    const kx = 290, ky = 44, kw = 540, kh = 155;
    ctx.strokeStyle = 'rgba(224,241,246,0.18)';
    ctx.strokeRect(kx, ky, kw, kh);
    ctx.fillStyle = '#eef4f5';
    ctx.fillText('Depthwise Temporal Conv Kernel (15 frames = 300 ms)', kx, 28);
    for (let k = 0; k < 15; k++) {
      const center = (k - 7) / 4.2;
      const val = Math.exp(-center * center) * Math.cos(center * (1.2 + layer * 0.35));
      const barH = val * 58;
      const bx = kx + 18 + k * 34;
      ctx.fillStyle = val >= 0 ? '#64dfcc' : '#ffadb0';
      ctx.fillRect(bx, ky + kh / 2 - Math.max(0, barH), 22, Math.abs(barH));
    }
  }

  function buildRoutingLab() {
    const btns = ROUTE_NOTES.map((n) => el('button', {
      type: 'button',
      className: `btn-chip ${state.routeMidi === n.midi ? 'btn-primary-studio' : ''}`,
      onClick: () => { state.routeMidi = n.midi; render(); },
    }, n.name));

    const svg = buildRoutingSvg(state.routeMidi);
    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'v3 Factorized Routing · tab_logit[s, f] += α[s] · pitch_logit[midi(s, f)]'),
      el('h3', { style: { marginTop: '4px' } }, 'Exact MIDI Lookup Routes Pitch Logits Only to Valid Frets'),
      el('p', { className: 'muted' }, 'All 6 learned per-string gates α[s] grew above their 0.50 initialization (0.579–0.670), proving the fretboard head actively relies on the 49-pitch multipitch stream and eliminates octave ghosts.'),
      el('div', { className: 'pill-row', style: { marginBottom: '12px' } }, ...btns),
      el('div', { className: 'canvas-frame' }, svg),
    );
  }

  function buildRoutingSvg(midi) {
    const svg = svgEl('svg', { viewBox: '0 0 920 225', role: 'img', 'aria-label': `Valid fretboard cells for MIDI ${midi}` });
    for (let f = 0; f <= 19; f++) {
      svg.appendChild(svgEl('text', {
        x: 162 + f * 37.5, y: 18, 'text-anchor': 'middle',
        fill: 'var(--text-muted)', 'font-family': 'var(--font-mono)', 'font-size': '10',
      }, f === 0 ? 'Open' : String(f)));
    }
    for (let s = 0; s < 6; s++) {
      const y = 32 + (5 - s) * 31;
      const alpha = LEARNED_PITCH_ALPHA[s];
      svg.appendChild(svgEl('text', {
        x: 10, y: y + 17, fill: 'var(--text-primary)',
        'font-family': 'var(--font-mono)', 'font-size': '11', 'font-weight': '600',
      }, `${STRING_NAMES[s]} α=${alpha.toFixed(3)}`));
      for (let f = 0; f <= 19; f++) {
        const hit = OPEN_MIDI[s] + f === midi;
        svg.appendChild(svgEl('rect', {
          x: 145 + f * 37.5, y, width: 34, height: 22, rx: 5,
          fill: hit ? 'var(--accent-primary)' : 'var(--surface-panel)',
          stroke: hit ? 'var(--accent-hover)' : 'var(--border-subtle)',
        }));
        if (hit) {
          svg.appendChild(svgEl('text', {
            x: 162 + f * 37.5, y: y + 14.5, 'text-anchor': 'middle',
            fill: '#0b1417', 'font-family': 'var(--font-mono)', 'font-size': '8.8', 'font-weight': '700',
          }, `+${alpha.toFixed(2)}`));
        }
      }
    }
    return svg;
  }

  function buildBlendLab() {
    const w = state.bpWeight / 100;
    const pt = interpBlend(w);
    const svg = buildBlendSvg(w);
    const slider = el('input', {
      type: 'range', min: 0, max: 100, step: 5, value: state.bpWeight,
      'aria-label': 'Basic Pitch blend weight percentage',
      onInput: (e) => { state.bpWeight = Number(e.target.value); render(); },
    });

    return el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'v4 Stage-1 Pitch Fusion · p = w · BasicPitch + (1 - w) · v3_pitch'),
      el('h3', { style: { marginTop: '4px' } }, 'Empirical Trade-Off: Blind Telecaster (EGSet12) vs. In-Domain Clean DI (EGDB)'),
      el('p', { className: 'muted' }, '60% Basic Pitch / 40% v3 is the Pareto sweet spot: it recovers +3.0 Tab F1 points on the unseen Telecaster (0.664 → 0.694) while keeping EGDB DI steady at 0.760.'),
      el('div', { className: 'slider-row', style: { marginBottom: '12px' } },
        el('span', { className: 'tag-pill warn' }, `Basic Pitch: ${state.bpWeight}%`),
        slider,
        el('span', { className: 'tag-pill purple' }, `v3 49-Pitch: ${100 - state.bpWeight}%`),
      ),
      el('div', { className: 'kpi-grid', style: { marginBottom: '14px' } },
        el('div', { className: 'kpi-tile' }, el('div', { className: 'lbl' }, 'EGSet12 Tab F1'), el('div', { className: 'val' }, pt.egset.toFixed(3))),
        el('div', { className: 'kpi-tile' }, el('div', { className: 'lbl' }, 'EGSet12 Multipitch F1'), el('div', { className: 'val' }, pt.mp.toFixed(3))),
        el('div', { className: 'kpi-tile' }, el('div', { className: 'lbl' }, 'EGDB DI Tab F1'), el('div', { className: 'val' }, pt.egdb.toFixed(3))),
      ),
      el('div', { className: 'canvas-frame' }, svg),
    );
  }

  function interpBlend(w) {
    for (let i = 0; i < BLEND_ANCHORS.length - 1; i++) {
      const a = BLEND_ANCHORS[i], b = BLEND_ANCHORS[i + 1];
      if (w >= a.w && w <= b.w) {
        const t = (w - a.w) / Math.max(1e-6, b.w - a.w);
        return {
          egset: a.egset + t * (b.egset - a.egset),
          egdb: a.egdb + t * (b.egdb - a.egdb),
          mp: a.mp + t * (b.mp - a.mp),
        };
      }
    }
    return BLEND_ANCHORS[BLEND_ANCHORS.length - 1];
  }

  function buildBlendSvg(w) {
    const svg = svgEl('svg', { viewBox: '0 0 820 205', role: 'img', 'aria-label': 'Stage-1 blend F1 curve' });
    const xOf = (v) => 70 + v * 690;
    const yOf = (f1) => 175 - ((f1 - 0.64) / 0.20) * 145;
    const poly = (key, color) => svgEl('polyline', {
      fill: 'none', stroke: color, 'stroke-width': '2.6',
      points: BLEND_ANCHORS.map((p) => `${xOf(p.w).toFixed(1)},${yOf(p[key]).toFixed(1)}`).join(' '),
    });
    for (const tick of [0.65, 0.70, 0.75, 0.80]) {
      const y = yOf(tick);
      svg.append(
        svgEl('line', { x1: 65, y1: y, x2: 765, y2: y, stroke: 'var(--border-subtle)' }),
        svgEl('text', { x: 24, y: y + 4, fill: 'var(--text-muted)', 'font-family': 'var(--font-mono)', 'font-size': '10' }, tick.toFixed(2)),
      );
    }
    svg.append(
      poly('mp', 'var(--status-warning)'),
      poly('egdb', 'var(--status-purple)'),
      poly('egset', 'var(--accent-primary)'),
      svgEl('line', { x1: xOf(w), y1: 18, x2: xOf(w), y2: 182, stroke: 'var(--text-primary)', 'stroke-dasharray': '4 4' }),
      svgEl('text', { x: 75, y: 18, fill: 'var(--status-warning)', 'font-family': 'var(--font-mono)', 'font-size': '10.5' }, '■ EGSet12 MP'),
      svgEl('text', { x: 210, y: 18, fill: 'var(--status-purple)', 'font-family': 'var(--font-mono)', 'font-size': '10.5' }, '■ EGDB DI Tab'),
      svgEl('text', { x: 350, y: 18, fill: 'var(--accent-primary)', 'font-family': 'var(--font-mono)', 'font-size': '10.5' }, '■ EGSet12 Tab (Unseen)'),
    );
    return svg;
  }

  render();
  return {
    setTab(tab) {
      if (['hcqt', 'conformer', 'routing', 'blend'].includes(tab)) state.tab = tab;
      render();
    },
  };
}
