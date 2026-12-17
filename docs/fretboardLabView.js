/** Interactive Stage-2 Viterbi FretboardPathTracker & Schmitt-Trigger Stability Playground. */

import { clear, el, svgEl } from './dom.js';

const PROGRESSIONS = {
  jazz: {
    name: 'Am7 → Dm7 → G7 → Cmaj7 (Jazz Cycle)',
    steps: [
      {
        chord: 'Am7',
        candidates: [
          { label: '5th-Pos Barre (5x555x)', frets: [5, -1, 5, 5, 5, -1], timbre: 0.91, cont: 0.90, retain: 0.40, span: 0.05, intervals: ['R', null, 'b7', 'b3', '5', null] },
          { label: 'Open Am7 (x02010)', frets: [-1, 0, 2, 0, 1, 0], timbre: 0.78, cont: 0.92, retain: 0.35, span: 0.08, intervals: [null, 'R', '5', 'b7', 'b3', '5'] },
          { label: 'High 12th Pos (x12 10 12 10 x)', frets: [-1, 12, 10, 12, 10, -1], timbre: 0.34, cont: 0.30, retain: 0.10, span: 0.15, intervals: [null, 'R', 'b3', 'b7', 'R', null] },
        ],
      },
      {
        chord: 'Dm7',
        candidates: [
          { label: '5th-Pos Shell (x57565)', frets: [-1, 5, 7, 5, 6, 5], timbre: 0.89, cont: 0.96, retain: 0.82, span: 0.10, intervals: [null, 'R', '5', 'b7', 'b3', '5'] },
          { label: 'Open Dm7 (xx0211)', frets: [-1, -1, 0, 2, 1, 1], timbre: 0.72, cont: 0.58, retain: 0.30, span: 0.12, intervals: [null, null, 'R', '5', 'b7', 'b3'] },
          { label: '10th-Pos Barre (10x10 10 10x)', frets: [10, -1, 10, 10, 10, -1], timbre: 0.44, cont: 0.25, retain: 0.05, span: 0.06, intervals: ['R', null, 'b7', 'b3', '5', null] },
        ],
      },
      {
        chord: 'G7',
        candidates: [
          { label: '3rd-Pos Barre (353433)', frets: [3, 5, 3, 4, 3, 3], timbre: 0.88, cont: 0.84, retain: 0.64, span: 0.12, intervals: ['R', '5', 'b7', '3', '5', 'R'] },
          { label: 'Open G7 (320001)', frets: [3, 2, 0, 0, 0, 1], timbre: 0.65, cont: 0.62, retain: 0.28, span: 0.16, intervals: ['R', '3', '5', 'R', '3', 'b7'] },
          { label: '10th-Pos (x10 9 10 8 x)', frets: [-1, 10, 9, 10, 8, -1], timbre: 0.39, cont: 0.22, retain: 0.10, span: 0.14, intervals: [null, 'R', '3', 'b7', '5', null] },
        ],
      },
      {
        chord: 'Cmaj7',
        candidates: [
          { label: '3rd-Pos Barre (x35453)', frets: [-1, 3, 5, 4, 5, 3], timbre: 0.92, cont: 0.95, retain: 0.76, span: 0.10, intervals: [null, 'R', '5', '7', '3', '5'] },
          { label: 'Open Cmaj7 (x32000)', frets: [-1, 3, 2, 0, 0, 0], timbre: 0.77, cont: 0.70, retain: 0.40, span: 0.11, intervals: [null, 'R', '3', '5', '7', '3'] },
          { label: '8th-Pos Barre (8x998x)', frets: [8, -1, 9, 9, 8, -1], timbre: 0.45, cont: 0.31, retain: 0.12, span: 0.08, intervals: ['R', null, '7', '3', '5', null] },
        ],
      },
    ],
  },
  rock: {
    name: 'E5 → D5 → C5 → B5 (Power Chords)',
    steps: [
      {
        chord: 'E5',
        candidates: [
          { label: '7th-Pos Power (x799xx)', frets: [-1, 7, 9, 9, -1, -1], timbre: 0.90, cont: 0.88, retain: 0.50, span: 0.08, intervals: [null, 'R', '5', 'R', null, null] },
          { label: 'Open E5 (022xxx)', frets: [0, 2, 2, -1, -1, -1], timbre: 0.74, cont: 0.85, retain: 0.45, span: 0.06, intervals: ['R', '5', 'R', null, null, null] },
        ],
      },
      {
        chord: 'D5',
        candidates: [
          { label: '5th-Pos Power (x577xx)', frets: [-1, 5, 7, 7, -1, -1], timbre: 0.91, cont: 0.95, retain: 0.78, span: 0.08, intervals: [null, 'R', '5', 'R', null, null] },
          { label: 'Open D5 (xx023x)', frets: [-1, -1, 0, 2, 3, -1], timbre: 0.66, cont: 0.50, retain: 0.25, span: 0.12, intervals: [null, null, 'R', '5', 'R', null] },
        ],
      },
      {
        chord: 'C5',
        candidates: [
          { label: '3rd-Pos Power (x355xx)', frets: [-1, 3, 5, 5, -1, -1], timbre: 0.92, cont: 0.96, retain: 0.82, span: 0.08, intervals: [null, 'R', '5', 'R', null, null] },
          { label: '8th-Pos E-Root (8 10 10xxx)', frets: [8, 10, 10, -1, -1, -1], timbre: 0.49, cont: 0.26, retain: 0.12, span: 0.08, intervals: ['R', '5', 'R', null, null, null] },
        ],
      },
      {
        chord: 'B5',
        candidates: [
          { label: '2nd-Pos Power (x244xx)', frets: [-1, 2, 4, 4, -1, -1], timbre: 0.90, cont: 0.97, retain: 0.86, span: 0.08, intervals: [null, 'R', '5', 'R', null, null] },
          { label: '7th-Pos E-Root (799xxx)', frets: [7, 9, 9, -1, -1, -1], timbre: 0.46, cont: 0.24, retain: 0.10, span: 0.08, intervals: ['R', '5', 'R', null, null, null] },
        ],
      },
    ],
  },
};

const INTERVAL_COLOR = {
  R: '#64dfcc',
  '3': '#7fd4ff',
  b3: '#7fd4ff',
  '5': '#d2aaff',
  '7': '#ffdc70',
  b7: '#ffdc70',
};

export function createFretboardLabView(container) {
  const state = { progId: 'jazz', stepIdx: 0, useTimbre: true, stabilityLock: true };

  function scoreCandidate(c) {
    const timbreTerm = state.useTimbre ? 1.55 * c.timbre : 0.0;
    const ergoTerm = 0.95 * c.cont + 0.45 * c.retain - 1.10 * c.span;
    return timbreTerm + ergoTerm;
  }

  function render() {
    clear(container);
    const prog = PROGRESSIONS[state.progId];
    const step = prog.steps[state.stepIdx];
    const scored = step.candidates.map((c) => ({ ...c, total: scoreCandidate(c) })).sort((a, b) => b.total - a.total);
    const winner = scored[0];

    const controls = el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'v4 Stage 2 · Causal Viterbi Beam (B = 12) + Schmitt Certainty Lock'),
      el('h2', { style: { margin: '4px 0 8px', fontSize: '20px' } }, 'Watch How Timbre + Hand Continuity Pick the Exact Fretboard Voicing'),
      el('div', { className: 'pill-row', style: { marginBottom: '12px' } },
        ...Object.entries(PROGRESSIONS).map(([id, p]) => el('button', {
          type: 'button',
          className: `btn-chip ${state.progId === id ? 'btn-primary-studio' : ''}`,
          onClick: () => { state.progId = id; state.stepIdx = 0; render(); },
        }, p.name)),
      ),
      el('div', { className: 'pill-row' },
        ...prog.steps.map((s, idx) => el('button', {
          type: 'button',
          className: `btn-chip ${state.stepIdx === idx ? 'btn-primary-studio' : ''}`,
          onClick: () => { state.stepIdx = idx; render(); },
        }, `${idx + 1}. ${s.chord}`)),
        el('button', {
          type: 'button', className: `btn-chip ${state.useTimbre ? 'concepts-btn' : ''}`,
          onClick: () => { state.useTimbre = !state.useTimbre; render(); },
        }, `Acoustic Timbre Cue: ${state.useTimbre ? 'ON (96.0% TDR)' : 'OFF (Pure Ergonomics)'}`),
        el('button', {
          type: 'button', className: `btn-chip ${state.stabilityLock ? 'concepts-btn' : ''}`,
          onClick: () => { state.stabilityLock = !state.stabilityLock; render(); },
        }, `Certainty Lock: ${state.stabilityLock ? 'Locked (≥ 0.68 / < 0.34)' : 'Raw Frame'}`),
      ),
    );

    const fretboardCard = el('section', { className: 'studio-card' },
      el('div', { style: { display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px', alignItems: 'center', marginBottom: '10px' } },
        el('div', {},
          el('div', { className: 'eyebrow' }, `Winning Voicing · ${step.chord}`),
          el('h3', { style: { margin: '2px 0 0' } }, winner.label),
        ),
        el('div', { className: 'pill-row' },
          el('span', { className: 'tag-pill teal' }, '● Root'),
          el('span', { className: 'tag-pill info' }, '● 3rd / b3'),
          el('span', { className: 'tag-pill purple' }, '● 5th'),
          el('span', { className: 'tag-pill warn' }, '● 7th / b7'),
          el('span', { className: state.stabilityLock ? 'tag-pill ok' : 'tag-pill warn' },
            state.stabilityLock ? 'LOCKED · 0 Flash' : 'RAW · May Flicker'),
        ),
      ),
      el('div', { className: 'canvas-frame' }, buildFretboardSvg(winner)),
    );

    const scoringCard = el('section', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Competing Valid 6-String Fingerings for Identical Stage-1 Pitches'),
      el('h3', { style: { marginTop: '4px' } }, 'Viterbi Path Score Breakdown'),
      ...scored.map((c, rank) => buildCandidateRow(c, rank === 0)),
    );

    container.appendChild(el('div', { className: 'page-container' }, controls, fretboardCard, scoringCard));
  }

  function buildCandidateRow(c, isWinner) {
    const pct = Math.max(8, Math.min(100, (c.total / 2.75) * 100));
    return el('div', {
      style: {
        padding: '10px 12px', marginTop: '8px', borderRadius: '8px',
        background: isWinner ? 'var(--accent-soft)' : 'var(--surface-elevated)',
        border: `1px solid ${isWinner ? 'var(--accent-border)' : 'var(--border-subtle)'}`,
      },
    },
      el('div', { style: { display: 'flex', justifyContent: 'space-between', gap: '10px', fontWeight: 600, fontSize: '13px' } },
        el('span', {}, `${isWinner ? '★ WINNER · ' : ''}${c.label}`),
        el('span', { className: 'mono', style: { color: 'var(--accent-primary)' } }, `Score ${c.total.toFixed(2)}`),
      ),
      el('div', { style: { height: '7px', borderRadius: '999px', background: 'var(--surface-sunken)', margin: '7px 0', overflow: 'hidden' } },
        el('div', { style: { width: `${pct.toFixed(1)}%`, height: '100%', background: isWinner ? 'var(--accent-primary)' : 'var(--text-muted)' } }),
      ),
      el('div', { className: 'pill-row' },
        el('span', { className: 'tag-pill teal' }, `Timbre: ${state.useTimbre ? (1.55 * c.timbre).toFixed(2) : '0.00 (off)'}`),
        el('span', { className: 'tag-pill info' }, `Hand Continuity: +${(0.95 * c.cont).toFixed(2)}`),
        el('span', { className: 'tag-pill purple' }, `Finger Retention: +${(0.45 * c.retain).toFixed(2)}`),
        el('span', { className: 'tag-pill warn' }, `Span Penalty: -${(1.10 * c.span).toFixed(2)}`),
      ),
    );
  }

  function buildFretboardSvg(voicing) {
    const svg = svgEl('svg', { viewBox: '0 0 880 190', role: 'img', 'aria-label': `Guitar fretboard diagram for ${voicing.label}` });
    const left = 64, top = 26, fretW = 52, strGap = 24;
    const fretted = voicing.frets.filter((f) => f > 0);
    const minF = fretted.length ? Math.min(...fretted) : 1;
    const maxF = fretted.length ? Math.max(...fretted) : 4;

    if (fretted.length) {
      svg.appendChild(svgEl('rect', {
        x: left + (minF - 1) * fretW + 4, y: top - 12,
        width: Math.max(1, maxF - minF + 1) * fretW - 8, height: 5 * strGap + 24, rx: 10,
        fill: 'var(--accent-soft)', stroke: 'var(--accent-primary)', 'stroke-dasharray': '5 4',
      }));
    }

    for (let f = 0; f <= 15; f++) {
      const x = left + f * fretW;
      svg.appendChild(svgEl('line', {
        x1: x, y1: top, x2: x, y2: top + 5 * strGap,
        stroke: f === 0 ? 'var(--text-primary)' : 'var(--border-strong)',
        'stroke-width': f === 0 ? 4 : 1.4,
      }));
      if (f > 0) {
        svg.appendChild(svgEl('text', {
          x: x - fretW / 2, y: top + 5 * strGap + 24, 'text-anchor': 'middle',
          fill: 'var(--text-muted)', 'font-family': 'var(--font-mono)', 'font-size': '10.5',
        }, String(f)));
      }
      if ([3, 5, 7, 9, 12, 15].includes(f)) {
        svg.appendChild(svgEl('circle', {
          cx: x - fretW / 2, cy: top + 2.5 * strGap, r: 4, fill: 'var(--border-subtle)',
        }));
      }
    }

    const names = ['E', 'A', 'D', 'G', 'B', 'e'];
    for (let s = 0; s < 6; s++) {
      const y = top + (5 - s) * strGap;
      svg.append(
        svgEl('line', { x1: left, y1: y, x2: left + 15 * fretW, y2: y, stroke: 'var(--text-muted)', 'stroke-width': (2.2 - s * 0.24).toFixed(2) }),
        svgEl('text', { x: 24, y: y + 4, fill: 'var(--text-secondary)', 'font-family': 'var(--font-mono)', 'font-size': '12', 'font-weight': '700' }, names[s]),
      );
      const fret = voicing.frets[s];
      if (fret < 0) {
        svg.appendChild(svgEl('text', { x: left - 18, y: y + 4, fill: 'var(--text-muted)', 'font-family': 'var(--font-mono)', 'font-size': '12' }, '×'));
      } else {
        const cx = fret === 0 ? left - 14 : left + (fret - 0.5) * fretW;
        const interval = voicing.intervals[s] || '•';
        const color = INTERVAL_COLOR[interval] || '#64dfcc';
        svg.append(
          svgEl('circle', { cx, cy: y, r: 10.5, fill: color, stroke: '#0b1417', 'stroke-width': '1.6' }),
          svgEl('text', { x: cx, y: y + 3.5, 'text-anchor': 'middle', fill: '#0b1417', 'font-family': 'var(--font-mono)', 'font-size': '9.5', 'font-weight': '700' }, interval),
        );
      }
    }
    return svg;
  }

  render();
  return { refresh: render };
}
