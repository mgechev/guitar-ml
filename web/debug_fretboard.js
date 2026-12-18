/** Interactive diff-aware SVG fretboard + lossless mono PCM16 WAV encoder for /debug. */

const SVG_NS = 'http://www.w3.org/2000/svg';
export const STRING_LABELS = ['E', 'A', 'D', 'G', 'B', 'e'];
export const OPEN_MIDI = [40, 45, 50, 55, 59, 64];
const NUM_FRETS = 15;

function sEl(tag, attrs = {}, text = null) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text != null) n.textContent = text;
  return n;
}

/** Client-side mirror of compute_fretboard_diff so edits update match scores instantly. */
export function computeClientDiff(expected, predicted) {
  const expMidis = new Set();
  const predMidis = new Set();
  for (let s = 0; s < 6; s++) {
    if (expected?.[s] != null) expMidis.add(OPEN_MIDI[s] + expected[s]);
    if (predicted?.[s] != null) predMidis.add(OPEN_MIDI[s] + predicted[s]);
  }
  const perString = [];
  let exact = 0;
  let expCount = 0;
  let predCount = 0;
  for (let s = 0; s < 6; s++) {
    const ef = expected?.[s] ?? null;
    const pf = predicted?.[s] ?? null;
    if (ef != null) expCount++;
    if (pf != null) predCount++;
    let status = 'silent';
    if (ef == null && pf == null) status = 'silent';
    else if (ef === pf) { status = 'match'; exact++; }
    else if (ef != null && pf == null) status = 'missed';
    else if (expMidis.has(OPEN_MIDI[s] + pf)) status = 'wrong_string_same_pitch';
    else status = ef == null ? 'false_positive' : 'wrong_fret';
    perString.push({ string: s, expected: ef, predicted: pf, status });
  }
  let pitchTp = 0;
  for (const m of predMidis) if (expMidis.has(m)) pitchTp++;
  const stringF1 = expCount + predCount > 0 ? (2 * exact) / (expCount + predCount) : 1;
  const pitchF1 = expMidis.size + predMidis.size > 0 ? (2 * pitchTp) / (expMidis.size + predMidis.size) : 1;
  return { perString, stringF1, pitchF1 };
}

/** Render interactive 6-string fretboard comparing predicted vs expected ground truth. */
export function renderDiffFretboard(svg, { predicted, expected, onToggleFret }) {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const left = 64;
  const top = 28;
  const fretW = 58;
  const strGap = 31;
  const hasGt = Array.isArray(expected) && expected.some((v) => v != null);
  const diff = hasGt ? computeClientDiff(expected, predicted) : null;

  for (let f = 0; f <= NUM_FRETS; f++) {
    const x = left + f * fretW;
    svg.append(
      sEl('line', {
        x1: x, y1: top, x2: x, y2: top + 5 * strGap,
        stroke: f === 0 ? 'currentColor' : 'var(--border)',
        'stroke-width': f === 0 ? 4 : 1.3,
      }),
    );
    if (f > 0) {
      svg.append(
        sEl('text', {
          x: x - fretW / 2, y: top + 5 * strGap + 24, 'text-anchor': 'middle',
          fill: 'var(--muted)', 'font-family': 'ui-monospace, Menlo, monospace', 'font-size': '11',
        }, String(f)),
      );
    }
    if ([3, 5, 7, 9, 12, 15].includes(f)) {
      svg.append(sEl('circle', { cx: x - fretW / 2, cy: top + 2.5 * strGap, r: 4, fill: 'var(--border)' }));
    }
  }

  for (let s = 0; s < 6; s++) {
    const y = top + (5 - s) * strGap;
    svg.append(
      sEl('line', {
        x1: left, y1: y, x2: left + NUM_FRETS * fretW, y2: y,
        stroke: 'var(--muted)', 'stroke-width': (2.2 - s * 0.2).toFixed(2), opacity: 0.7,
      }),
      sEl('text', {
        x: 16, y: y + 4, fill: 'var(--text)',
        'font-family': 'ui-monospace, Menlo, monospace', 'font-size': '13', 'font-weight': '700',
      }, STRING_LABELS[s]),
    );

    // Clickable hit targets for fret 0..15 so user can click-edit ground truth easily
    for (let f = 0; f <= NUM_FRETS; f++) {
      const cx = f === 0 ? left - 18 : left + (f - 0.5) * fretW;
      const hit = sEl('rect', {
        x: cx - (f === 0 ? 15 : fretW / 2), y: y - strGap / 2,
        width: f === 0 ? 30 : fretW, height: strGap,
        fill: 'transparent', style: 'cursor:pointer',
      });
      hit.addEventListener('click', () => onToggleFret?.(s, f));
      svg.append(hit);
    }

    const ef = expected?.[s] ?? null;
    const pf = predicted?.[s] ?? null;
    const status = diff ? diff.perString[s].status : pf != null ? 'predicted_only' : 'silent';

    if (ef != null && ef !== pf) {
      const ecx = ef === 0 ? left - 18 : left + (ef - 0.5) * fretW;
      svg.append(
        sEl('circle', {
          cx: ecx, cy: y, r: 12, fill: 'rgba(56, 189, 248, 0.14)',
          stroke: '#38bdf8', 'stroke-width': 2.2, 'stroke-dasharray': '4 3',
          'pointer-events': 'none',
        }),
        sEl('text', {
          x: ecx, y: y + 4, 'text-anchor': 'middle', fill: '#38bdf8',
          'font-family': 'ui-monospace, Menlo, monospace', 'font-size': '10.5', 'font-weight': '700',
          'pointer-events': 'none',
        }, String(ef)),
      );
    }

    if (pf != null) {
      const pcx = pf === 0 ? left - 18 : left + (pf - 0.5) * fretW;
      const colorMap = {
        match: '#10b981',
        wrong_string_same_pitch: '#f59e0b',
        false_positive: '#ef4444',
        wrong_fret: '#ef4444',
        predicted_only: '#2563eb',
      };
      svg.append(
        sEl('circle', {
          cx: pcx, cy: y, r: 12, fill: colorMap[status] || '#2563eb',
          stroke: '#ffffff', 'stroke-width': 1.8, 'pointer-events': 'none',
        }),
        sEl('text', {
          x: pcx, y: y + 4, 'text-anchor': 'middle', fill: '#ffffff',
          'font-family': 'ui-monospace, Menlo, monospace', 'font-size': '10.5', 'font-weight': '700',
          'pointer-events': 'none',
        }, String(pf)),
      );
    }
  }
  return diff;
}

/** Encode mono Float32Array PCM samples into a lossless 16-bit PCM WAV Blob. */
export function encodeMonoWav(chunks, sampleRate) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const buf = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + total * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, total * 2, true);

  let offset = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      const clamped = Math.max(-1, Math.min(1, c[i]));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}
