/** Native <dialog> Concept Studio modal with plain-English topic index. */

import { CONCEPTS } from './data.js';
import { clear, el } from './dom.js';

const NODE_TO_CONCEPT = {
  audio_in: 'hcqt',
  hcqt: 'hcqt',
  basic_pitch: 'basic_pitch',
  resnet: 'hcqt',
  conformer: 'conformer',
  heads: 'routing',
  stage1_blend: 'basic_pitch',
  stage2_viterbi: 'viterbi',
  stability: 'stability',
  ui_out: 'stability',
};

export function createConceptDrawer(dialogEl) {
  let activeId = CONCEPTS[0].id;

  dialogEl.addEventListener('click', (e) => {
    if (e.target === dialogEl) dialogEl.close();
  });

  function open(conceptOrNodeId) {
    if (conceptOrNodeId) {
      const mapped = NODE_TO_CONCEPT[conceptOrNodeId] || conceptOrNodeId;
      if (CONCEPTS.some((c) => c.id === mapped)) activeId = mapped;
    }
    render();
    if (!dialogEl.open) dialogEl.showModal();
  }

  function render() {
    clear(dialogEl);
    const active = CONCEPTS.find((c) => c.id === activeId) || CONCEPTS[0];

    const header = el('div', { className: 'drawer-head' },
      el('div', {},
        el('div', { className: 'eyebrow' }, 'Concept Studio · Plain-English Reference'),
        el('h2', { id: 'concept-drawer-title', style: { margin: '2px 0 0', fontSize: '17px' } }, active.title),
      ),
      el('button', {
        className: 'btn-chip', type: 'button', 'aria-label': 'Close Concept Studio',
        onClick: () => dialogEl.close(),
      }, '✕ Close'),
    );

    const nav = el('nav', { className: 'drawer-nav', 'aria-label': 'Architecture concepts' },
      ...CONCEPTS.map((c) => el('button', {
        type: 'button',
        className: c.id === active.id ? 'active' : '',
        onClick: () => { activeId = c.id; render(); },
      }, c.title)),
    );

    const content = el('article', { className: 'drawer-content' },
      el('span', { className: 'tag-pill teal' }, active.tag),
      el('h3', { style: { marginTop: '12px', fontSize: '18px' } }, 'What It Is'),
      el('p', { className: 'muted', style: { fontSize: '14px', color: 'var(--text-primary)' } }, active.summary),
      el('h3', { style: { marginTop: '18px', fontSize: '16px' } }, 'Why guitar-ml v4 Uses It'),
      el('p', { className: 'muted', style: { fontSize: '14px' } }, active.why),
      el('div', { className: 'studio-card', style: { marginTop: '18px' } },
        el('div', { className: 'eyebrow' }, 'Exact Specs & Measured Numbers'),
        el('div', { className: 'mono', style: { marginTop: '6px', fontSize: '12.5px', lineHeight: '1.6' } }, active.numbers),
      ),
    );

    dialogEl.append(header, el('div', { className: 'drawer-body' }, nav, content));
  }

  return { open };
}
