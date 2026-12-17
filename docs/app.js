/** Top-level controller wiring the Studio topbar, theme toggle, variant switcher, and all 4 views. */

import { MODEL_VARIANTS } from './data.js';
import { createConceptDrawer } from './conceptDrawer.js';
import { clear, el } from './dom.js';
import { createFlowView } from './flowView.js';
import { createFretboardLabView } from './fretboardLabView.js';
import { createIntuitionView } from './intuitionView.js';
import { createTensorsView } from './tensorsView.js';

const MODE_LABELS = {
  flow: 'Flow',
  intuition: 'How It Works',
  tensors: 'Tensors',
  fretboard: 'Fretboard',
};

const state = {
  mode: 'flow',
  variantId: 'v4_decoupled',
  theme: loadInitialTheme(),
  selectedStageTitle: 'FretboardPathTracker',
};

function loadInitialTheme() {
  try {
    const saved = window.localStorage.getItem('guitar_ml_studio_theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch { /* ignore storage errors */ }
  return 'dark';
}

function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  const btn = document.getElementById('btn-theme-toggle');
  if (btn) {
    btn.textContent = theme === 'dark' ? '☀' : '☾';
    btn.title = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark Studio theme';
  }
  try { window.localStorage.setItem('guitar_ml_studio_theme', theme); } catch { /* ignore */ }
}

function init() {
  applyTheme(state.theme);

  const variantSelect = document.getElementById('variant-select');
  for (const v of Object.values(MODEL_VARIANTS)) {
    variantSelect.appendChild(el('option', { value: v.id }, v.shortName));
  }
  variantSelect.value = state.variantId;

  const conceptDrawer = createConceptDrawer(document.getElementById('concept-drawer'));

  const flowView = createFlowView(document.getElementById('flow-overlay'), {
    onSelectNode(node) {
      state.selectedStageTitle = node.title;
      renderBreadcrumb();
    },
    onDrilldown({ mode, tab }) {
      setMode(mode);
      if (mode === 'tensors' && tab) tensorsView.setTab(tab);
    },
    onOpenConcept(id) {
      conceptDrawer.open(id);
    },
  });

  const intuitionView = createIntuitionView(document.getElementById('intuition-overlay'), {
    onSelectVariant(id) { setVariant(id); },
    onOpenConcept(id) { conceptDrawer.open(id); },
  });

  const tensorsView = createTensorsView(document.getElementById('tensors-overlay'));
  createFretboardLabView(document.getElementById('fretboard-overlay'));

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll('.mode-tab').forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    for (const id of Object.keys(MODE_LABELS)) {
      const overlay = document.getElementById(`${id}-overlay`);
      if (overlay) overlay.classList.toggle('visible', id === mode);
    }
    renderBreadcrumb();
  }

  function setVariant(variantId) {
    if (!MODEL_VARIANTS[variantId]) return;
    state.variantId = variantId;
    variantSelect.value = variantId;
    flowView.setVariant(variantId);
    intuitionView.setVariant(variantId);
    renderBreadcrumb();
  }

  function renderBreadcrumb() {
    const bc = document.getElementById('breadcrumb');
    clear(bc);
    const variant = MODEL_VARIANTS[state.variantId];
    bc.append(
      el('span', {}, '/'),
      el('button', { type: 'button', onClick: () => setMode('flow') }, variant.shortName),
      el('span', {}, '/'),
      el('strong', {}, state.mode === 'flow' ? state.selectedStageTitle : MODE_LABELS[state.mode]),
    );
  }

  document.querySelectorAll('.mode-tab').forEach((btn) => {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  });
  variantSelect.addEventListener('change', (e) => setVariant(e.target.value));
  document.getElementById('btn-open-concepts').addEventListener('click', () => conceptDrawer.open());
  document.getElementById('btn-theme-toggle').addEventListener('click', () => {
    applyTheme(state.theme === 'dark' ? 'light' : 'dark');
  });

  setMode('flow');
}

init();
