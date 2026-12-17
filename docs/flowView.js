/** Interactive 2D pan/zoom SVG pipeline canvas + live signal tracer + right inspector. */

import { MODEL_VARIANTS, PIPELINE_EDGES, PIPELINE_NODES } from './data.js';
import { accentColor, accentSoft, clear, el, svgEl } from './dom.js';

const SIGNAL_ORDER = [
  'audio_in', 'hcqt', 'basic_pitch', 'resnet', 'conformer',
  'heads', 'stage1_blend', 'stage2_viterbi', 'stability', 'ui_out',
];

const DEFAULT_VIEW = { x: 15, y: 38, w: 1620, h: 475 };

export function createFlowView(container, callbacks) {
  const state = {
    variantId: 'v4_decoupled',
    selectedId: 'stage2_viterbi',
    view: { ...DEFAULT_VIEW },
    playing: false,
    signalIdx: -1,
    timer: null,
    dragging: false,
    dragStart: null,
  };

  let svg, viewportGroup, inspectorEl, playBtn;

  function mount() {
    clear(container);
    const stageWrap = el('div', { className: 'flow-stage-wrap' });
    playBtn = el('button', { className: 'btn-chip btn-primary-studio', type: 'button', onClick: togglePlay }, '▶ Play Signal');

    const toolbar = el('div', { className: 'flow-toolbar' },
      el('button', { className: 'btn-chip', type: 'button', title: 'Zoom in', onClick: () => zoomBy(0.84) }, '+'),
      el('button', { className: 'btn-chip', type: 'button', title: 'Zoom out', onClick: () => zoomBy(1.18) }, '−'),
      el('button', { className: 'btn-chip', type: 'button', title: 'Reset view', onClick: resetView }, 'Fit'),
      playBtn,
      el('button', { className: 'btn-chip', type: 'button', onClick: stepSignal }, 'Step →'),
    );

    const hint = el('div', { className: 'flow-hint' }, 'Drag to pan · Scroll to zoom · Click any stage to inspect');
    svg = svgEl('svg', { id: 'flow-svg', role: 'img', 'aria-label': 'guitar-ml v4 signal flow diagram' });
    viewportGroup = svgEl('g');
    svg.appendChild(viewportGroup);

    attachPanZoom(stageWrap);
    stageWrap.append(toolbar, svg, hint);
    inspectorEl = el('aside', { className: 'flow-inspector', 'aria-label': 'Stage details' });

    container.appendChild(el('div', { className: 'flow-shell' }, stageWrap, inspectorEl));
    render();
  }

  function attachPanZoom(wrap) {
    wrap.addEventListener('pointerdown', (e) => {
      if (e.target.closest('button') || e.target.closest('[data-node-id]')) return;
      state.dragging = true;
      state.dragStart = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y };
      wrap.setPointerCapture(e.pointerId);
    });
    wrap.addEventListener('pointermove', (e) => {
      if (!state.dragging || !state.dragStart) return;
      const rect = svg.getBoundingClientRect();
      const scaleX = state.view.w / Math.max(1, rect.width);
      const scaleY = state.view.h / Math.max(1, rect.height);
      state.view.x = state.dragStart.vx - (e.clientX - state.dragStart.x) * scaleX;
      state.view.y = state.dragStart.vy - (e.clientY - state.dragStart.y) * scaleY;
      applyViewBox();
    });
    wrap.addEventListener('pointerup', () => { state.dragging = false; });
    wrap.addEventListener('wheel', (e) => {
      e.preventDefault();
      zoomBy(e.deltaY > 0 ? 1.1 : 0.91);
    }, { passive: false });
  }

  function zoomBy(factor) {
    const cx = state.view.x + state.view.w / 2;
    const cy = state.view.y + state.view.h / 2;
    const nw = Math.min(2600, Math.max(520, state.view.w * factor));
    const nh = (nw / DEFAULT_VIEW.w) * DEFAULT_VIEW.h;
    state.view = { x: cx - nw / 2, y: cy - nh / 2, w: nw, h: nh };
    applyViewBox();
  }

  function resetView() {
    state.view = { ...DEFAULT_VIEW };
    applyViewBox();
  }

  function applyViewBox() {
    const { x, y, w, h } = state.view;
    svg.setAttribute('viewBox', `${x.toFixed(1)} ${y.toFixed(1)} ${w.toFixed(1)} ${h.toFixed(1)}`);
  }

  function activeOrder() {
    const allowed = new Set(MODEL_VARIANTS[state.variantId].activeNodes);
    return SIGNAL_ORDER.filter((id) => allowed.has(id));
  }

  function togglePlay() {
    state.playing = !state.playing;
    playBtn.textContent = state.playing ? '⏸ Pause' : '▶ Play Signal';
    if (state.playing) {
      stepSignal();
      state.timer = window.setInterval(stepSignal, 950);
    } else if (state.timer) {
      window.clearInterval(state.timer);
      state.timer = null;
    }
  }

  function stepSignal() {
    const order = activeOrder();
    state.signalIdx = (state.signalIdx + 1) % order.length;
    state.selectedId = order[state.signalIdx];
    render();
    callbacks.onSelectNode?.(selectedNode());
  }

  function selectedNode() {
    return PIPELINE_NODES.find((n) => n.id === state.selectedId) || PIPELINE_NODES[0];
  }

  function render() {
    applyViewBox();
    clear(viewportGroup);
    const activeSet = new Set(MODEL_VARIANTS[state.variantId].activeNodes);
    const nodeMap = new Map(PIPELINE_NODES.map((n) => [n.id, n]));
    const activeSignalId = state.signalIdx >= 0 ? activeOrder()[state.signalIdx] : null;

    renderDefs();
    renderLaneLabels();
    for (const edge of PIPELINE_EDGES) renderEdge(edge, nodeMap, activeSet, activeSignalId);
    for (const node of PIPELINE_NODES) renderNode(node, activeSet.has(node.id), activeSignalId === node.id);
    renderInspector(activeSet);
  }

  function renderDefs() {
    const defs = svgEl('defs', {},
      svgEl('marker', { id: 'arrow-muted', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '6', markerHeight: '6', orient: 'auto-start-reverse' },
        svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: 'var(--border-strong)' }),
      ),
      svgEl('marker', { id: 'arrow-hot', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '6', markerHeight: '6', orient: 'auto-start-reverse' },
        svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: 'var(--accent-primary)' }),
      ),
    );
    viewportGroup.appendChild(defs);
  }

  function renderLaneLabels() {
    const lanes = [
      { x: 245, y: 66, text: 'PARALLEL AUDIO FRONT-END (50 Hz)' },
      { x: 475, y: 142, text: 'SHARED v3 ACOUSTIC BACKBONE (3.11M)' },
      { x: 700, y: 472, text: 'v4 DECOUPLED STAGE 1 (PITCH) → STAGE 2 (FRETBOARD PATH)' },
    ];
    for (const lane of lanes) {
      viewportGroup.appendChild(svgEl('text', {
        x: lane.x, y: lane.y, fill: 'var(--text-muted)',
        'font-family': 'var(--font-mono)', 'font-size': '10.5', 'letter-spacing': '0.08em',
      }, lane.text));
    }
  }

  function renderEdge(edge, nodeMap, activeSet, activeSignalId) {
    const src = nodeMap.get(edge.from);
    const dst = nodeMap.get(edge.to);
    if (!src || !dst) return;
    const isActive = activeSet.has(edge.from) && activeSet.has(edge.to);
    const isHot = isActive && (edge.to === state.selectedId || edge.from === state.selectedId || edge.to === activeSignalId);

    const goesDown = dst.y > src.y + src.h && dst.x < src.x + src.w;
    let x1, y1, x2, y2, d, mx, my;
    if (goesDown) {
      x1 = src.x + src.w * (edge.to === 'stage1_blend' ? 0.35 : 0.65);
      y1 = src.y + src.h;
      x2 = dst.x + dst.w * 0.5;
      y2 = dst.y;
      const dy = Math.max(36, (y2 - y1) * 0.5);
      d = `M ${x1} ${y1} C ${x1} ${y1 + dy}, ${x2} ${y2 - dy}, ${x2} ${y2}`;
      mx = (x1 + x2) / 2;
      my = (y1 + y2) / 2;
    } else {
      x1 = src.x + src.w;
      y1 = src.y + src.h / 2;
      x2 = dst.x;
      y2 = dst.y + dst.h / 2;
      const dx = Math.max(36, Math.abs(x2 - x1) * 0.45);
      d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      mx = (x1 + x2) / 2;
      my = (y1 + y2) / 2 - 12;
    }

    viewportGroup.appendChild(svgEl('path', {
      d, fill: 'none',
      stroke: isHot ? 'var(--accent-primary)' : 'var(--border-strong)',
      'stroke-width': isHot ? '2.4' : '1.5',
      'stroke-dasharray': isActive ? (isHot ? '6 4' : 'none') : '4 5',
      opacity: isActive ? (isHot ? '1' : '0.68') : '0.22',
      'marker-end': isHot ? 'url(#arrow-hot)' : 'url(#arrow-muted)',
    }));

    if (isHot || edge.alwaysLabel) {
      const padW = Math.max(52, edge.label.length * 6.4 + 14);
      viewportGroup.append(
        svgEl('rect', {
          x: mx - padW / 2, y: my - 11, width: padW, height: 17, rx: 5,
          fill: 'var(--surface-sunken)', stroke: isHot ? 'var(--accent-border)' : 'var(--border-subtle)',
        }),
        svgEl('text', {
          x: mx, y: my + 1, 'text-anchor': 'middle',
          fill: isHot ? 'var(--accent-primary)' : 'var(--text-muted)',
          'font-family': 'var(--font-mono)', 'font-size': '9.5', 'font-weight': '600',
        }, edge.label),
      );
    }
  }

  function renderNode(node, isActive, isPulsing) {
    const isSelected = node.id === state.selectedId;
    const stroke = isSelected || isPulsing ? accentColor(node.accent) : 'var(--border-strong)';
    const g = svgEl('g', {
      'data-node-id': node.id,
      tabindex: '0',
      role: 'button',
      'aria-label': `${node.title}: ${node.subtitle}`,
      style: `cursor:pointer; opacity:${isActive ? 1 : 0.34}`,
      onClick: () => selectNode(node),
      onKeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectNode(node); } },
    });

    g.append(
      svgEl('rect', {
        x: node.x, y: node.y, width: node.w, height: node.h, rx: 10,
        fill: 'var(--surface-panel)', stroke, 'stroke-width': isSelected || isPulsing ? 2.5 : 1.2,
      }),
      svgEl('rect', {
        x: node.x, y: node.y, width: node.w, height: 22, rx: 10,
        fill: accentSoft(node.accent),
      }),
      svgEl('text', {
        x: node.x + 10, y: node.y + 15, fill: accentColor(node.accent),
        'font-family': 'var(--font-mono)', 'font-size': '10', 'font-weight': '700',
      }, node.stage.toUpperCase()),
      svgEl('text', {
        x: node.x + 10, y: node.y + 42, fill: 'var(--text-primary)',
        'font-family': 'var(--font-sans)', 'font-size': '13.5', 'font-weight': '700',
      }, node.title),
      svgEl('text', {
        x: node.x + 10, y: node.y + 60, fill: 'var(--text-secondary)',
        'font-family': 'var(--font-mono)', 'font-size': '10.5',
      }, node.subtitle),
      svgEl('text', {
        x: node.x + 10, y: node.y + 77, fill: 'var(--text-muted)',
        'font-family': 'var(--font-mono)', 'font-size': '10',
      }, `${node.latency} · ${node.params}`),
    );
    viewportGroup.appendChild(g);
  }

  function selectNode(node) {
    state.selectedId = node.id;
    render();
    callbacks.onSelectNode?.(node);
  }

  function renderInspector(activeSet) {
    clear(inspectorEl);
    const node = selectedNode();
    const isActive = activeSet.has(node.id);
    const variant = MODEL_VARIANTS[state.variantId];

    const headerCard = el('div', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, `${node.stage} · ${isActive ? 'Active in ' + variant.shortName : 'Bypassed in ' + variant.shortName}`),
      el('h2', { style: { fontSize: '18px', marginTop: '6px' } }, node.title),
      el('p', { className: 'muted', style: { margin: '6px 0 12px' } }, node.description),
      el('div', { className: 'pill-row' },
        el('span', { className: `tag-pill ${node.accent}` }, node.shape),
        el('span', { className: 'tag-pill' }, `Latency: ${node.latency}`),
        el('span', { className: 'tag-pill' }, node.params),
      ),
    );

    const metaCard = el('div', { className: 'studio-card' },
      el('div', { className: 'eyebrow' }, 'Implementation'),
      el('div', { className: 'mono', style: { fontSize: '12px', marginTop: '6px', color: 'var(--text-primary)', wordBreak: 'break-all' } }, node.file),
      el('p', { className: 'muted', style: { marginTop: '8px', marginBottom: 0 } }, variant.summary),
    );

    const actions = el('div', { className: 'pill-row' });
    if (node.drilldown) {
      const label = node.drilldown.mode === 'fretboard' ? 'Open Fretboard Lab →' : 'Inspect Tensors →';
      actions.appendChild(el('button', {
        className: 'btn-chip btn-primary-studio', type: 'button',
        onClick: () => callbacks.onDrilldown?.(node.drilldown),
      }, label));
    }
    actions.appendChild(el('button', {
      className: 'btn-chip concepts-btn', type: 'button',
      onClick: () => callbacks.onOpenConcept?.(node.id),
    }, 'Plain-English Concept'));

    inspectorEl.append(headerCard, actions, metaCard);
  }

  mount();
  return {
    setVariant(variantId) {
      state.variantId = variantId;
      state.signalIdx = -1;
      render();
    },
    getSelectedNode: selectedNode,
  };
}
