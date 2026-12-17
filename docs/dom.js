/** Tiny declarative DOM + SVG helpers so all views stay concise and XSS-safe. */

const SVG_NS = 'http://www.w3.org/2000/svg';

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (key === 'className') node.className = value;
    else if (key === 'style' && typeof value === 'object') Object.assign(node.style, value);
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key === 'dataset' && typeof value === 'object') Object.assign(node.dataset, value);
    else if (value === true) node.setAttribute(key, '');
    else node.setAttribute(key, String(value));
  }
  appendChildren(node, children);
  return node;
}

export function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2).toLowerCase(), value);
    else node.setAttribute(key, String(value));
  }
  appendChildren(node, children);
  return node;
}

function appendChildren(parent, children) {
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    parent.appendChild(typeof child === 'string' || typeof child === 'number' ? document.createTextNode(String(child)) : child);
  }
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

export function accentColor(accent) {
  const map = {
    teal: 'var(--accent-primary)',
    info: 'var(--status-info)',
    warn: 'var(--status-warning)',
    purple: 'var(--status-purple)',
    ok: 'var(--status-success)',
  };
  return map[accent] || 'var(--accent-primary)';
}

export function accentSoft(accent) {
  const map = {
    teal: 'var(--accent-soft)',
    info: 'var(--status-info-soft)',
    warn: 'var(--status-warning-soft)',
    purple: 'var(--status-purple-soft)',
    ok: 'var(--status-success-soft)',
  };
  return map[accent] || 'var(--accent-soft)';
}

export function fmtMetric(v) {
  return v == null ? '—' : v.toFixed(3);
}
