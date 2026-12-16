const SVG_NS = "http://www.w3.org/2000/svg";
const NUM_FRETS = 19;
const STRING_LABELS_TOP_TO_BOTTOM = ["e", "B", "G", "D", "A", "E"];
const INLAY_FRETS = new Set([3, 5, 7, 9, 12, 15, 17, 19]);

const BOARD_LEFT = 74;
const BOARD_RIGHT = 1094;
const BOARD_TOP = 30;
const BOARD_BOTTOM = 196;
const STRING_GAP = (BOARD_BOTTOM - BOARD_TOP) / 5;

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function fretX(fret) {
  const usable = BOARD_RIGHT - BOARD_LEFT;
  // Slightly compressed guitar scale spacing for visual realism.
  const ratio = (1 - Math.pow(2, -fret / 24)) / (1 - Math.pow(2, -NUM_FRETS / 24));
  return BOARD_LEFT + usable * ratio;
}

function fretCenterX(fret) {
  if (fret <= 0) return BOARD_LEFT - 24;
  return (fretX(fret - 1) + fretX(fret)) * 0.5;
}

function stringY(lowToHighIndex) {
  // lowToHighIndex: 0 = low E (bottom), 5 = high e (top)
  return BOARD_BOTTOM - lowToHighIndex * STRING_GAP;
}

function intervalColor(interval) {
  if (interval === "R") return "#f59e0b";
  if (interval === "3" || interval === "b3") return "#06b6d4";
  if (interval === "5" || interval === "b5" || interval === "#5") return "#10b981";
  return "#a855f7";
}

export class FretboardRenderer {
  constructor(svgRoot) {
    this.svg = svgRoot;
    this.dynamicLayer = null;
    this._buildStaticBoard();
  }

  _buildStaticBoard() {
    this.svg.replaceChildren(svgEl("title", {}, "Live 6-string guitar fretboard diagram"));

    // Fretboard wood backing
    this.svg.appendChild(
      svgEl("rect", {
        x: BOARD_LEFT,
        y: BOARD_TOP - 14,
        width: BOARD_RIGHT - BOARD_LEFT,
        height: BOARD_BOTTOM - BOARD_TOP + 28,
        rx: 8,
        fill: "#1b1410",
        stroke: "#3b2c23",
        "stroke-width": 1.5,
      })
    );

    // Nut
    this.svg.appendChild(
      svgEl("rect", {
        x: BOARD_LEFT - 5,
        y: BOARD_TOP - 14,
        width: 6,
        height: BOARD_BOTTOM - BOARD_TOP + 28,
        rx: 2,
        fill: "#e7dfd3",
      })
    );

    // Frets + inlay dots + fret numbers
    for (let f = 1; f <= NUM_FRETS; f += 1) {
      const x = fretX(f);
      this.svg.appendChild(
        svgEl("line", {
          x1: x,
          y1: BOARD_TOP - 14,
          x2: x,
          y2: BOARD_BOTTOM + 14,
          stroke: "#7c726b",
          "stroke-width": 1.7,
        })
      );
      const cx = fretCenterX(f);
      if (INLAY_FRETS.has(f)) {
        if (f === 12) {
          for (const dy of [-26, 26]) {
            this.svg.appendChild(
              svgEl("circle", { cx, cy: (BOARD_TOP + BOARD_BOTTOM) * 0.5 + dy, r: 5, fill: "#463930" })
            );
          }
        } else {
          this.svg.appendChild(
            svgEl("circle", { cx, cy: (BOARD_TOP + BOARD_BOTTOM) * 0.5, r: 5, fill: "#463930" })
          );
        }
      }
      this.svg.appendChild(
        svgEl(
          "text",
          {
            x: cx,
            y: BOARD_BOTTOM + 32,
            "text-anchor": "middle",
            fill: "#94a3b8",
            "font-size": 11,
            "font-family": "ui-monospace, monospace",
          },
          String(f)
        )
      );
    }

    // 6 strings (thicker towards low E)
    for (let i = 0; i < 6; i += 1) {
      const y = stringY(i);
      const thickness = 1.2 + (5 - i) * 0.42;
      this.svg.appendChild(
        svgEl("line", {
          x1: BOARD_LEFT,
          y1: y,
          x2: BOARD_RIGHT,
          y2: y,
          stroke: i < 3 ? "#c7a982" : "#cbd5e1",
          "stroke-width": thickness.toFixed(2),
          opacity: 0.85,
        })
      );
      this.svg.appendChild(
        svgEl(
          "text",
          {
            x: 20,
            y: y + 4,
            "text-anchor": "middle",
            fill: "#94a3b8",
            "font-size": 13,
            "font-weight": 700,
            "font-family": "ui-monospace, monospace",
          },
          STRING_LABELS_TOP_TO_BOTTOM[5 - i]
        )
      );
    }

    this.dynamicLayer = svgEl("g", { id: "fretboard-dynamic" });
    this.svg.appendChild(this.dynamicLayer);
  }

  renderFrame(frame) {
    this.dynamicLayer.replaceChildren();
    if (!frame) return;

    // Ergonomic 4-fret hand-position box
    if (frame.hand !== null && frame.hand !== undefined) {
      const lo = Math.max(1, Math.floor(frame.hand - 1.5));
      const hi = Math.min(NUM_FRETS, lo + 3);
      const x1 = fretX(lo - 1) + 2;
      const x2 = fretX(hi) - 2;
      this.dynamicLayer.appendChild(
        svgEl("rect", {
          x: x1,
          y: BOARD_TOP - 13,
          width: Math.max(20, x2 - x1),
          height: BOARD_BOTTOM - BOARD_TOP + 26,
          rx: 6,
          fill: "rgba(56, 189, 248, 0.14)",
          stroke: "rgba(56, 189, 248, 0.55)",
          "stroke-dasharray": "4 3",
          "stroke-width": 1.4,
        })
      );
    }

    const strings = frame.strings || [];
    const onsets = frame.onsets || [];
    for (let s = 0; s < 6; s += 1) {
      const info = strings[s];
      const y = stringY(s);
      if (!info || info.fret === null) {
        this.dynamicLayer.appendChild(
          svgEl(
            "text",
            {
              x: BOARD_LEFT - 24,
              y: y + 4,
              "text-anchor": "middle",
              fill: "#475569",
              "font-size": 12,
              "font-weight": 700,
            },
            "×"
          )
        );
        continue;
      }

      const color = intervalColor(info.interval_label);
      const isOnset = (onsets[s] || 0) >= 0.35;
      const cx = fretCenterX(info.fret);

      if (isOnset) {
        this.dynamicLayer.appendChild(
          svgEl("circle", { cx, cy: y, r: 17, fill: color, opacity: 0.28 })
        );
      }

      if (info.fret === 0) {
        this.dynamicLayer.appendChild(
          svgEl("circle", {
            cx,
            cy: y,
            r: 10.5,
            fill: "#0f172a",
            stroke: color,
            "stroke-width": 3,
          })
        );
      } else {
        this.dynamicLayer.appendChild(
          svgEl("circle", {
            cx,
            cy: y,
            r: 12.5,
            fill: color,
            stroke: "#090e18",
            "stroke-width": 2,
          })
        );
      }

      this.dynamicLayer.appendChild(
        svgEl(
          "text",
          {
            x: cx,
            y: y + 4,
            "text-anchor": "middle",
            fill: info.fret === 0 ? color : "#090e18",
            "font-size": 10.5,
            "font-weight": 800,
            "font-family": "system-ui, sans-serif",
          },
          info.note_name || String(info.fret)
        )
      );
    }
  }
}
