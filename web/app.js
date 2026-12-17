import { FretboardRenderer } from "./fretboard.js";

const els = {
  modeDemoBtn: document.getElementById("mode-demo-btn"),
  modeLiveBtn: document.getElementById("mode-live-btn"),
  demoControls: document.getElementById("demo-controls"),
  liveControls: document.getElementById("live-controls"),
  trackSelect: document.getElementById("track-select"),
  deviceSelect: document.getElementById("device-select"),
  decoderSelect: document.getElementById("decoder-select"),
  certaintySelect: document.getElementById("certainty-select"),
  analyzeBtn: document.getElementById("analyze-btn"),
  liveToggleBtn: document.getElementById("live-toggle-btn"),
  fileUpload: document.getElementById("file-upload"),
  audioPlayer: document.getElementById("audio-player"),
  levelWrap: document.getElementById("level-meter-wrap"),
  levelMeter: document.getElementById("level-meter"),
  statusBadge: document.getElementById("status-badge"),
  latencyBadge: document.getElementById("latency-badge"),
  certaintyBadge: document.getElementById("certainty-badge"),
  handBadge: document.getElementById("hand-badge"),
  chordSymbol: document.getElementById("chord-symbol"),
  chordQuality: document.getElementById("chord-quality"),
  chordNotes: document.getElementById("chord-notes"),
  fretSummary: document.getElementById("fret-summary"),
  progressionStrip: document.getElementById("progression-strip"),
  progressionCount: document.getElementById("progression-count"),
  tabPre: document.getElementById("live-tab-pre"),
  timeReadout: document.getElementById("time-readout"),
  announcer: document.getElementById("chord-announcer"),
};

const fretboard = new FretboardRenderer(document.getElementById("fretboard-svg"));

const TAB_STRING_LABELS = ["e", "B", "G", "D", "A", "E"];
const TAB_COLS = 36;
const TAB_LOOKBACK_SEC = 2.4;
const TAB_LOOKAHEAD_SEC = 1.2;
const LIVE_WINDOW_SEC = 3.6;
const LIVE_RETRIGGER_THRESHOLD = 0.45;
const NUM_STRINGS = 6;

const state = {
  mode: "demo",
  analysis: null,
  liveSocket: null,
  liveEvents: [],
  livePrevFrets: Array(NUM_STRINGS).fill(null),
  liveSeenDip: Array(NUM_STRINGS).fill(false),
  liveProgression: [],
  lastAnnounced: "",
  announceTimer: null,
  rafId: null,
};

function setStatus(text, tone = "idle") {
  els.statusBadge.textContent = text;
  els.statusBadge.className = `pill pill-${tone}`;
}

function announceChordDebounced(symbol) {
  if (!symbol || symbol === "—" || symbol === state.lastAnnounced) return;
  clearTimeout(state.announceTimer);
  state.announceTimer = setTimeout(() => {
    state.lastAnnounced = symbol;
    els.announcer.textContent = `Chord ${symbol}`;
  }, 180);
}

function renderChordSnapshot(frame) {
  if (!frame) return;
  els.chordSymbol.textContent = frame.symbol;
  const bassNote = frame.bass ? ` · Bass ${frame.bass}` : "";
  els.chordQuality.textContent =
    frame.quality === "silence"
      ? "Listening…"
      : `${frame.quality}${bassNote}`;

  els.certaintyBadge.textContent =
    frame.confidence && frame.confidence > 0
      ? `Certainty: ${Math.round(frame.confidence * 100)}%`
      : "Certainty: —";
  els.handBadge.textContent =
    frame.span ? `Frets ${frame.span[0]}–${frame.span[1]}` : "Hand Pos: Open";

  els.chordNotes.replaceChildren(
    ...(frame.notes || []).map((n) => {
      const li = document.createElement("li");
      li.className = `note-chip${n === frame.root ? " root" : ""}`;
      li.textContent = n;
      return li;
    })
  );

  const summary = (frame.frets || []).map((f) => (f === null ? "x" : String(f))).join(" - ");
  els.fretSummary.textContent = summary;
  fretboard.renderFrame(frame);
  announceChordDebounced(frame.symbol);
}

function formatTabCell(fret) {
  return fret < 10 ? `${fret}-` : String(fret);
}

function renderAsciiTabWindow(noteEvents, windowStartSec, windowEndSec, playheadSec = null) {
  const spanSec = Math.max(0.01, windowEndSec - windowStartSec);
  const grid = Array.from({ length: NUM_STRINGS }, () => Array(TAB_COLS).fill("--"));

  for (const ev of noteEvents || []) {
    if (ev.t < windowStartSec || ev.t > windowEndSec) continue;
    if (ev.s < 0 || ev.s >= NUM_STRINGS || ev.f === null || ev.f === undefined) continue;
    let col = Math.floor(((ev.t - windowStartSec) / spanSec) * TAB_COLS);
    col = Math.min(TAB_COLS - 1, Math.max(0, col));
    const row = grid[ev.s];
    if (row[col] !== "--" && col + 1 < TAB_COLS && row[col + 1] === "--") {
      col += 1;
    }
    row[col] = formatTabCell(ev.f);
  }

  const playheadCol =
    playheadSec === null
      ? null
      : Math.min(TAB_COLS, Math.max(0, Math.round(((playheadSec - windowStartSec) / spanSec) * TAB_COLS)));

  const lines = [];
  if (playheadCol !== null) {
    lines.push(`${" ".repeat(2 + playheadCol * 2)}▼ NOW`);
  }
  for (let rowIdx = 0; rowIdx < NUM_STRINGS; rowIdx += 1) {
    const sIdx = NUM_STRINGS - 1 - rowIdx;
    const cells = grid[sIdx];
    const body =
      playheadCol === null
        ? cells.join("")
        : `${cells.slice(0, playheadCol).join("")}|${cells.slice(playheadCol).join("")}`;
    lines.push(`${TAB_STRING_LABELS[rowIdx]}|${body}|`);
  }

  const rendered = lines.join("\n");
  if (els.tabPre.textContent !== rendered) {
    els.tabPre.textContent = rendered;
  }
}

function recordLiveNoteEvents(snap, nowSec) {
  const frets = snap.frets || [];
  const onsets = snap.onsets || [];
  for (let s = 0; s < NUM_STRINGS; s += 1) {
    const fret = frets[s] ?? null;
    const prev = state.livePrevFrets[s];
    const prob = onsets[s] ?? 0;

    if (fret === null) {
      state.livePrevFrets[s] = null;
      state.liveSeenDip[s] = false;
      continue;
    }

    const isRetrigger = fret === prev && state.liveSeenDip[s] && prob >= LIVE_RETRIGGER_THRESHOLD;
    if (fret !== prev || isRetrigger) {
      state.liveEvents.push({ s, f: fret, t: nowSec });
      state.liveSeenDip[s] = false;
    } else if (prob < LIVE_RETRIGGER_THRESHOLD) {
      state.liveSeenDip[s] = true;
    }
    state.livePrevFrets[s] = fret;
  }

  const cutoff = nowSec - LIVE_WINDOW_SEC - 0.5;
  while (state.liveEvents.length > 0 && state.liveEvents[0].t < cutoff) {
    state.liveEvents.shift();
  }
}

function renderProgression(events, activeTime = -1) {
  els.progressionCount.textContent = `${events.length} events`;
  els.progressionStrip.replaceChildren(
    ...events.map((ev) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isCurrent = activeTime >= ev.t && activeTime <= ev.t + ev.duration + 0.06;
      btn.className = `prog-chip${isCurrent ? " active" : ""}`;
      const symSpan = document.createElement("span");
      symSpan.className = "sym";
      symSpan.textContent = ev.symbol;
      const tsSpan = document.createElement("span");
      tsSpan.className = "ts";
      tsSpan.textContent = `${ev.t.toFixed(1)}s`;
      btn.append(symSpan, tsSpan);
      btn.addEventListener("click", () => {
        if (state.mode === "demo" && els.audioPlayer.src) {
          els.audioPlayer.currentTime = ev.t;
          els.audioPlayer.play().catch(() => {});
        }
      });
      return btn;
    })
  );
}

function highlightActiveProgression(t) {
  if (!state.analysis) return;
  const chips = els.progressionStrip.children;
  state.analysis.progression.forEach((ev, idx) => {
    const chip = chips[idx];
    if (!chip) return;
    const active = t >= ev.t && t <= ev.t + ev.duration + 0.08;
    chip.classList.toggle("active", active);
  });
}

function syncLoop() {
  if (state.mode === "demo" && state.analysis) {
    const t = els.audioPlayer.currentTime || 0;
    const idx = Math.min(
      state.analysis.frames.length - 1,
      Math.max(0, Math.floor(t * state.analysis.fps))
    );
    const frame = state.analysis.frames[idx];
    renderChordSnapshot(frame);
    els.timeReadout.textContent = `${t.toFixed(2)} s`;
    renderAsciiTabWindow(
      state.analysis.note_events,
      t - TAB_LOOKBACK_SEC,
      t + TAB_LOOKAHEAD_SEC,
      t
    );
    highlightActiveProgression(t);
  }
  state.rafId = requestAnimationFrame(syncLoop);
}

async function loadAndAnalyzeTrack(trackId, autoPlay = true) {
  if (!trackId) return;
  const decoder = els.decoderSelect.value;
  const certainty = els.certaintySelect.value || "high";
  setStatus("Analyzing…", "busy");
  try {
    const url = `/api/analyze/${encodeURIComponent(trackId)}?decoder=${encodeURIComponent(decoder)}&certainty=${encodeURIComponent(certainty)}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.analysis = data;
    els.latencyBadge.textContent = `Track Analysis: ${data.inference_ms} ms`;
    els.audioPlayer.src = `/api/audio/${encodeURIComponent(trackId)}`;
    renderProgression(data.progression);
    renderChordSnapshot(data.frames[0]);
    renderAsciiTabWindow(data.note_events, -TAB_LOOKBACK_SEC, TAB_LOOKAHEAD_SEC, 0);
    setStatus("Synced Playback", "live");
    if (autoPlay) {
      els.audioPlayer.play().catch(() => {});
    }
  } catch (err) {
    setStatus(`Error: ${err.message}`, "idle");
  }
}

async function handleFileUpload(file) {
  if (!file) return;
  const decoder = els.decoderSelect.value;
  const certainty = els.certaintySelect.value || "high";
  setStatus("Analyzing upload…", "busy");
  const form = new FormData();
  form.append("file", file);
  try {
    const resp = await fetch(
      `/api/upload?decoder=${encodeURIComponent(decoder)}&certainty=${encodeURIComponent(certainty)}`,
      { method: "POST", body: form }
    );
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.analysis = data;
    els.audioPlayer.src = URL.createObjectURL(file);
    els.latencyBadge.textContent = `Track Analysis: ${data.inference_ms} ms`;
    renderProgression(data.progression);
    renderChordSnapshot(data.frames[0]);
    renderAsciiTabWindow(data.note_events, -TAB_LOOKBACK_SEC, TAB_LOOKAHEAD_SEC, 0);
    setStatus("Synced Upload", "live");
    els.audioPlayer.play().catch(() => {});
  } catch (err) {
    setStatus(`Upload error: ${err.message}`, "idle");
  }
}

function stopLiveStream() {
  if (state.liveSocket) {
    state.liveSocket.close();
    state.liveSocket = null;
  }
  els.liveToggleBtn.textContent = "Start Live";
  setStatus("Ready", "idle");
}

function toggleLiveStream() {
  if (state.liveSocket) {
    stopLiveStream();
    return;
  }
  const dev = els.deviceSelect.value;
  const decoder = els.decoderSelect.value;
  const certainty = els.certaintySelect.value || "high";
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/live?device=${encodeURIComponent(dev)}&decoder=${encodeURIComponent(decoder)}&certainty=${encodeURIComponent(certainty)}`;
  state.liveEvents = [];
  state.livePrevFrets = Array(NUM_STRINGS).fill(null);
  state.liveSeenDip = Array(NUM_STRINGS).fill(false);
  state.liveProgression = [];
  const ws = new WebSocket(url);
  state.liveSocket = ws;
  els.liveToggleBtn.textContent = "Stop Live";
  setStatus("Live DI Listening", "live");

  ws.onmessage = (event) => {
    const snap = JSON.parse(event.data);
    if (snap.error) {
      setStatus(`Audio error: ${snap.error}`, "idle");
      stopLiveStream();
      return;
    }
    els.latencyBadge.textContent = `Live Hop: ${snap.latency_ms} ms`;
    els.levelMeter.value = Math.min(1, (snap.rms || 0) * 6);
    renderChordSnapshot(snap);
    const nowSec = performance.now() / 1000;
    recordLiveNoteEvents(snap, nowSec);
    renderAsciiTabWindow(state.liveEvents, nowSec - LIVE_WINDOW_SEC, nowSec, nowSec);

    if (snap.symbol && snap.symbol !== "—") {
      const last = state.liveProgression[state.liveProgression.length - 1];
      if (!last || last.symbol !== snap.symbol) {
        state.liveProgression.push({ t: state.liveProgression.length, symbol: snap.symbol, duration: 0.2 });
        if (state.liveProgression.length > 24) state.liveProgression.shift();
        renderProgression(state.liveProgression);
      }
    }
  };
  ws.onclose = () => stopLiveStream();
}

function switchMode(nextMode) {
  state.mode = nextMode;
  const isDemo = nextMode === "demo";
  els.modeDemoBtn.setAttribute("aria-pressed", String(isDemo));
  els.modeLiveBtn.setAttribute("aria-pressed", String(!isDemo));
  els.demoControls.hidden = !isDemo;
  els.liveControls.hidden = isDemo;
  els.audioPlayer.hidden = !isDemo;
  els.levelWrap.hidden = isDemo;
  if (isDemo) stopLiveStream();
  else els.audioPlayer.pause();
}

async function init() {
  const resp = await fetch("/api/catalog");
  const catalog = await resp.json();

  els.trackSelect.replaceChildren(
    ...catalog.tracks.map((t) => {
      const opt = document.createElement("option");
      opt.value = t.track_id;
      opt.textContent = `${t.label} (${t.dataset})`;
      return opt;
    })
  );
  els.decoderSelect.replaceChildren(
    ...catalog.decoders.map((d) => {
      const opt = document.createElement("option");
      opt.value = d.id;
      opt.textContent = d.label;
      return opt;
    })
  );
  els.certaintySelect.replaceChildren(
    ...(catalog.certainty_modes || []).map((c) => {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = c.label;
      return opt;
    })
  );
  els.deviceSelect.replaceChildren(
    ...catalog.audio_inputs.map((dev) => {
      const opt = document.createElement("option");
      opt.value = String(dev.id);
      opt.textContent = `${dev.name} (${dev.channels} ch)`;
      return opt;
    })
  );
  const preferredInput = catalog.audio_inputs.find((d) =>
    /irig|scarlett|focusrite|apollo|guitar|usb audio/i.test(d.name)
  );
  if (preferredInput) {
    els.deviceSelect.value = String(preferredInput.id);
  }

  const onSettingChange = () => {
    if (state.mode === "demo" && state.analysis) {
      loadAndAnalyzeTrack(els.trackSelect.value, false);
    } else if (state.mode === "live" && state.liveSocket) {
      stopLiveStream();
      toggleLiveStream();
    }
  };

  els.modeDemoBtn.addEventListener("click", () => switchMode("demo"));
  els.modeLiveBtn.addEventListener("click", () => switchMode("live"));
  els.analyzeBtn.addEventListener("click", () => loadAndAnalyzeTrack(els.trackSelect.value, true));
  els.decoderSelect.addEventListener("change", onSettingChange);
  els.certaintySelect.addEventListener("change", onSettingChange);
  els.liveToggleBtn.addEventListener("click", toggleLiveStream);
  els.fileUpload.addEventListener("change", (e) => handleFileUpload(e.target.files?.[0]));

  // Auto-load the first GuitarSet chord comping or EGDB clean DI track so UI is alive immediately.
  if (catalog.tracks.length > 0) {
    const preferred = catalog.tracks.find((t) => t.track_id.includes("egdb_201")) || catalog.tracks[0];
    els.trackSelect.value = preferred.track_id;
    await loadAndAnalyzeTrack(preferred.track_id, false);
  }
  syncLoop();
}

init();
