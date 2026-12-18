/** Client controller for /debug Visual Capture, Onset Audit & Tab-Diff Studio. */

import { OPEN_MIDI, encodeMonoWav, renderDiffFretboard } from './debug_fretboard.js';

const SNAPSHOT_INTERVAL_MS = 100;
const SNAPSHOT_MAX_WIDTH = 640;

const dom = {
  status: document.getElementById('debug-status'),
  modeFree: document.getElementById('mode-free-btn'),
  modeGuided: document.getElementById('mode-guided-btn'),
  guitarType: document.getElementById('guitar-type-select'),
  decoder: document.getElementById('debug-decoder-select'),
  drillGroup: document.getElementById('drill-group'),
  drillSelect: document.getElementById('drill-select'),
  micNotes: document.getElementById('mic-notes-input'),
  armBtn: document.getElementById('arm-av-btn'),
  recBtn: document.getElementById('record-btn'),
  stopBtn: document.getElementById('stop-btn'),
  saveBtn: document.getElementById('save-take-btn'),
  mirrorBtn: document.getElementById('mirror-btn'),
  guideBtn: document.getElementById('guide-btn'),
  recTimer: document.getElementById('rec-timer'),
  video: document.getElementById('camera-preview'),
  snapshotImg: document.getElementById('snapshot-view'),
  neckGuide: document.getElementById('neck-guide'),
  micMeter: document.getElementById('mic-meter'),
  backToLiveBtn: document.getElementById('back-to-live-btn'),
  takeAudio: document.getElementById('take-audio'),
  mediaHeading: document.getElementById('media-heading'),
  diffStrF1: document.getElementById('diff-string-f1'),
  diffPitchF1: document.getElementById('diff-pitch-f1'),
  predChord: document.getElementById('pred-chord-label'),
  fretSvg: document.getElementById('diff-fretboard-svg'),
  copyPredBtn: document.getElementById('copy-pred-btn'),
  clearGtBtn: document.getElementById('clear-gt-btn'),
  onsetCount: document.getElementById('onset-count'),
  onsetStrip: document.getElementById('onset-strip'),
  capturesList: document.getElementById('captures-list'),
  captureDir: document.getElementById('capture-dir-label'),
};

const state = {
  mode: 'free_play',
  drills: [],
  targetFrets: [null, null, null, null, null, null],
  mediaStream: null,
  audioCtx: null,
  pcmProc: null,
  mediaRecorder: null,
  videoChunks: [],
  pcmChunks: [],
  frameBuffer: [],
  recording: false,
  recStartMs: 0,
  snapTimer: null,
  timerRaf: null,
  lastWavBlob: null,
  lastVideoBlob: null,
  lastAnalysis: null,
  onsetItems: [],
  selectedOnsetIdx: -1,
  loadedTakeId: null,
};

const snapCanvas = document.createElement('canvas');
const snapCtx = snapCanvas.getContext('2d');

function setStatus(text, kind = 'idle') {
  dom.status.textContent = text;
  dom.status.className = `pill pill-${kind}`;
}

function captureVideoFrame(tSec) {
  if (!dom.video.videoWidth || !dom.video.videoHeight) return null;
  const scale = Math.min(1, SNAPSHOT_MAX_WIDTH / dom.video.videoWidth);
  snapCanvas.width = Math.round(dom.video.videoWidth * scale);
  snapCanvas.height = Math.round(dom.video.videoHeight * scale);
  snapCtx.drawImage(dom.video, 0, 0, snapCanvas.width, snapCanvas.height);
  return { t: tSec, dataUrl: snapCanvas.toDataURL('image/jpeg', 0.82) };
}

function findNearestFrame(tSec) {
  if (!state.frameBuffer.length) return '';
  let best = state.frameBuffer[0];
  let bestDt = Math.abs(best.t - tSec);
  for (const item of state.frameBuffer) {
    const dt = Math.abs(item.t - tSec);
    if (dt < bestDt) { best = item; bestDt = dt; }
  }
  return best.dataUrl;
}

function showLiveCamera() {
  dom.snapshotImg.hidden = true;
  dom.video.hidden = false;
  dom.neckGuide.hidden = dom.guideBtn.getAttribute('aria-pressed') !== 'true';
  dom.backToLiveBtn.hidden = true;
  dom.mediaHeading.textContent = 'Camera Feed & Onset Hand Snapshot';
}

function showOnsetSnapshot(idx) {
  state.selectedOnsetIdx = idx;
  const item = state.onsetItems[idx];
  if (!item) return;

  if (item.imageUrl) {
    dom.snapshotImg.src = item.imageUrl;
    dom.snapshotImg.hidden = false;
    dom.video.hidden = true;
    dom.neckGuide.hidden = true;
    dom.backToLiveBtn.hidden = false;
  }
  dom.mediaHeading.textContent = `Onset #${idx + 1} @ ${item.t.toFixed(2)}s (${item.symbol})`;
  dom.predChord.textContent = item.symbol || '—';
  dom.copyPredBtn.disabled = false;
  renderCurrentFretboard();
  renderOnsetStrip();
}

function getCurrentFretPair() {
  const item = state.onsetItems[state.selectedOnsetIdx];
  if (!item) return { predicted: [null, null, null, null, null, null], expected: state.targetFrets };
  return { predicted: item.predictedFrets, expected: item.expectedFrets };
}

function renderCurrentFretboard() {
  const { predicted, expected } = getCurrentFretPair();
  const diff = renderDiffFretboard(dom.fretSvg, {
    predicted,
    expected,
    onToggleFret: (s, f) => {
      const target = state.selectedOnsetIdx >= 0 ? state.onsetItems[state.selectedOnsetIdx].expectedFrets : state.targetFrets;
      target[s] = target[s] === f ? null : f;
      renderCurrentFretboard();
      renderOnsetStrip();
    },
  });
  if (diff) {
    dom.diffStrF1.textContent = `Tab Match: ${Math.round(diff.stringF1 * 100)}%`;
    dom.diffPitchF1.textContent = `Pitch Match: ${Math.round(diff.pitchF1 * 100)}%`;
  } else {
    dom.diffStrF1.textContent = 'Tab Match: —';
    dom.diffPitchF1.textContent = 'Pitch Match: —';
  }
}

function renderOnsetStrip() {
  dom.onsetStrip.replaceChildren();
  if (!state.onsetItems.length) {
    dom.onsetCount.textContent = 'No detected onsets yet — record a take above.';
    return;
  }
  dom.onsetCount.textContent = `${state.onsetItems.length} onset snapshots (click any to inspect hand vs. model)`;
  state.onsetItems.forEach((item, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'onset-card';
    btn.setAttribute('aria-pressed', String(idx === state.selectedOnsetIdx));
    if (item.imageUrl) {
      const img = document.createElement('img');
      img.src = item.imageUrl;
      img.alt = `Hand position at ${item.t.toFixed(2)}s`;
      btn.append(img);
    }
    const meta = document.createElement('div');
    meta.className = 'onset-meta';
    const hasGt = item.expectedFrets.some((v) => v != null);
    meta.innerHTML = `<span>${item.t.toFixed(2)}s</span><strong>${item.symbol}${hasGt ? ' ✓' : ''}</strong>`;
    btn.append(meta);
    btn.addEventListener('click', () => showOnsetSnapshot(idx));
    dom.onsetStrip.append(btn);
  });
}

function renderSavedTakes(takes) {
  dom.capturesList.replaceChildren();
  if (!takes.length) {
    dom.capturesList.textContent = 'No saved custom takes yet.';
    return;
  }
  for (const t of takes) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'capture-item';
    const badge = t.verified ? 'Verified GT' : 'Needs Review';
    btn.innerHTML = `<strong>${t.id}</strong><span>${t.guitar_type} · ${t.duration}s · ${t.num_snapshots} frames · ${badge}</span>`;
    btn.addEventListener('click', () => loadSavedTake(t.id));
    dom.capturesList.append(btn);
  }
}

async function armCameraAndMic() {
  setStatus('Requesting camera + raw mic...', 'loading');
  try {
    state.mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    dom.video.srcObject = state.mediaStream;
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = state.audioCtx.createMediaStreamSource(state.mediaStream);
    state.pcmProc = state.audioCtx.createScriptProcessor(4096, 1, 1);
    const mute = state.audioCtx.createGain();
    mute.gain.value = 0;

    state.pcmProc.onaudioprocess = (ev) => {
      const ch = ev.inputBuffer.getChannelData(0);
      let sum = 0;
      for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
      dom.micMeter.value = Math.min(1, Math.sqrt(sum / ch.length) * 4.5);
      if (state.recording) state.pcmChunks.push(new Float32Array(ch));
    };
    src.connect(state.pcmProc);
    state.pcmProc.connect(mute);
    mute.connect(state.audioCtx.destination);

    dom.recBtn.disabled = false;
    dom.armBtn.textContent = 'Camera & Mic Ready';
    setStatus('Camera & unprocessed mic armed', 'ready');
  } catch (err) {
    setStatus(`Media error: ${err.message}`, 'error');
  }
}

async function startRecording() {
  if (!state.mediaStream || !state.audioCtx) return;
  if (state.audioCtx.state === 'suspended') await state.audioCtx.resume();
  showLiveCamera();
  state.pcmChunks = [];
  state.videoChunks = [];
  state.frameBuffer = [];
  state.loadedTakeId = null;
  state.recording = true;
  state.recStartMs = performance.now();

  const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm';
  state.mediaRecorder = new MediaRecorder(state.mediaStream, { mimeType: mime });
  state.mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) state.videoChunks.push(e.data); };
  state.mediaRecorder.start(250);

  state.snapTimer = window.setInterval(() => {
    const f = captureVideoFrame((performance.now() - state.recStartMs) / 1000);
    if (f) state.frameBuffer.push(f);
  }, SNAPSHOT_INTERVAL_MS);

  const tick = () => {
    if (!state.recording) return;
    dom.recTimer.textContent = `${((performance.now() - state.recStartMs) / 1000).toFixed(1)} s`;
    state.timerRaf = requestAnimationFrame(tick);
  };
  tick();

  dom.recBtn.disabled = true;
  dom.stopBtn.disabled = false;
  dom.saveBtn.disabled = true;
  setStatus('Recording audio + webcam...', 'live');
}

async function stopAndAnalyze() {
  state.recording = false;
  if (state.snapTimer) { window.clearInterval(state.snapTimer); state.snapTimer = null; }
  if (state.timerRaf) { cancelAnimationFrame(state.timerRaf); state.timerRaf = null; }
  dom.stopBtn.disabled = true;
  dom.recBtn.disabled = false;

  const videoDone = new Promise((resolve) => {
    if (!state.mediaRecorder || state.mediaRecorder.state === 'inactive') return resolve();
    state.mediaRecorder.onstop = resolve;
    state.mediaRecorder.stop();
  });
  await videoDone;

  state.lastWavBlob = encodeMonoWav(state.pcmChunks, state.audioCtx.sampleRate);
  state.lastVideoBlob = state.videoChunks.length ? new Blob(state.videoChunks, { type: 'video/webm' }) : null;
  dom.takeAudio.src = URL.createObjectURL(state.lastWavBlob);
  dom.takeAudio.hidden = false;

  setStatus('Running v9 analysis on take...', 'loading');
  const fd = new FormData();
  fd.append('audio', state.lastWavBlob, 'take.wav');
  fd.append('decoder', dom.decoder.value);
  fd.append('certainty', 'balanced');
  if (state.mode === 'guided' && state.targetFrets.some((v) => v != null)) {
    fd.append('expected_frets_json', JSON.stringify(state.targetFrets));
  }

  const resp = await fetch('/api/debug/analyze_take', { method: 'POST', body: fd });
  if (!resp.ok) { setStatus(`Analyze failed (${resp.status})`, 'error'); return; }
  state.lastAnalysis = await resp.json();

  state.onsetItems = (state.lastAnalysis.onset_clusters || []).map((c) => ({
    t: c.t,
    symbol: c.symbol,
    predictedFrets: c.frets.slice(),
    expectedFrets: state.mode === 'guided' ? state.targetFrets.slice() : [null, null, null, null, null, null],
    imageUrl: findNearestFrame(c.t),
  }));

  dom.saveBtn.disabled = false;
  setStatus(`Analyzed (${state.lastAnalysis.inference_ms} ms) · ${state.onsetItems.length} onsets`, 'ready');
  if (state.onsetItems.length) showOnsetSnapshot(0);
  else renderOnsetStrip();
}

function buildVerifiedNotesFromOnsets() {
  const notes = [];
  for (let i = 0; i < state.onsetItems.length; i++) {
    const cur = state.onsetItems[i];
    const endT = i + 1 < state.onsetItems.length ? state.onsetItems[i + 1].t : (state.lastAnalysis?.duration_sec || cur.t + 0.6);
    for (let s = 0; s < 6; s++) {
      const f = cur.expectedFrets[s];
      if (f != null) {
        notes.push({ start: cur.t, end: Math.max(cur.t + 0.12, endT), string: s, fret: f, midi: OPEN_MIDI[s] + f });
      }
    }
  }
  return notes;
}

async function saveCurrentTake() {
  const verifiedNotes = buildVerifiedNotesFromOnsets();
  if (state.loadedTakeId) {
    setStatus('Saving verified labels...', 'loading');
    const resp = await fetch(`/api/debug/takes/${state.loadedTakeId}/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        verified_notes: verifiedNotes,
        onset_snapshots: state.onsetItems.map((it, idx) => ({
          index: idx, t: it.t, image: it.relImage, predicted_frets: it.predictedFrets,
          expected_frets: it.expectedFrets, symbol: it.symbol,
        })),
      }),
    });
    const data = await resp.json();
    renderSavedTakes(data.takes || []);
    setStatus(`Updated labels for ${state.loadedTakeId}`, 'ready');
    return;
  }

  if (!state.lastWavBlob) return;
  setStatus('Saving WAV + video + onset snapshots...', 'loading');
  const payload = {
    guitar_type: dom.guitarType.value,
    mic_notes: dom.micNotes.value.trim(),
    mode: state.mode,
    drill_id: state.mode === 'guided' ? dom.drillSelect.value : null,
    decoder: dom.decoder.value,
    target_frets: state.mode === 'guided' ? state.targetFrets : null,
    predicted_notes: state.lastAnalysis?.note_events || [],
    verified_notes: verifiedNotes,
    onset_snapshots: state.onsetItems.map((it) => ({
      t: it.t, symbol: it.symbol, predicted_frets: it.predictedFrets,
      expected_frets: it.expectedFrets, image_data_url: it.imageUrl,
    })),
  };
  const fd = new FormData();
  fd.append('audio', state.lastWavBlob, 'take.wav');
  if (state.lastVideoBlob) fd.append('video', state.lastVideoBlob, 'video.webm');
  fd.append('payload_json', JSON.stringify(payload));

  const resp = await fetch('/api/debug/save_take', { method: 'POST', body: fd });
  if (!resp.ok) { setStatus(`Save failed (${resp.status})`, 'error'); return; }
  const data = await resp.json();
  state.loadedTakeId = data.take.id;
  renderSavedTakes(data.takes || []);
  setStatus(`Saved ${data.take.id} to data/custom_captures/`, 'ready');
}

async function loadSavedTake(takeId) {
  const resp = await fetch(`/api/debug/takes/${takeId}`);
  if (!resp.ok) return;
  const take = await resp.json();
  state.loadedTakeId = takeId;
  state.lastWavBlob = null;
  dom.takeAudio.src = `/api/debug/takes/${takeId}/files/audio_25k6.wav`;
  dom.takeAudio.hidden = false;
  state.onsetItems = (take.onset_snapshots || []).map((s) => ({
    t: s.t,
    symbol: s.symbol || '—',
    predictedFrets: s.predicted_frets || [null, null, null, null, null, null],
    expectedFrets: s.expected_frets || [null, null, null, null, null, null],
    relImage: s.image,
    imageUrl: `/api/debug/takes/${takeId}/files/${s.image}`,
  }));
  dom.saveBtn.disabled = false;
  setStatus(`Loaded saved take ${takeId}`, 'ready');
  if (state.onsetItems.length) showOnsetSnapshot(0);
  else renderOnsetStrip();
}

function setMode(mode) {
  state.mode = mode;
  dom.modeFree.setAttribute('aria-pressed', String(mode === 'free_play'));
  dom.modeGuided.setAttribute('aria-pressed', String(mode === 'guided'));
  dom.drillGroup.hidden = mode !== 'guided';
  if (mode === 'guided') applySelectedDrill();
  else { state.targetFrets = [null, null, null, null, null, null]; renderCurrentFretboard(); }
}

function applySelectedDrill() {
  const drill = state.drills.find((d) => d.id === dom.drillSelect.value);
  state.targetFrets = drill ? drill.frets.slice() : [null, null, null, null, null, null];
  renderCurrentFretboard();
}

async function bootstrap() {
  const resp = await fetch('/api/debug/bootstrap');
  const data = await resp.json();
  state.drills = data.drills || [];
  dom.captureDir.textContent = data.capture_dir || 'data/custom_captures/';

  for (const d of data.decoders || []) {
    const opt = document.createElement('option');
    opt.value = d.id;
    opt.textContent = d.label;
    dom.decoder.append(opt);
  }
  for (const dr of state.drills) {
    const opt = document.createElement('option');
    opt.value = dr.id;
    opt.textContent = `${dr.category}: ${dr.label}`;
    dom.drillSelect.append(opt);
  }
  renderSavedTakes(data.takes || []);
  renderCurrentFretboard();
}

dom.modeFree.addEventListener('click', () => setMode('free_play'));
dom.modeGuided.addEventListener('click', () => setMode('guided'));
dom.drillSelect.addEventListener('change', applySelectedDrill);
dom.armBtn.addEventListener('click', armCameraAndMic);
dom.recBtn.addEventListener('click', startRecording);
dom.stopBtn.addEventListener('click', stopAndAnalyze);
dom.saveBtn.addEventListener('click', saveCurrentTake);
dom.backToLiveBtn.addEventListener('click', showLiveCamera);
dom.mirrorBtn.addEventListener('click', () => {
  const on = dom.mirrorBtn.getAttribute('aria-pressed') !== 'true';
  dom.mirrorBtn.setAttribute('aria-pressed', String(on));
  dom.video.classList.toggle('mirrored', on);
});
dom.guideBtn.addEventListener('click', () => {
  const on = dom.guideBtn.getAttribute('aria-pressed') !== 'true';
  dom.guideBtn.setAttribute('aria-pressed', String(on));
  if (!dom.video.hidden) dom.neckGuide.hidden = !on;
});
dom.copyPredBtn.addEventListener('click', () => {
  const item = state.onsetItems[state.selectedOnsetIdx];
  if (!item) return;
  item.expectedFrets = item.predictedFrets.slice();
  renderCurrentFretboard();
  renderOnsetStrip();
});
dom.clearGtBtn.addEventListener('click', () => {
  if (state.selectedOnsetIdx >= 0) state.onsetItems[state.selectedOnsetIdx].expectedFrets = [null, null, null, null, null, null];
  else state.targetFrets = [null, null, null, null, null, null];
  renderCurrentFretboard();
  renderOnsetStrip();
});

bootstrap();
