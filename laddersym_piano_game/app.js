const state = {
  config: null,
  audioContext: null,
  master: null,
  capture: null,
  silent: null,
  micStream: null,
  chunks: [],
  starting: false,
  recording: false,
  startedAt: 0,
  timer: null,
  analysisTimer: null,
  analysisBusy: false,
  lastAnalysisStartedAt: 0,
  pendingFinal: false,
  overlapBootstrapped: false,
  scoreTimeScale: 1.0,
  scoreTimeOffset: 0.0,
  tempoInvalidStreak: 0,
  takeId: 0,
  scoreAudio: null,
  prediction: { extra: [], missed: [], correct: [] },
  played: [],
  activeNotes: new Map(),
};

const keyMap = {
  a: 60, w: 61, s: 62, e: 63, d: 64, f: 65, t: 66,
  g: 67, y: 68, h: 69, u: 70, j: 71, k: 72,
};
const black = new Set([1, 3, 6, 8, 10]);
const $ = (id) => document.getElementById(id);
const lowerBoundSeconds = (value) => (Math.floor(value * 10000) / 10000).toFixed(4);

async function boot() {
  const response = await fetch('/api/config');
  state.config = await response.json();
  const pieces = state.config.pieces || [state.config.piece];
  for (const piece of pieces) {
    const option = document.createElement('option');
    option.value = piece.piece_id;
    option.textContent = piece.title.replace(' — easy melody', '');
    $('pieceSelect').appendChild(option);
  }
  $('pieceSelect').value = state.config.piece.piece_id;
  selectPiece(state.config.piece.piece_id);
  const reconciliation = state.config.score_reconciliation ? ' · score-reconciled' : '';
  $('modelBadge').textContent = `${state.config.model} · ${state.config.decoder_mode || 'native'}${reconciliation}`;
  $('adaptiveTempoLabel').hidden = !state.config.audio_tempo_following;
  buildKeyboard();
  drawScore();
}

function selectPiece(pieceId) {
  if (!state.config || state.recording || state.starting) return;
  const piece = (state.config.pieces || [state.config.piece])
    .find((candidate) => candidate.piece_id === pieceId);
  if (!piece) return;
  if (state.scoreAudio) state.scoreAudio.pause();
  state.config.piece = piece;
  const audioBase = state.config.score_audio_url || '/api/score.wav';
  state.scoreAudio = new Audio(`${audioBase}?piece=${encodeURIComponent(piece.piece_id)}`);
  state.scoreAudio.preload = 'auto';
  state.scoreAudio.volume = 0.42;
  $('pieceSelect').value = piece.piece_id;
  $('pieceTitle').textContent = piece.title;
  state.prediction = { extra: [], missed: [], correct: [] };
  state.played = [];
  state.startedAt = 0;
  $('elapsed').textContent = '0.0';
  updateCounts();
  drawScore();
  setStatus('Ready');
}

function ensureAudio() {
  if (state.audioContext) return state.audioContext;
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error('Web Audio is unavailable in this browser');
  const context = new AudioContextClass({ latencyHint: 'interactive' });
  state.audioContext = context;
  state.master = context.createGain();
  state.master.gain.value = 0.30;
  state.master.connect(context.destination);
  const createProcessor = context.createScriptProcessor || context.createJavaScriptNode;
  if (!createProcessor) throw new Error('This browser does not expose a PCM audio capture API');
  state.capture = createProcessor.call(context, 2048, 1, 1);
  state.silent = context.createGain();
  state.silent.gain.value = 0;
  state.capture.connect(state.silent).connect(context.destination);
  state.capture.onaudioprocess = (event) => {
    if (!state.recording) return;
    state.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
  };
  return context;
}

async function configureInput() {
  const context = ensureAudio();
  await context.resume();
  if (state.micStream) {
    state.micStream.getTracks().forEach((track) => track.stop());
    state.micStream = null;
  }
  try { state.master.disconnect(state.capture); } catch (_) {}
  if ($('inputMode').value === 'mic') {
    const referencePlaying = $('guidePlayback').checked;
    const echoCancellation = referencePlaying && $('echoCancellation').checked;
    state.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        // Without AEC, speaker playback of the known score can dominate the
        // microphone and is indistinguishable from a correct performance.
        echoCancellation,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    context.createMediaStreamSource(state.micStream).connect(state.capture);
    if (state.scoreAudio) state.scoreAudio.volume = referencePlaying ? 0.20 : 0.42;
    $('instruction').textContent = referencePlaying && echoCancellation
      ? 'Microphone waveform is feeding LadderSym · echo cancellation enabled. Headphones are still strongly recommended; speaker bleed can look exactly like correct playing.'
      : referencePlaying
        ? 'Low-latency microphone mode · use headphones. Speaker bleed can look exactly like correct playing.'
      : 'Microphone waveform is feeding LadderSym.';
  } else {
    if (state.scoreAudio) state.scoreAudio.volume = 0.42;
    state.master.connect(state.capture);
    $('instruction').textContent = 'Browser synth waveform is feeding LadderSym; MIDI only triggers the synth.';
  }
}

function synthNoteOn(pitch, velocity = 100) {
  if (state.activeNotes.has(pitch)) return;
  const context = ensureAudio();
  const now = context.currentTime;
  const gain = context.createGain();
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(Math.max(0.025, velocity / 127 * 0.24), now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.055, now + 0.55);
  gain.connect(state.master);
  const partials = [
    [1, 1.0, 'triangle'], [2, 0.30, 'sine'], [3, 0.13, 'sine'], [4, 0.06, 'sine'],
  ].map(([ratio, level, type]) => {
    const osc = context.createOscillator();
    const partialGain = context.createGain();
    osc.type = type;
    osc.frequency.value = 440 * Math.pow(2, (pitch - 69) / 12) * ratio;
    partialGain.gain.value = level;
    osc.connect(partialGain).connect(gain);
    osc.start(now);
    return osc;
  });
  const preview = state.recording ? {
    pitch,
    start: takeSeconds(),
    end: null,
    velocity,
  } : null;
  if (preview) state.played.push(preview);
  state.activeNotes.set(pitch, { gain, partials, preview });
  document.querySelector(`[data-pitch="${pitch}"]`)?.classList.add('active');
  if (preview) drawScore();
}

function synthNoteOff(pitch) {
  const voice = state.activeNotes.get(pitch);
  if (!voice) return;
  const now = state.audioContext.currentTime;
  voice.gain.gain.cancelScheduledValues(now);
  voice.gain.gain.setValueAtTime(Math.max(0.0001, voice.gain.gain.value), now);
  voice.gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.45);
  voice.partials.forEach((osc) => osc.stop(now + 0.48));
  if (voice.preview) {
    voice.preview.end = Math.max(voice.preview.start + 0.05, takeSeconds());
    drawScore();
  }
  state.activeNotes.delete(pitch);
  document.querySelector(`[data-pitch="${pitch}"]`)?.classList.remove('active');
}

function buildKeyboard() {
  const keyboard = $('keyboard');
  for (let pitch = 48; pitch <= 76; pitch += 1) {
    const key = document.createElement('div');
    key.className = `key ${black.has(pitch % 12) ? 'black' : 'white'}`;
    key.dataset.pitch = pitch;
    const computerKey = Object.entries(keyMap).find(([, value]) => value === pitch)?.[0] || '';
    key.innerHTML = `<span>${computerKey.toUpperCase()}</span>`;
    key.onpointerdown = (event) => { event.preventDefault(); synthNoteOn(pitch); };
    key.onpointerup = () => synthNoteOff(pitch);
    key.onpointerleave = () => synthNoteOff(pitch);
    keyboard.appendChild(key);
  }
}

async function connectMidi() {
  if (!navigator.requestMIDIAccess) {
    setStatus('Web MIDI is unavailable in this browser');
    return;
  }
  const access = await navigator.requestMIDIAccess();
  for (const input of access.inputs.values()) {
    input.onmidimessage = ({ data }) => {
      const [status, pitch, velocity] = data;
      const command = status & 0xf0;
      if (command === 0x90 && velocity > 0) synthNoteOn(pitch, velocity);
      if (command === 0x80 || (command === 0x90 && velocity === 0)) synthNoteOff(pitch);
    };
  }
  $('midiButton').textContent = `${access.inputs.size} MIDI input${access.inputs.size === 1 ? '' : 's'}`;
}

async function start() {
  if (state.recording || state.starting) return;
  state.starting = true;
  $('startButton').disabled = true;
  $('pieceSelect').disabled = true;
  try {
    await configureInput();
    state.takeId += 1;
    state.chunks = [];
    state.prediction = { extra: [], missed: [], correct: [] };
    state.played = [];
    state.overlapBootstrapped = false;
    state.scoreTimeScale = 1.0;
    state.scoreTimeOffset = 0.0;
    state.tempoInvalidStreak = 0;
    state.analysisBusy = false;
    state.pendingFinal = false;
    if ($('guidePlayback').checked) {
      const beatSeconds = 60 / (state.config.piece.bpm || 90);
      setStatus('Count-in · 2');
      playCountInClick(880);
      await new Promise((resolve) => setTimeout(resolve, beatSeconds * 1000));
      setStatus('Count-in · 1');
      playCountInClick(1100);
      await new Promise((resolve) => setTimeout(resolve, beatSeconds * 1000));
    }
    // The count-in is deliberately outside the take. This keeps both the
    // captured waveform and score clock at exactly zero on the first beat.
    state.chunks = [];
    state.startedAt = performance.now();
    state.recording = true;
    // Capture and the game clock must be live before reference playback. If
    // audio initialization takes a second (common on Safari), starting the
    // guide first silently discards the opening notes and offsets the score.
    if ($('guidePlayback').checked && state.scoreAudio) {
      state.scoreAudio.currentTime = 0;
      await state.scoreAudio.play();
    }
    state.starting = false;
    $('stopButton').disabled = false;
    setStatus('Playing · LadderSym will check the first phrase');
    state.timer = setInterval(updateClock, 50);
    scheduleAnalysis(state.config.analysis_interval_seconds * 1000);
    drawScore();
  } catch (error) {
    if (state.scoreAudio) state.scoreAudio.pause();
    state.starting = false;
    state.recording = false;
    state.startedAt = 0;
    $('startButton').disabled = false;
    $('pieceSelect').disabled = false;
    $('stopButton').disabled = true;
    setStatus(`Could not start: ${error.message}`);
    throw error;
  }
}

function playCountInClick(frequency) {
  const context = ensureAudio();
  const now = context.currentTime;
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.frequency.value = frequency;
  gain.gain.setValueAtTime(0.08, now);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.07);
  oscillator.connect(gain).connect(context.destination);
  oscillator.start(now);
  oscillator.stop(now + 0.08);
}

function reportUiError(error) {
  const message = error?.message || String(error);
  setStatus(`Browser error: ${message}`);
  fetch('/api/client-error', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, userAgent: navigator.userAgent }),
  }).catch(() => {});
}

async function stop() {
  if (!state.recording) return;
  state.recording = false;
  if (state.scoreAudio) state.scoreAudio.pause();
  clearInterval(state.timer);
  clearTimeout(state.analysisTimer);
  $('startButton').disabled = false;
  $('pieceSelect').disabled = false;
  $('stopButton').disabled = true;
  updateClock();
  if (state.analysisBusy) state.pendingFinal = true;
  else await analyze(true);
  setStatus('Take complete');
}

function scheduleAnalysis(delayMs) {
  clearTimeout(state.analysisTimer);
  state.analysisTimer = setTimeout(() => analyze(false), Math.max(0, delayMs));
}

function takeSeconds() {
  return state.startedAt ? Math.max(0, (performance.now() - state.startedAt) / 1000) : 0;
}

function recentAudio(seconds, initialPadding = 'none') {
  const size = state.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const combined = new Float32Array(size);
  let offset = 0;
  for (const chunk of state.chunks) { combined.set(chunk, offset); offset += chunk.length; }
  const target = Math.ceil(seconds * state.audioContext.sampleRate);
  if (initialPadding !== 'none' && combined.length < target) {
    const audio = new Float32Array(target);
    const offset = initialPadding === 'left' ? target - combined.length : 0;
    audio.set(combined, offset);
    return {
      audio,
      startSeconds: initialPadding === 'left'
        ? (combined.length - target) / state.audioContext.sampleRate
        : 0,
      validBeforeSeconds: initialPadding === 'left'
        ? target / state.audioContext.sampleRate
        : combined.length / state.audioContext.sampleRate,
      actualSeconds: combined.length / state.audioContext.sampleRate,
    };
  }
  const keep = Math.min(combined.length, target);
  const start = combined.length - keep;
  return {
    audio: combined.slice(start),
    startSeconds: start / state.audioContext.sampleRate,
    validBeforeSeconds: keep / state.audioContext.sampleRate,
    actualSeconds: combined.length / state.audioContext.sampleRate,
  };
}

function completeAudio(initialContextSeconds = 0) {
  const size = state.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const contextSamples = Math.round(initialContextSeconds * state.audioContext.sampleRate);
  const audio = new Float32Array(contextSamples + size);
  let offset = contextSamples;
  for (const chunk of state.chunks) { audio.set(chunk, offset); offset += chunk.length; }
  return {
    audio,
    startSeconds: -initialContextSeconds,
    validBeforeSeconds: audio.length / state.audioContext.sampleRate,
    actualSeconds: size / state.audioContext.sampleRate,
  };
}

function resample(input, sourceRate, targetRate) {
  if (sourceRate === targetRate) return input;
  const output = new Float32Array(Math.max(1, Math.round(input.length * targetRate / sourceRate)));
  const scale = sourceRate / targetRate;
  for (let i = 0; i < output.length; i += 1) {
    const x = i * scale;
    const left = Math.floor(x);
    const right = Math.min(input.length - 1, left + 1);
    const mix = x - left;
    output[i] = input[left] * (1 - mix) + input[right] * mix;
  }
  return output;
}

function wavBlob(floatAudio, sourceRate) {
  const audio = resample(floatAudio, sourceRate, 16000);
  const buffer = new ArrayBuffer(44 + audio.length * 2);
  const view = new DataView(buffer);
  const text = (offset, value) => [...value].forEach((char, i) => view.setUint8(offset + i, char.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + audio.length * 2, true); text(8, 'WAVE');
  text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, 'data');
  view.setUint32(40, audio.length * 2, true);
  audio.forEach((sample, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true));
  return {
    blob: new Blob([buffer], { type: 'audio/wav' }),
    durationSeconds: audio.length / 16000,
  };
}

async function analyze(final = false) {
  if (state.analysisBusy) {
    if (final) state.pendingFinal = true;
    return;
  }
  if (!state.recording && !final) return;
  if (!state.audioContext) return;
  const window = state.config.full_history
    ? completeAudio(state.config.initial_context_seconds ?? 0)
    : recentAudio(
      state.config.analysis_window_seconds ?? 4.5,
      state.config.initial_padding ?? 'none',
    );
  // Two seconds of synthetic left context keeps the model input safely above
  // its minimum even with 1.25 s of real audio. Controlled partial-score
  // probes showed the first correct event at 1.25 s; 1.0 s was unstable.
  const minimumCapture = state.config.full_history
    ? 1.25
    : state.config.minimum_capture_seconds ?? 2.0;
  if (window.actualSeconds < minimumCapture) {
    if (state.recording) {
      setStatus(`Buffering audio… ${window.actualSeconds.toFixed(1)}/${minimumCapture.toFixed(1)}s`);
      scheduleAnalysis((minimumCapture - window.actualSeconds) * 1000);
    }
    return;
  }
  if (window.audio.length < state.audioContext.sampleRate * 2) return;
  state.analysisBusy = true;
  const takeId = state.takeId;
  state.lastAnalysisStartedAt = performance.now();
  setStatus(final ? 'Final LadderSym check…' : 'LadderSym is listening…');
  try {
    let retainAfter = state.config.retain_after_seconds ?? 0;
    let retainBefore = state.config.retain_before_seconds
      ?? state.config.analysis_window_seconds ?? 4.5;
    if (state.config.full_history) {
      retainAfter = state.config.initial_context_seconds ?? 0;
      retainBefore = window.audio.length / state.audioContext.sampleRate;
    }
    const bootstrap = state.config.decoder_mode === 'cached_overlap_streaming'
      && !state.overlapBootstrapped
      && window.startSeconds >= -0.01
      && window.actualSeconds >= (state.config.analysis_window_seconds ?? 3.5) - 0.01;
    if (bootstrap) {
      // Revisit the beginning once with a completely real window, retaining
      // both seconds that were previously covered speculatively.
      retainAfter = 0;
      retainBefore = 2;
    }
    const upload = wavBlob(window.audio, state.audioContext.sampleRate);
    // Resampling rounds to a whole 16 kHz sample. Keep interval headers on
    // that exact uploaded timeline instead of the slightly longer source one.
    retainBefore = Math.min(retainBefore, upload.durationSeconds);
    const validBefore = Math.min(window.validBeforeSeconds, upload.durationSeconds);
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: {
        'Content-Type': 'audio/wav',
        'X-LadderSym-Window-Start': window.startSeconds.toFixed(4),
        'X-LadderSym-Retain-After': retainAfter.toFixed(4),
        'X-LadderSym-Retain-Before': lowerBoundSeconds(retainBefore),
        'X-LadderSym-Valid-Before': lowerBoundSeconds(validBefore),
        'X-LadderSym-Score-Time-Scale': (
          state.config.audio_tempo_following && $('adaptiveTempo').checked
            ? state.scoreTimeScale : 1.0
        ).toFixed(4),
        'X-LadderSym-Score-Time-Offset': (
          state.config.audio_tempo_following && $('adaptiveTempo').checked
            ? state.scoreTimeOffset : 0.0
        ).toFixed(4),
        'X-LadderSym-Final': final ? '1' : '0',
        'X-LadderSym-Take-Id': String(takeId),
        'X-LadderSym-Piece': state.config.piece.piece_id,
        'X-LadderSym-Input-Mode': $('inputMode').value,
        'X-LadderSym-Guide-Playback': $('guidePlayback').checked ? '1' : '0',
      },
      body: upload.blob,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'analysis failed');
    if (takeId !== state.takeId) return;
    const tempoEstimate = result.score_time_estimate;
    const strongTempoEstimate = tempoEstimate?.confident
      && tempoEstimate.matched_notes >= 8
      && tempoEstimate.median_residual != null
      && tempoEstimate.median_residual <= 0.04;
    const adaptiveTempoEnabled = state.config.audio_tempo_following && $('adaptiveTempo').checked;
    if (adaptiveTempoEnabled && strongTempoEstimate) {
      // Quantization prevents phase-vocoder cache churn while staying within
      // the estimator's validated ±0.005 tempo error envelope.
      state.scoreTimeScale = Math.round(tempoEstimate.scale * 100) / 100;
      state.scoreTimeOffset = Math.round(tempoEstimate.offset * 50) / 50;
      state.tempoInvalidStreak = 0;
    } else if (
      adaptiveTempoEnabled
      && tempoEstimate?.matched_notes >= 8
      && (state.scoreTimeScale !== 1.0 || state.scoreTimeOffset !== 0.0)
    ) {
      state.tempoInvalidStreak += 1;
      if (state.tempoInvalidStreak >= 2) {
        state.scoreTimeScale = 1.0;
        state.scoreTimeOffset = 0.0;
        state.tempoInvalidStreak = 0;
      }
    }
    const display = selectDisplayNotes(result);
    mergeWindowPrediction(
      display.notes,
      result.replace_from ?? result.window_start,
      result.replace_before ?? Number.POSITIVE_INFINITY,
    );
    if (bootstrap) state.overlapBootstrapped = true;
    updateCounts();
    drawScore();
    setStatus(state.recording
      ? `Updated through ${result.stable_before.toFixed(1)}s · ${result.inference_seconds.toFixed(1)}s compute · ${display.route}${adaptiveTempoEnabled ? ` · tempo ${state.scoreTimeScale.toFixed(2)}×` : ''}`
      : 'Take complete');
  } catch (error) {
    setStatus(`Analysis error: ${error.message}`);
  } finally {
    if (takeId !== state.takeId) return;
    state.analysisBusy = false;
    if (state.pendingFinal) {
      state.pendingFinal = false;
      analyze(true);
    } else if (state.recording) {
      const period = state.config.analysis_interval_seconds * 1000;
      scheduleAnalysis(period - (performance.now() - state.lastAnalysisStartedAt));
    }
  }
}

function mergeWindowPrediction(notes, replaceFrom, replaceBefore) {
  for (const kind of Object.keys(state.prediction)) {
    const previous = state.prediction[kind].filter(
      (note) => note.start < replaceFrom - 0.01 || note.start >= replaceBefore - 0.01,
    );
    state.prediction[kind] = [...previous, ...(notes[kind] || [])]
      .sort((left, right) => left.start - right.start || left.pitch - right.pitch);
  }
}

function pitchSequenceTiming(score, performed) {
  const table = Array.from({ length: score.length + 1 }, () =>
    Array.from({ length: performed.length + 1 }, () => ({ matches: 0, cost: 0 })));
  for (let i = 0; i <= score.length; i += 1) {
    for (let j = 0; j <= performed.length; j += 1) {
      if (i === 0 && j === 0) continue;
      const candidates = [];
      if (i) candidates.push(table[i - 1][j]);
      if (j) candidates.push(table[i][j - 1]);
      if (i && j && score[i - 1].pitch === performed[j - 1].pitch) {
        const previous = table[i - 1][j - 1];
        candidates.push({
          matches: previous.matches + 1,
          cost: previous.cost + Math.abs(score[i - 1].start - performed[j - 1].start),
        });
      }
      table[i][j] = candidates.reduce((best, candidate) =>
        candidate.matches > best.matches
          || (candidate.matches === best.matches && candidate.cost < best.cost)
          ? candidate : best);
    }
  }
  const result = table[score.length][performed.length];
  return {
    similarity: result.matches / Math.max(1, Math.min(score.length, performed.length)),
    timingError: result.cost / Math.max(1, result.matches),
  };
}

function selectDisplayNotes(result) {
  const raw = result.raw_notes;
  if (!raw) {
    return { notes: result.notes, route: result.reconciliation?.route || 'native' };
  }
  if (result.reconciliation?.route !== 'monophonic_score_reconciliation') {
    return { notes: raw, route: 'native audio' };
  }
  const score = state.config.piece.notes.filter(
    (note) => note.start < result.stable_before + 0.01,
  );
  const performed = [...(raw.correct || []), ...(raw.extra || [])]
    .sort((left, right) => left.start - right.start || left.pitch - right.pitch)
    .filter((note, index, notes) => !notes.slice(Math.max(0, index - 4), index).some(
      (previous) => previous.pitch === note.pitch && Math.abs(previous.start - note.start) <= 0.06,
    ));
  const timing = pitchSequenceTiming(score, performed);
  const correctFraction = (raw.correct || []).length / Math.max(1, performed.length);
  const nativeTempoDrift = timing.similarity >= 0.7
    && timing.timingError > 0.42 && correctFraction >= 0.65;
  const repeatedPitchFallback = timing.similarity < 0.6 && correctFraction >= 0.9;
  if (nativeTempoDrift || !repeatedPitchFallback) {
    return { notes: raw, route: 'native tempo-following' };
  }
  return { notes: result.notes, route: result.reconciliation?.route || 'reconciled' };
}

function updateClock() {
  const elapsed = state.startedAt ? (performance.now() - state.startedAt) / 1000 : 0;
  $('elapsed').textContent = elapsed.toFixed(1);
  drawScore();
  if (state.recording && elapsed >= state.config.piece.duration) stop();
}

function updateCounts() {
  $('correctCount').textContent = state.prediction.correct.length;
  $('missedCount').textContent = state.prediction.missed.length;
  $('extraCount').textContent = state.prediction.extra.length;
}

function drawScore() {
  if (!state.config) return;
  const canvas = $('score');
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr; canvas.height = height * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const margin = { left: 34, right: 18, top: 18, bottom: 28 };
  const duration = state.config.piece.duration;
  const minPitch = 58, maxPitch = 69;
  const x = (time) => margin.left + time / duration * (width - margin.left - margin.right);
  const y = (pitch) => margin.top + (maxPitch - pitch) / (maxPitch - minPitch + 1) * (height - margin.top - margin.bottom);
  const rowH = (height - margin.top - margin.bottom) / (maxPitch - minPitch + 1);
  ctx.strokeStyle = '#242b34'; ctx.lineWidth = 1;
  for (let pitch = minPitch; pitch <= maxPitch; pitch += 1) {
    ctx.beginPath(); ctx.moveTo(margin.left, y(pitch) + rowH); ctx.lineTo(width - margin.right, y(pitch) + rowH); ctx.stroke();
  }
  ctx.fillStyle = '#596270'; ctx.font = '11px system-ui';
  for (let sec = 0; sec <= duration; sec += 4) {
    ctx.fillText(`${sec}s`, x(sec), height - 8);
  }
  for (const note of state.config.piece.notes) {
    ctx.fillStyle = '#596270';
    ctx.fillRect(x(note.start), y(note.pitch) + 2, Math.max(3, x(note.end) - x(note.start)), rowH - 4);
  }
  ctx.fillStyle = '#5fb4ff';
  const previewEnd = Math.min(duration, takeSeconds());
  for (const note of state.played) {
    const end = Math.min(duration, note.end ?? previewEnd);
    ctx.fillRect(x(note.start), y(note.pitch) + 3, Math.max(3, x(end) - x(note.start)), rowH - 6);
  }
  const colors = { correct: '#52d68b', missed: '#ffc857', extra: '#ff6b6b' };
  for (const [kind, notes] of Object.entries(state.prediction)) {
    ctx.fillStyle = colors[kind];
    for (const note of notes) {
      ctx.fillRect(x(note.start), y(note.pitch) + 1, Math.max(4, x(note.end) - x(note.start)), rowH - 2);
    }
  }
  if (state.startedAt) {
    const elapsed = Math.min(duration, takeSeconds());
    ctx.strokeStyle = '#c8ff45'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x(elapsed), margin.top); ctx.lineTo(x(elapsed), height - margin.bottom); ctx.stroke();
  }
}

function setStatus(message) { $('status').textContent = message; }

document.addEventListener('keydown', (event) => {
  if (event.repeat) return;
  if (event.code === 'Space') {
    event.preventDefault();
    (state.recording ? stop() : start()).catch(reportUiError);
    return;
  }
  if (keyMap[event.key]) synthNoteOn(keyMap[event.key]);
});
document.addEventListener('keyup', (event) => { if (keyMap[event.key]) synthNoteOff(keyMap[event.key]); });
$('startButton').onclick = () => start().catch(reportUiError);
$('stopButton').onclick = () => stop().catch(reportUiError);
$('midiButton').onclick = () => connectMidi().catch(reportUiError);
$('pieceSelect').onchange = (event) => selectPiece(event.target.value);
window.addEventListener('resize', drawScore);
window.addEventListener('error', (event) => reportUiError(event.error || event.message));
window.addEventListener('unhandledrejection', (event) => reportUiError(event.reason));
boot().catch((error) => setStatus(`Startup error: ${error.message}`));
