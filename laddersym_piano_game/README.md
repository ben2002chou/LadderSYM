# LadderSym Live Piano App

This optional web app runs the prompted MAESTRO-E LadderSym checkpoint against
live browser audio. It displays correct, missed, and extra notes on a piano
roll while a player performs one of three bundled public-domain melodies.

The browser sends PCM audio, not MIDI note events. A computer keyboard or Web
MIDI keyboard only controls the browser synthesizer and its blue local preview.

## Requirements

- The LadderSym Python environment from the repository root.
- A CUDA GPU for interactive inference.
- The official prompted MAESTRO-E checkpoint.
- A recent Chromium, Firefox, or Safari browser with Web Audio support.
- HTTPS or `localhost` when microphone or Web MIDI permissions are required.

Download only the prompted checkpoints if they are not installed already:

```bash
python setup_laddersym_assets.py --datasets none --checkpoints prompted
```

The default checkpoint path is:

```text
pretrained/laddersym/checkpoints/maestro/prompted/model.ckpt
```

## Start the app

From the repository root:

```bash
conda activate laddersym
python -m laddersym_piano_game.server
```

Open <http://127.0.0.1:8799>. The server binds only to loopback by default.

Use a different checkpoint, port, or artifact directory when needed:

```bash
python -m laddersym_piano_game.server \
  --checkpoint /path/to/model.ckpt \
  --asset-root artifacts/live_piano_app \
  --capture-root artifacts/live_piano_app/captures \
  --port 8799
```

The checkpoint can also be set with `LADDERSYM_LIVE_CHECKPOINT`; generated
assets can be redirected with `LADDERSYM_LIVE_ASSETS`.

### Remote GPU server

Start the app on the GPU machine, binding to its private interfaces:

```bash
python -m laddersym_piano_game.server --host 0.0.0.0 --port 8799
```

Forward it from your laptop:

```bash
ssh -N -L 8799:127.0.0.1:8799 user@gpu-host
```

Then open <http://127.0.0.1:8799>. If local port 8799 is occupied, use a
different local port, for example `-L 18801:127.0.0.1:8799`, and open
`http://127.0.0.1:18801`.

The built-in server has no authentication. Do not expose it directly to the
public internet.

## Play

1. Select Ode to Joy, Mary Had a Little Lamb, or Twinkle Twinkle.
2. Choose `Browser piano audio` or `Microphone / audio interface`.
3. Optionally connect a Web MIDI keyboard. MIDI stays in the browser.
4. Press Start or Space. Two count-in beats play before capture begins.
5. Play the gray score blocks. Green is correct, yellow is missed, red is
   extra, and blue is the browser-only key preview.

For microphone input, headphones are strongly recommended. Speaker playback
of the reference can leak into the microphone and look indistinguishable from
a correct performance. `Mic echo cancel` reduces that leakage but may add
capture latency; with headphones, disable it for the lowest latency.

## Latency and inference modes

The default `cached_full_history_streaming` mode uses decoder KV caching and
re-evaluates the accumulated take once per second. The first request uses 1.25
seconds of real audio plus two seconds of synthetic left context. The context
prevents the first score event from falling on the model boundary and is not
shown in the game clock.

Available modes:

```text
native
cached_streaming
cached_overlap_streaming
cached_full_history_streaming
```

Select one with `--decoder-mode`. The cached full-history mode is the tested
interactive default. Inference time still grows with piece length; the bundled
pieces are deliberately short.

## Outputs and privacy

The server retains:

- `captures/latest_take.wav` and `captures/latest_take.json`;
- a bounded history of the 32 most recent completed takes under
  `captures/recent/`;
- up to 64 inference responses in memory at `/api/debug/recent`.

Captured WAV files may contain microphone audio. Keep the capture directory
private and delete it when it is no longer needed. Set `--capture-root` to a
temporary location to opt into automatic cleanup outside this app.

## Architecture

```text
keyboard/Web MIDI ──local control──> browser synthesizer ─┐
microphone/audio interface ────────────────────────────────┼─> PCM16 WAV
                                                          │
score MIDI + synthesized score audio ─> LadderSym prompt/reference
                                                          │
PCM window + score prompt ─> cached decoder ─> 3 error tracks
                                            └─> score/audio invariants
                                                └─> piano-roll display
```

The server never accepts played MIDI notes. Score reconciliation operates on
LadderSym's audio-derived tracks and the known score. Conservative invariants
remove impossible missed notes, reclassify score-incompatible correct notes,
and prevent correct/extra events in digital silence.

## Add a bundled piece

Add a `GamePiece` factory in `piece.py` and include it in `game_pieces()`. Keep
the score short, monophonic, and within the displayed keyboard range (MIDI
48–76). MIDI and reference WAV assets are generated on first launch.

## Validation

Install development dependencies and run CPU tests:

```bash
pip install -r requirements-dev.txt
pytest -q tests/test_laddersym_piano_game.py
node --check laddersym_piano_game/app.js
```

Run an end-to-end checkpoint smoke test on a CUDA machine:

```bash
python -m laddersym_piano_game.smoke \
  --checkpoint pretrained/laddersym/checkpoints/maestro/prompted/model.ckpt \
  --output artifacts/live_piano_app/smoke.json
```

The smoke test renders every bundled piece, runs real LadderSym inference, and
writes per-track counts and timing to JSON.

## Troubleshooting

- **Microphone or MIDI permission is missing:** use `localhost` or HTTPS and
  grant browser permission.
- **Everything is predicted correct with microphone input:** reference audio
  is probably leaking from speakers. Use headphones or enable echo cancellation.
- **The first note is missing:** verify the default full-history mode is in use;
  it supplies the required two-second left context.
- **The page is stale after an update:** hard-refresh the browser.
- **`Address already in use`:** stop the old server or choose another port.
- **CUDA is unavailable:** launch on a CUDA machine or pass an explicit device;
  CPU inference is supported for diagnostics but is not interactive.
- **A take appears inconsistent:** inspect `captures/latest_take.json`, which
  contains raw model tracks, post-invariant tracks, reconciliation metadata,
  and inference timing.

## Known limitations

- The app is a research demo, not a calibrated pedagogical assessment.
- Microphone reference leakage can be information-theoretically ambiguous.
- The bundled additive score synthesizer prioritizes portability over realism.
- Experimental adaptive tempo following is off unless the server is launched
  with `--audio-tempo-following` and the browser toggle is enabled.
