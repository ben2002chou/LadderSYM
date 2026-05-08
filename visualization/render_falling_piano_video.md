# Falling Piano Visualization

Render a piano-tutorial style MP4 from a MIDI file, with optional audio and LadderSYM error-key overlays.

The recommended release workflow is to pass the single `laddersym_output.mid` produced by inference:

- Track 1 extra notes light keys red.
- Track 2 missing notes light keys blue.
- Track 3 correct notes plus Track 1 extra notes are rendered as the yellow falling performance.

## Requirements

Install the Python dependencies from the repository and make sure `ffmpeg` is available on your system path.

```bash
conda activate laddersym
pip install -r requirements.txt
ffmpeg -version
```

## Render the Included Demo

```bash
python visualization/render_falling_piano_video.py \
  --laddersym-output-midi examples/anonymized_twinkle/laddersym_output.mid \
  --audio examples/anonymized_twinkle/mistake.wav \
  --output examples/anonymized_twinkle/twinkle_falling_piano.mp4 \
  --title "Twinkle, Twinkle, Little Star"
```

## Run Inference, Then Render

```bash
python laddersym_test_inference.py \
  --config-dir=config \
  --config-name=config_maestro_prompted \
  model=laddersym_MT3Net \
  path=pretrained/laddersym/checkpoints/maestro/prompted/model.ckpt \
  mistake_file=examples/anonymized_twinkle/mistake.wav \
  score_file=examples/anonymized_twinkle/score.wav \
  prompt_file=examples/anonymized_twinkle/score.mid \
  output_dir=examples/anonymized_twinkle \
  output_mid_name=laddersym_output.mid \
  hydra/job_logging=disabled
```

```bash
python visualization/render_falling_piano_video.py \
  --laddersym-output-midi examples/anonymized_twinkle/laddersym_output.mid \
  --audio examples/anonymized_twinkle/mistake.wav \
  --output examples/anonymized_twinkle/twinkle_falling_piano.mp4 \
  --title "Twinkle, Twinkle, Little Star"
```

## Generic MIDI Mode

If you have separate MIDI files instead of a LadderSYM output MIDI, use the lower-level mode:

```bash
python visualization/render_falling_piano_video.py \
  --performance-midi /path/to/performance.mid \
  --extra-midi /path/to/extra.mid \
  --missed-midi /path/to/missed.mid \
  --audio /path/to/performance.wav \
  --output /path/to/falling_piano.mp4 \
  --title "Piece Name"
```

## Arguments

- `--laddersym-output-midi`: single three-track LadderSYM output MIDI.
- `--performance-midi`: main yellow falling-note layer for generic MIDI mode.
- `--extra-midi`: optional red key-light layer for generic MIDI mode.
- `--missed-midi`: optional blue key-light layer for generic MIDI mode.
- `--audio`: optional audio file muxed into the final MP4.
- `--output`: required final `.mp4` path.
- `--video-fps`: optional output frame rate, defaults to `25`.
- `--title`: optional title text in the upper-left corner.
