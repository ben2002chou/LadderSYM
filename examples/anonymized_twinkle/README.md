# Anonymized Twinkle Demo

This directory contains a small anonymized real-audio example for testing LadderSYM inference and the falling-piano visualization.

## Files

- `mistake.wav`: performance audio with mistakes.
- `score.wav`: synthesized score-reference audio.
- `score.mid`: symbolic score prompt used by prompted inference.
- `mistake.mid`: companion performance MIDI for visualization/debugging.
- `laddersym_output.mid`: precomputed LadderSYM output MIDI with extra, missing, and correct tracks.

## Render the Precomputed Output

```bash
python visualization/render_falling_piano_video.py \
  --laddersym-output-midi examples/anonymized_twinkle/laddersym_output.mid \
  --audio examples/anonymized_twinkle/mistake.wav \
  --output examples/anonymized_twinkle/twinkle_falling_piano.mp4 \
  --title "Twinkle, Twinkle, Little Star"
```

## Regenerate the Output MIDI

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
