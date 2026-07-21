"""GPU-backed LadderSym inference for bounded live-audio windows."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import threading
from time import perf_counter
import wave

import numpy as np
import pretty_midi
import soundfile as sf
import torch
from omegaconf import OmegaConf

from laddersym_piano_game.streaming_decode import install_cached_streaming_decoder


SAMPLE_RATE = 16_000
ERROR_TRACKS = ("extra", "missed", "correct")
ERROR_CLASS_NAMES = {1: "extra", 2: "missed", 3: "correct"}
WINDOW_BOUNDARY_TOLERANCE_SECONDS = 0.02


def normalize_window_boundaries(
    duration: float,
    retain_after_seconds: float,
    retain_before_seconds: float | None,
    valid_before_seconds: float | None,
) -> tuple[float, float, float]:
    """Clamp sub-frame browser/WAV duration drift while rejecting bad windows."""

    retain_before = duration if retain_before_seconds is None else retain_before_seconds
    valid_before = duration if valid_before_seconds is None else valid_before_seconds
    tolerance = WINDOW_BOUNDARY_TOLERANCE_SECONDS
    if duration < retain_before <= duration + tolerance:
        retain_before = duration
    if duration < valid_before <= duration + tolerance:
        valid_before = duration
    if not 0.0 <= retain_after_seconds < retain_before <= duration:
        raise ValueError("Retained region must be a non-empty interval inside the window")
    if not 0.0 < valid_before <= duration:
        raise ValueError("Valid audio region must end inside the window")
    return retain_after_seconds, retain_before, valid_before


def decode_pcm16_wav(payload: bytes, target_sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(io.BytesIO(payload), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"Expected PCM16 WAV, got sample width {width}")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    if sample_rate != target_sample_rate and audio.size:
        output_size = max(1, int(round(audio.size * target_sample_rate / sample_rate)))
        source_x = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, output_size, endpoint=False)
        audio = np.interp(target_x, source_x, audio).astype(np.float32)
    return np.asarray(audio, dtype=np.float32)


def midi_error_notes(path: Path) -> dict[str, list[dict[str, float | int]]]:
    """Read legacy three-track predictions when all three tracks are present.

    MIDI does not preserve LadderSym's numeric ``instrument`` field and may
    omit empty tracks. Live inference therefore uses
    :func:`note_sequence_error_notes` below instead.
    """
    midi = pretty_midi.PrettyMIDI(str(path))
    result: dict[str, list[dict[str, float | int]]] = {name: [] for name in ERROR_TRACKS}
    for index, name in enumerate(ERROR_TRACKS):
        if index >= len(midi.instruments):
            continue
        for note in midi.instruments[index].notes:
            result[name].append(
                {
                    "pitch": int(note.pitch),
                    "start": round(float(note.start), 4),
                    "end": round(float(note.end), 4),
                    "velocity": int(note.velocity),
                }
            )
    return result


def note_sequence_error_notes(event) -> dict[str, list[dict[str, float | int]]]:
    """Extract error notes without losing empty-class identity to MIDI I/O."""

    result: dict[str, list[dict[str, float | int]]] = {name: [] for name in ERROR_TRACKS}
    for note in event.notes:
        name = ERROR_CLASS_NAMES.get(int(note.instrument))
        if name is None:
            continue
        result[name].append(
            {
                "pitch": int(note.pitch),
                "start": round(float(note.start_time), 4),
                "end": round(float(note.end_time), 4),
                "velocity": int(note.velocity),
            }
        )
    for notes in result.values():
        notes.sort(key=lambda item: (item["start"], item["pitch"], item["end"]))
    return result


class LadderSymRuntime:
    def __init__(
        self,
        checkpoint: Path,
        score_midi: Path,
        score_audio: Path,
        *,
        repo_root: Path | None = None,
        device: str = "cuda",
        decoder_mode: str = "native",
    ) -> None:
        self.checkpoint = checkpoint.expanduser().resolve()
        self.score_midi = score_midi.expanduser().resolve()
        self.score_audio_path = score_audio.expanduser().resolve()
        self.repo_root = (
            Path(__file__).resolve().parents[1]
            if repo_root is None
            else repo_root.expanduser().resolve()
        )
        self.device = torch.device(device)
        if decoder_mode not in {
            "native",
            "cached_streaming",
            "cached_overlap_streaming",
            "cached_full_history_streaming",
        }:
            raise ValueError(f"Unsupported decoder mode: {decoder_mode}")
        self.decoder_mode = decoder_mode
        self.lock = threading.Lock()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("LadderSym game requires a CUDA GPU")
        self.score_audio, score_rate = sf.read(
            str(self.score_audio_path), dtype="float32", always_2d=True
        )
        self.score_audio = self.score_audio.mean(axis=1, dtype=np.float32)
        if int(score_rate) != SAMPLE_RATE:
            raise ValueError(f"Reference audio must be {SAMPLE_RATE} Hz, got {score_rate}")
        self._score_audio_scale_cache: dict[float, np.ndarray] = {1.0: self.score_audio}
        self.prompt = pretty_midi.PrettyMIDI(str(self.score_midi))
        self.scores: dict[str, dict[str, object]] = {
            "default": {
                "prompt": self.prompt,
                "audio": self.score_audio,
                "audio_path": self.score_audio_path,
                "scale_cache": self._score_audio_scale_cache,
            }
        }
        self.model, self.handler = self._load_model()

    def register_score(self, score_id: str, score_midi: Path, score_audio: Path) -> None:
        """Register another prompt/reference pair without loading another model."""

        midi_path = score_midi.expanduser().resolve()
        audio_path = score_audio.expanduser().resolve()
        audio, score_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1, dtype=np.float32)
        if int(score_rate) != SAMPLE_RATE:
            raise ValueError(f"Reference audio must be {SAMPLE_RATE} Hz, got {score_rate}")
        self.scores[str(score_id)] = {
            "prompt": pretty_midi.PrettyMIDI(str(midi_path)),
            "audio": audio,
            "audio_path": audio_path,
            "scale_cache": {1.0: audio},
        }

    def _score_state(self, score_id: str | None) -> dict[str, object]:
        key = "default" if score_id is None else str(score_id)
        try:
            return self.scores[key]
        except KeyError as exc:
            raise ValueError(f"Unknown score: {key}") from exc

    def _score_audio_at_scale(
        self, scale: float, score_state: dict[str, object] | None = None
    ) -> np.ndarray:
        if score_state is None:
            score_audio = self.score_audio
            cache = self._score_audio_scale_cache
        else:
            score_audio = np.asarray(score_state["audio"], dtype=np.float32)
            cache = score_state["scale_cache"]
        key = round(float(scale), 6)
        cached = cache.get(key)
        if cached is not None:
            return cached
        import librosa

        stretched = librosa.effects.time_stretch(
            score_audio,
            rate=1.0 / key,
        ).astype(np.float32)
        cache[key] = stretched
        return stretched

    def _load_model(self):
        from tasks import laddersym_mt3_net as task_module
        import inference_error as inference_module

        model_doc = OmegaConf.load(self.repo_root / "config/model/laddersym_MT3Net.yaml")
        model_doc.config.use_prompt = True
        optim = OmegaConf.create(
            {"error_loss_weight": 8, "lr": 2e-5, "warmup_steps": 4000, "num_epochs": 1, "min_lr": 1e-5}
        )
        lightning = task_module.laddersym_MT3Net.load_from_checkpoint(
            str(self.checkpoint),
            config=model_doc.config,
            optim_cfg=optim,
            map_location="cpu",
        )
        model = lightning.model.to(self.device).eval()
        if self.decoder_mode in {
            "cached_streaming",
            "cached_overlap_streaming",
            "cached_full_history_streaming",
        }:
            install_cached_streaming_decoder(model)
        class CapturingInferenceHandler(inference_module.InferenceHandler):
            """Retain the NoteSequence before MIDI drops error-class IDs."""

            last_event = None

            def _to_event(self, predictions_np, frame_times):
                event = super()._to_event(predictions_np, frame_times)
                self.last_event = event
                return event

        handler = CapturingInferenceHandler(
            model=model,
            device=self.device,
            mel_norm=True,
            contiguous_inference=True,
        )
        return model, handler

    def _write_window_prompt(
        self,
        path: Path,
        start_seconds: float,
        duration: float,
        *,
        score_time_scale: float = 1.0,
        score_time_offset: float = 0.0,
        prompt: pretty_midi.PrettyMIDI | None = None,
    ) -> None:
        """Write the score prompt in the local clock of one rolling window."""

        source_prompt = self.prompt if prompt is None else prompt
        _, tempi = source_prompt.get_tempo_changes()
        local = pretty_midi.PrettyMIDI(
            initial_tempo=(float(tempi[0]) if len(tempi) else 120.0) / score_time_scale
        )
        end_seconds = start_seconds + duration
        for source in source_prompt.instruments:
            target = pretty_midi.Instrument(
                program=int(source.program),
                is_drum=bool(source.is_drum),
                name=source.name,
            )
            for note in source.notes:
                warped_start = score_time_offset + float(note.start) * score_time_scale
                warped_end = score_time_offset + float(note.end) * score_time_scale
                if warped_end <= start_seconds or warped_start >= end_seconds:
                    continue
                target.notes.append(
                    pretty_midi.Note(
                        velocity=int(note.velocity),
                        pitch=int(note.pitch),
                        start=max(0.0, warped_start - start_seconds),
                        end=min(duration, warped_end - start_seconds),
                    )
                )
            if target.notes:
                local.instruments.append(target)
        local.write(str(path))

    def analyze(
        self,
        audio: np.ndarray,
        *,
        window_start_seconds: float = 0.0,
        retain_after_seconds: float = 0.0,
        retain_before_seconds: float | None = None,
        valid_before_seconds: float | None = None,
        score_time_scale: float = 1.0,
        score_time_offset: float = 0.0,
        score_id: str | None = None,
    ) -> dict[str, object]:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < SAMPLE_RATE * 2:
            raise ValueError("Record at least two seconds before analysis")
        duration = audio.size / SAMPLE_RATE
        if not np.isfinite(window_start_seconds) or window_start_seconds < -duration:
            raise ValueError("Window start is outside the available left-padding range")
        if not np.isfinite(score_time_scale) or not 0.5 <= score_time_scale <= 2.0:
            raise ValueError("Score time scale must be finite and between 0.5 and 2.0")
        if not np.isfinite(score_time_offset) or abs(score_time_offset) > 30.0:
            raise ValueError("Score time offset must be finite and within 30 seconds")
        retain_after_seconds, retain_before_seconds, valid_before_seconds = (
            normalize_window_boundaries(
                duration,
                retain_after_seconds,
                retain_before_seconds,
                valid_before_seconds,
            )
        )
        audio = np.clip(audio, -1.0, 1.0)
        score_state = self._score_state(score_id)
        warped_score_audio = self._score_audio_at_scale(score_time_scale, score_state)
        performance_times = window_start_seconds + np.arange(audio.size) / SAMPLE_RATE
        source_samples = (performance_times - score_time_offset) * SAMPLE_RATE
        reference = np.interp(
            source_samples,
            np.arange(warped_score_audio.size),
            warped_score_audio,
            left=0.0,
            right=0.0,
        ).astype(np.float32)
        reference[int(round(valid_before_seconds * SAMPLE_RATE)) :] = 0.0
        started = perf_counter()
        with self.lock, tempfile.TemporaryDirectory(prefix="laddersym-game-") as tmp:
            output = Path(tmp) / "prediction.mid"
            prompt = Path(tmp) / "window_prompt.mid"
            self._write_window_prompt(
                prompt,
                window_start_seconds,
                valid_before_seconds,
                score_time_scale=score_time_scale,
                score_time_offset=score_time_offset,
                prompt=score_state["prompt"],
            )
            self.handler.last_event = None
            self.handler.inference(
                mistake_audio=audio,
                score_audio=reference,
                audio_path="live_take",
                prompt_path=str(prompt),
                outpath=str(output),
                batch_size=8,
                max_length=256,
                verbose=False,
            )
            if not output.is_file():
                raise RuntimeError("LadderSym did not produce a prediction MIDI")
            if self.handler.last_event is None:
                raise RuntimeError("LadderSym did not return an error NoteSequence")
            notes = note_sequence_error_notes(self.handler.last_event)
        for track in notes.values():
            track[:] = [
                note
                for note in track
                if retain_after_seconds - 0.01
                <= float(note["start"])
                < retain_before_seconds - 0.01
            ]
            for note in track:
                note["start"] = round(float(note["start"]) + window_start_seconds, 4)
                note["end"] = round(float(note["end"]) + window_start_seconds, 4)
        replace_from = window_start_seconds + retain_after_seconds
        replace_before = window_start_seconds + retain_before_seconds
        return {
            "audio_seconds": round(duration, 3),
            "inference_seconds": round(perf_counter() - started, 3),
            "window_start": round(window_start_seconds, 3),
            "replace_from": round(replace_from, 3),
            "replace_before": round(replace_before, 3),
            "stable_before": round(
                replace_before
                if retain_before_seconds < duration
                else window_start_seconds + max(0.0, duration - 0.75),
                3,
            ),
            "notes": notes,
        }
