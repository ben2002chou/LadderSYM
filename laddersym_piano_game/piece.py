"""Build the bundled easy score and its LadderSym reference assets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf


@dataclass(frozen=True)
class GameNote:
    pitch: int
    start: float
    end: float
    velocity: int = 92


@dataclass(frozen=True)
class GamePiece:
    piece_id: str
    title: str
    bpm: float
    notes: tuple[GameNote, ...]

    @property
    def duration(self) -> float:
        return max(note.end for note in self.notes) + 1.0

    def public_dict(self) -> dict[str, object]:
        return {
            "piece_id": self.piece_id,
            "title": self.title,
            "bpm": self.bpm,
            "duration": self.duration,
            "notes": [asdict(note) for note in self.notes],
        }


def ode_to_joy() -> GamePiece:
    """A short, single-note melody with a forgiving 90 BPM pulse."""

    quarter = 60.0 / 90.0
    pitches_and_beats = (
        (64, 1), (64, 1), (65, 1), (67, 1),
        (67, 1), (65, 1), (64, 1), (62, 1),
        (60, 1), (60, 1), (62, 1), (64, 1),
        (64, 1.5), (62, 0.5), (62, 2),
        (64, 1), (64, 1), (65, 1), (67, 1),
        (67, 1), (65, 1), (64, 1), (62, 1),
        (60, 1), (60, 1), (62, 1), (64, 1),
        (62, 1.5), (60, 0.5), (60, 2),
    )
    cursor = 0.0
    notes: list[GameNote] = []
    for pitch, beats in pitches_and_beats:
        duration = float(beats) * quarter
        notes.append(
            GameNote(
                pitch=int(pitch),
                start=cursor,
                end=cursor + max(0.10, duration * 0.88),
            )
        )
        cursor += duration
    return GamePiece(
        piece_id="ode_to_joy_easy",
        title="Ode to Joy — easy melody",
        bpm=90.0,
        notes=tuple(notes),
    )


def mary_had_a_little_lamb() -> GamePiece:
    """A compact public-domain melody at a comfortable beginner tempo."""

    return _melody(
        "mary_little_lamb",
        "Mary Had a Little Lamb — easy melody",
        100.0,
        (
            (64, 1), (62, 1), (60, 1), (62, 1),
            (64, 1), (64, 1), (64, 2),
            (62, 1), (62, 1), (62, 2),
            (64, 1), (67, 1), (67, 2),
            (64, 1), (62, 1), (60, 1), (62, 1),
            (64, 1), (64, 1), (64, 1), (64, 1),
            (62, 1), (62, 1), (64, 1), (62, 1), (60, 2),
        ),
    )


def twinkle_twinkle() -> GamePiece:
    """The opening two phrases of the public-domain melody."""

    return _melody(
        "twinkle_twinkle",
        "Twinkle, Twinkle — easy melody",
        100.0,
        (
            (60, 1), (60, 1), (67, 1), (67, 1),
            (69, 1), (69, 1), (67, 2),
            (65, 1), (65, 1), (64, 1), (64, 1),
            (62, 1), (62, 1), (60, 2),
        ),
    )


def _melody(
    piece_id: str,
    title: str,
    bpm: float,
    pitches_and_beats: tuple[tuple[int, float], ...],
) -> GamePiece:
    quarter = 60.0 / bpm
    cursor = 0.0
    notes: list[GameNote] = []
    for pitch, beats in pitches_and_beats:
        duration = float(beats) * quarter
        notes.append(
            GameNote(
                pitch=int(pitch),
                start=cursor,
                end=cursor + max(0.10, duration * 0.88),
            )
        )
        cursor += duration
    return GamePiece(piece_id=piece_id, title=title, bpm=bpm, notes=tuple(notes))


def game_pieces() -> tuple[GamePiece, ...]:
    return (ode_to_joy(), mary_had_a_little_lamb(), twinkle_twinkle())


def write_piece_midi(piece: GamePiece, path: Path) -> None:
    midi = pretty_midi.PrettyMIDI(initial_tempo=float(piece.bpm))
    piano = pretty_midi.Instrument(program=0, name="score")
    for note in piece.notes:
        piano.notes.append(
            pretty_midi.Note(
                velocity=int(note.velocity),
                pitch=int(note.pitch),
                start=float(note.start),
                end=float(note.end),
            )
        )
    midi.instruments.append(piano)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def prepare_piece_assets(
    output_root: Path,
    *,
    piece: GamePiece | None = None,
    sample_rate: int = 16_000,
) -> dict[str, Path]:
    """Materialize portable MIDI and additive-synth reference audio assets."""

    piece = piece or ode_to_joy()
    root = output_root.expanduser().resolve() / piece.piece_id
    root.mkdir(parents=True, exist_ok=True)
    midi_path = root / "score.mid"
    wav_path = root / "score.wav"
    manifest_path = root / "piece.json"

    if not midi_path.is_file():
        write_piece_midi(piece, midi_path)
    if not wav_path.is_file():
        audio = render_reference_audio(piece, sample_rate=sample_rate)
        metadata = {"renderer": "bundled_additive_synth_v1"}
        sf.write(str(wav_path), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    else:
        metadata = {"renderer": "existing"}

    manifest = {
        **piece.public_dict(),
        "sample_rate": int(sample_rate),
        "reference_instrument": "bundled_additive_synth_v1",
        "score_midi": str(midi_path),
        "score_audio": str(wav_path),
        "render": metadata,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"root": root, "midi": midi_path, "wav": wav_path, "manifest": manifest_path}


def render_reference_audio(piece: GamePiece, *, sample_rate: int = 16_000) -> np.ndarray:
    """Render the bundled monophonic scores without a system soundfont."""

    audio = np.zeros(int(np.ceil(piece.duration * sample_rate)), dtype=np.float64)
    partials = ((1.0, 1.0), (2.0, 0.30), (3.0, 0.13), (4.0, 0.06))
    for note in piece.notes:
        start = int(round(note.start * sample_rate))
        sounding_end = min(piece.duration, note.end + 0.35)
        end = int(round(sounding_end * sample_rate))
        time_axis = np.arange(end - start, dtype=np.float64) / sample_rate
        fundamental = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
        tone = sum(
            level * np.sin(2.0 * np.pi * fundamental * ratio * time_axis)
            for ratio, level in partials
        )
        attack = np.minimum(1.0, time_axis / 0.008)
        held = max(0.05, note.end - note.start)
        decay = np.exp(-1.5 * np.minimum(time_axis, held) / held)
        release = np.ones_like(time_axis)
        release_start = max(0, int(round(held * sample_rate)))
        if release_start < release.size:
            release[release_start:] = np.exp(
                -10.0 * np.arange(release.size - release_start) / sample_rate
            )
        gain = 0.16 * note.velocity / 127.0
        audio[start:end] += gain * tone * attack * decay * release
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.9:
        audio *= 0.9 / peak
    return audio.astype(np.float32)
