from __future__ import annotations

import io
from pathlib import Path
import wave

import numpy as np
import pretty_midi
import pytest

from laddersym_piano_game.piece import game_pieces, ode_to_joy, write_piece_midi
from laddersym_piano_game.runtime import (
    LadderSymRuntime,
    decode_pcm16_wav,
    midi_error_notes,
    note_sequence_error_notes,
    normalize_window_boundaries,
)
from laddersym_piano_game.score_reconcile import (
    apply_audio_score_invariants,
    apply_consistency_heuristics,
    filter_impossible_missed_notes,
    estimate_score_time_map,
    reconcile_notes_with_score,
)


def pcm16_wav(audio: np.ndarray, sample_rate: int, channels: int = 1) -> bytes:
    payload = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    target = io.BytesIO()
    with wave.open(target, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(payload)
    return target.getvalue()


def test_piece_is_short_ordered_and_writes_midi(tmp_path: Path) -> None:
    piece = ode_to_joy()
    assert 15 < piece.duration < 30
    assert all(left.start <= right.start for left, right in zip(piece.notes, piece.notes[1:]))
    path = tmp_path / "score.mid"
    write_piece_midi(piece, path)
    midi = pretty_midi.PrettyMIDI(str(path))
    assert [note.pitch for note in midi.instruments[0].notes] == [note.pitch for note in piece.notes]


def test_game_piece_library_has_unique_playable_scores() -> None:
    pieces = game_pieces()
    assert [piece.piece_id for piece in pieces] == [
        "ode_to_joy_easy",
        "mary_little_lamb",
        "twinkle_twinkle",
    ]
    assert len({piece.piece_id for piece in pieces}) == len(pieces)
    assert all(8 < piece.duration < 30 for piece in pieces)
    assert all(48 <= note.pitch <= 76 for piece in pieces for note in piece.notes)


def test_decode_pcm16_wav_resamples_and_mixes_stereo() -> None:
    sample_rate = 8_000
    mono = np.linspace(-0.5, 0.5, sample_rate, dtype=np.float32)
    stereo = np.column_stack([mono, mono]).reshape(-1)
    decoded = decode_pcm16_wav(pcm16_wav(stereo, sample_rate, channels=2))
    assert decoded.dtype == np.float32
    assert decoded.shape == (16_000,)
    assert np.max(np.abs(decoded)) <= 0.501


def test_window_boundaries_tolerate_wav_resampling_roundoff() -> None:
    assert normalize_window_boundaries(6.016, 0.0, 6.0163, 6.0163) == (
        0.0,
        6.016,
        6.016,
    )


def test_window_boundaries_still_reject_invalid_intervals() -> None:
    with pytest.raises(ValueError, match="Retained region"):
        normalize_window_boundaries(6.016, 0.0, 6.1, 6.016)
    with pytest.raises(ValueError, match="Retained region"):
        normalize_window_boundaries(6.016, 6.016, 6.016, 6.016)


def test_midi_error_notes_uses_native_track_order(tmp_path: Path) -> None:
    midi = pretty_midi.PrettyMIDI()
    for index, pitch in enumerate((61, 62, 63)):
        instrument = pretty_midi.Instrument(program=index)
        instrument.notes.append(pretty_midi.Note(90, pitch, 0.5, 1.0))
        midi.instruments.append(instrument)
    path = tmp_path / "prediction.mid"
    midi.write(str(path))
    notes = midi_error_notes(path)
    assert notes["extra"][0]["pitch"] == 61
    assert notes["missed"][0]["pitch"] == 62
    assert notes["correct"][0]["pitch"] == 63


def test_note_sequence_error_notes_preserves_sparse_error_classes() -> None:
    class Note:
        instrument = 3
        pitch = 64
        start_time = 0.5
        end_time = 1.0
        velocity = 90

    class Event:
        notes = [Note()]

    notes = note_sequence_error_notes(Event())
    assert notes["extra"] == []
    assert notes["missed"] == []
    assert notes["correct"] == [
        {"pitch": 64, "start": 0.5, "end": 1.0, "velocity": 90}
    ]


def test_window_prompt_uses_local_time_coordinates(tmp_path: Path) -> None:
    source = pretty_midi.PrettyMIDI(initial_tempo=90)
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.extend(
        [
            pretty_midi.Note(90, 60, 1.0, 1.5),
            pretty_midi.Note(90, 62, 2.0, 2.5),
        ]
    )
    source.instruments.append(instrument)
    runtime = object.__new__(LadderSymRuntime)
    runtime.prompt = source
    path = tmp_path / "window.mid"
    runtime._write_window_prompt(path, start_seconds=1.25, duration=1.0)
    local = pretty_midi.PrettyMIDI(str(path))
    notes = local.instruments[0].notes
    assert [note.pitch for note in notes] == [60, 62]
    assert [note.start for note in notes] == pytest.approx([0.0, 0.75], abs=0.01)
    assert [note.end for note in notes] == pytest.approx([0.25, 1.0], abs=0.01)


def test_window_prompt_warps_score_tempo_and_offset(tmp_path: Path) -> None:
    source = pretty_midi.PrettyMIDI(initial_tempo=90)
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(pretty_midi.Note(90, 60, 1.0, 1.5))
    source.instruments.append(instrument)
    runtime = object.__new__(LadderSymRuntime)
    runtime.prompt = source
    path = tmp_path / "warped.mid"
    runtime._write_window_prompt(
        path,
        start_seconds=0.0,
        duration=3.0,
        score_time_scale=1.2,
        score_time_offset=0.3,
    )
    note = pretty_midi.PrettyMIDI(str(path)).instruments[0].notes[0]
    assert note.start == pytest.approx(1.5, abs=0.01)
    assert note.end == pytest.approx(2.1, abs=0.01)


def test_score_reconciliation_fills_misses_and_reclassifies_wrong_notes() -> None:
    score = ode_to_joy()
    raw = {
        "correct": [
            {"pitch": 65, "start": 1.34, "end": 1.9, "velocity": 90},
            # LadderSym decoded the performed F4 but incorrectly called it correct.
            {"pitch": 65, "start": 2.01, "end": 2.5, "velocity": 90},
        ],
        "extra": [],
        "missed": [],
    }
    notes, audit = reconcile_notes_with_score(raw, score.notes, stable_before=2.5)
    assert [(note["pitch"], note["start"]) for note in notes["correct"]] == [(65, 1.3333)]
    assert [note["pitch"] for note in notes["missed"]] == [64, 64, 67]
    assert [(note["pitch"], note["start"]) for note in notes["extra"]] == [(65, 2.01)]
    assert audit["expected_events"] == 4


def test_score_reconciliation_deduplicates_cross_track_note() -> None:
    score = ode_to_joy()
    note = {"pitch": 64, "start": 0.01, "end": 0.55, "velocity": 90}
    notes, audit = reconcile_notes_with_score(
        {"correct": [note], "extra": [{**note, "start": 0.03}], "missed": []},
        score.notes,
        stable_before=0.5,
    )
    assert len(notes["correct"]) == 1
    assert notes["extra"] == []
    assert audit["audio_performed_events"] == 1


def test_impossible_missed_filter_is_one_sided() -> None:
    score = ode_to_joy()
    raw = {
        "extra": [{"pitch": 70, "start": 2.0, "end": 2.5, "velocity": 90}],
        "correct": [{"pitch": 64, "start": 0.0, "end": 0.5, "velocity": 90}],
        "missed": [
            {"pitch": 67, "start": 2.1, "end": 2.5, "velocity": 90},
            {"pitch": 71, "start": 2.1, "end": 2.5, "velocity": 90},
        ],
    }
    filtered, audit = filter_impossible_missed_notes(raw, score.notes, onset_tolerance=0.6)
    assert filtered["extra"] == raw["extra"]
    assert filtered["correct"] == raw["correct"]
    assert [note["pitch"] for note in filtered["missed"]] == [67]
    assert audit["removed_impossible_missed"] == 1


def test_audio_score_invariants_reclassify_impossible_and_silent_correct() -> None:
    score = ode_to_joy()
    audio = np.zeros(20 * 16_000, dtype=np.float32)
    # Acoustic support exists only for the opening wrong G4.
    audio[int(0.30 * 16_000) : int(0.70 * 16_000)] = 0.02
    raw = {
        "extra": [{"pitch": 70, "start": 8.0, "end": 8.4, "velocity": 90}],
        "missed": [{"pitch": 64, "start": 0.5, "end": 1.0, "velocity": 90}],
        "correct": [
            {"pitch": 67, "start": 0.36, "end": 0.54, "velocity": 90},
            {"pitch": 62, "start": 15.58, "end": 16.17, "velocity": 90},
        ],
    }
    notes, audit = apply_audio_score_invariants(
        raw, score.notes, audio, sample_rate=16_000, window_start=0.0
    )
    assert notes["correct"] == []
    assert [(note["pitch"], note["start"]) for note in notes["extra"]] == [(67, 0.36)]
    assert any(note["pitch"] == 62 and note["start"] == pytest.approx(15.3333, abs=1e-3) for note in notes["missed"])
    assert audit["correct_to_extra_score_conflict"] == 1
    assert audit["correct_to_missed_silence"] == 1
    assert audit["removed_extra_silence"] == 1


def test_consistency_heuristics_use_conservative_route_for_polyphony() -> None:
    score = list(ode_to_joy().notes)
    score.append(type(score[0])(pitch=67, start=0.0, end=0.5, velocity=92))
    raw = {
        "extra": [{"pitch": 70, "start": 2.0, "end": 2.5, "velocity": 90}],
        "correct": [{"pitch": 64, "start": 0.0, "end": 0.5, "velocity": 90}],
        "missed": [{"pitch": 71, "start": 2.0, "end": 2.5, "velocity": 90}],
    }
    filtered, audit = apply_consistency_heuristics(raw, score, stable_before=22.2)
    assert audit["route"] == "conservative_constraints"
    assert filtered["missed"] == []


def test_consistency_heuristics_gate_monophonic_repeated_pitch() -> None:
    score = ode_to_joy()
    raw = {"extra": [], "missed": [], "correct": []}
    for note in score.notes:
        raw["correct"].append(
            {"pitch": 65, "start": note.start, "end": note.end, "velocity": 90}
        )
    reconciled, audit = apply_consistency_heuristics(
        raw, score.notes, stable_before=score.duration
    )
    assert audit["route"] == "monophonic_score_reconciliation"
    assert len(reconciled["correct"]) == 4
    assert len(reconciled["missed"]) == 26
    assert len(reconciled["extra"]) == 26


def test_consistency_heuristics_preserve_native_labels_under_tempo_drift() -> None:
    score = ode_to_joy()
    correct = [
        {
            "pitch": note.pitch,
            "start": note.start * 0.82,
            "end": note.end * 0.82,
            "velocity": 90,
        }
        for note in score.notes[2:]
    ]
    raw = {"extra": [], "missed": [], "correct": correct}
    reconciled, audit = apply_consistency_heuristics(
        raw, score.notes, stable_before=score.duration
    )
    assert audit["route"] == "native_tempo_drift"
    assert len(reconciled["correct"]) == len(correct)
    assert reconciled["missed"] == []
    assert reconciled["extra"] == []


def test_consistency_heuristics_do_not_expand_extra_heavy_take() -> None:
    score = ode_to_joy()
    correct = [
        {
            "pitch": note.pitch,
            "start": note.start * 0.9,
            "end": note.end * 0.9,
            "velocity": 90,
        }
        for note in score.notes
    ]
    extras = [
        {"pitch": pitch, "start": 1.0 + index, "end": 1.2 + index, "velocity": 90}
        for index, pitch in enumerate((69, 65, 67, 60, 69, 65, 67))
    ]
    raw = {"extra": extras, "missed": [], "correct": correct}
    reconciled, audit = apply_consistency_heuristics(
        raw, score.notes, stable_before=score.duration
    )
    assert audit["route"] == "native_tempo_drift"
    assert len(reconciled["extra"]) == len(extras)
    assert len(reconciled["correct"]) == len(correct)


def test_score_time_map_uses_only_audio_derived_predictions() -> None:
    score = ode_to_joy()
    raw = {
        "correct": [
            {
                "pitch": note.pitch,
                "start": 0.35 + 0.85 * note.start,
                "end": 0.35 + 0.85 * note.end,
                "velocity": 90,
            }
            for note in score.notes[:12]
        ],
        "extra": [],
        "missed": [],
    }
    estimate = estimate_score_time_map(raw, score.notes)
    assert estimate["confident"] is True
    assert estimate["scale"] == pytest.approx(0.85, abs=0.005)
    assert estimate["offset"] == pytest.approx(0.35, abs=0.01)


def test_score_time_map_rejects_inconsistent_short_alignment() -> None:
    score = ode_to_joy()
    raw = {
        "correct": [
            {"pitch": pitch, "start": start, "end": start + 0.2, "velocity": 90}
            for pitch, start in ((64, 0.1), (67, 0.4), (60, 2.8), (65, 2.9))
        ],
        "extra": [],
        "missed": [],
    }
    assert estimate_score_time_map(raw, score.notes)["confident"] is False
