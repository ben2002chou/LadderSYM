"""Score-constrained cleanup for LadderSym's live three-track predictions."""

from __future__ import annotations

from collections.abc import Iterable
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from bisect import bisect_left
from statistics import median
from typing import Any

import numpy as np

from laddersym_piano_game.piece import GameNote


NoteDict = dict[str, float | int]


def apply_audio_score_invariants(
    raw_notes: dict[str, list[dict[str, Any]]],
    score_notes: Iterable[Any],
    audio: np.ndarray,
    *,
    sample_rate: int,
    window_start: float,
    score_time_scale: float = 1.0,
    score_time_offset: float = 0.0,
    score_onset_tolerance: float = 0.9,
    absolute_rms_floor: float = 5e-4,
) -> tuple[dict[str, list[NoteDict]], dict[str, Any]]:
    """Reject labels that contradict the score or the captured waveform.

    ``correct`` and ``extra`` both assert that a performed note exists, so
    digital silence makes either label impossible. A silent correct event that
    corresponds to a score note is converted to missed. Correct events whose
    pitch cannot align to the score are converted to extra. Existing missed
    events are preserved because silence is positive evidence for a miss.
    """

    waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
    transformed_score = [
        {
            "pitch": int(note.pitch),
            "start": score_time_offset + score_time_scale * float(note.start),
            "end": score_time_offset + score_time_scale * float(note.end),
            "velocity": int(getattr(note, "velocity", 92)),
        }
        for note in score_notes
    ]
    by_pitch: dict[int, list[dict[str, float | int]]] = defaultdict(list)
    for note in transformed_score:
        by_pitch[int(note["pitch"])].append(note)

    def matching_score(note: NoteDict) -> dict[str, float | int] | None:
        candidates = by_pitch[int(note["pitch"])]
        if not candidates:
            return None
        nearest = min(candidates, key=lambda item: abs(float(item["start"]) - float(note["start"])))
        return (
            nearest
            if abs(float(nearest["start"]) - float(note["start"])) <= score_onset_tolerance
            else None
        )

    def has_audio(note: NoteDict) -> bool:
        local_start = float(note["start"]) - window_start
        local_end = float(note["end"]) - window_start
        begin = max(0, int(np.floor((local_start - 0.06) * sample_rate)))
        end = min(waveform.size, int(np.ceil((local_end + 0.06) * sample_rate)))
        if end <= begin:
            return False
        rms = float(np.sqrt(np.mean(waveform[begin:end].astype(np.float64) ** 2) + 1e-12))
        return rms >= absolute_rms_floor

    result: dict[str, list[NoteDict]] = {
        "extra": [],
        "missed": [_copy_note(note) for note in raw_notes.get("missed", [])],
        "correct": [],
    }
    audit = {
        "mode": "audio_score_invariants_v1",
        "correct_to_extra_score_conflict": 0,
        "correct_to_missed_silence": 0,
        "removed_extra_silence": 0,
        "removed_unanchored_correct_silence": 0,
        "score_onset_tolerance": score_onset_tolerance,
        "absolute_rms_floor": absolute_rms_floor,
    }
    for source in raw_notes.get("correct", []):
        note = _copy_note(source)
        score_match = matching_score(note)
        if not has_audio(note):
            if score_match is not None:
                result["missed"].append(_copy_note(score_match))
                audit["correct_to_missed_silence"] += 1
            else:
                audit["removed_unanchored_correct_silence"] += 1
        elif score_match is None:
            result["extra"].append(note)
            audit["correct_to_extra_score_conflict"] += 1
        else:
            result["correct"].append(note)
    for source in raw_notes.get("extra", []):
        note = _copy_note(source)
        if has_audio(note):
            result["extra"].append(note)
        else:
            audit["removed_extra_silence"] += 1
    for track in result.values():
        track[:] = _deduplicate_performance_notes(track)
    return result, audit


def _copy_note(note: dict[str, Any]) -> NoteDict:
    return {
        "pitch": int(note["pitch"]),
        "start": round(float(note["start"]), 4),
        "end": round(float(note["end"]), 4),
        "velocity": int(note.get("velocity", 92)),
    }


def _score_note_dict(note: Any) -> NoteDict:
    source = asdict(note) if is_dataclass(note) else {
        "pitch": note.pitch,
        "start": note.start,
        "end": note.end,
        "velocity": getattr(note, "velocity", 92),
    }
    return _copy_note(source)


def _deduplicate_performance_notes(notes: Iterable[dict[str, Any]]) -> list[NoteDict]:
    """Collapse class duplicates without merging genuine repeated attacks."""

    result: list[NoteDict] = []
    for note in sorted((_copy_note(note) for note in notes), key=lambda n: (n["start"], n["pitch"])):
        duplicate = next(
            (
                previous
                for previous in reversed(result[-4:])
                if previous["pitch"] == note["pitch"]
                and abs(float(previous["start"]) - float(note["start"])) <= 0.06
            ),
            None,
        )
        if duplicate is None:
            result.append(note)
        else:
            duplicate["end"] = round(max(float(duplicate["end"]), float(note["end"])), 4)
            duplicate["velocity"] = max(int(duplicate["velocity"]), int(note["velocity"]))
    return result


def filter_impossible_missed_notes(
    raw_notes: dict[str, list[dict[str, Any]]],
    score_notes: Iterable[Any],
    *,
    onset_tolerance: float = 0.6,
) -> tuple[dict[str, list[NoteDict]], dict[str, int | float | str]]:
    """Remove missed-note predictions that cannot refer to any score event.

    This is deliberately one-sided: it never invents a label or changes an
    extra/correct decision.  A missed note is retained only if the score has a
    same-pitch onset within the generous alignment tolerance.
    """

    score_onsets: dict[int, list[float]] = defaultdict(list)
    for note in score_notes:
        score_onsets[int(note.pitch)].append(float(note.start))
    for onsets in score_onsets.values():
        onsets.sort()
    kept_missed: list[NoteDict] = []
    removed = 0
    for source in raw_notes.get("missed", []):
        note = _copy_note(source)
        onsets = score_onsets[int(note["pitch"])]
        start = float(note["start"])
        index = bisect_left(onsets, start - onset_tolerance)
        if index < len(onsets) and onsets[index] <= start + onset_tolerance:
            kept_missed.append(note)
        else:
            removed += 1
    result = {
        "extra": [_copy_note(note) for note in raw_notes.get("extra", [])],
        "missed": kept_missed,
        "correct": [_copy_note(note) for note in raw_notes.get("correct", [])],
    }
    audit: dict[str, int | float | str] = {
        "mode": "filter_impossible_missed_v1",
        "onset_tolerance": float(onset_tolerance),
        "raw_missed": len(raw_notes.get("missed", [])),
        "kept_missed": len(kept_missed),
        "removed_impossible_missed": removed,
    }
    return result, audit


def _score_onsets_by_pitch(score_notes: Iterable[Any]) -> dict[int, list[float]]:
    result: dict[int, list[float]] = defaultdict(list)
    for note in score_notes:
        result[int(note.pitch)].append(float(note.start))
    for onsets in result.values():
        onsets.sort()
    return result


def _has_nearby_onset(onsets: list[float], start: float, tolerance: float) -> bool:
    index = bisect_left(onsets, start - tolerance)
    return index < len(onsets) and onsets[index] <= start + tolerance


def _is_monophonic(notes: list[Any]) -> bool:
    events = []
    for note in notes:
        # End events sort first so a release and new attack at the same instant
        # do not count as polyphony.
        events.append((float(note.start), 1))
        events.append((float(note.end), -1))
    active = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        if active > 1:
            return False
    return True


def _onset_adherence(score_notes: list[Any], performed: list[NoteDict], tolerance: float) -> float:
    score_onsets = sorted(float(note.start) for note in score_notes)
    played_onsets = sorted(float(note["start"]) for note in performed)
    score_index = played_index = matches = 0
    while score_index < len(score_onsets) and played_index < len(played_onsets):
        score_start = score_onsets[score_index]
        played_start = played_onsets[played_index]
        if played_start < score_start - tolerance:
            played_index += 1
        elif score_start < played_start - tolerance:
            score_index += 1
        else:
            matches += 1
            score_index += 1
            played_index += 1
    return matches / max(1, min(len(score_onsets), len(played_onsets)))


def _pitch_sequence_alignment(
    score_notes: list[Any], performed: list[NoteDict]
) -> tuple[float, float, list[tuple[int, int]]]:
    """Measure pitch-order agreement and timing drift without fixed-time matching."""

    # Each cell maximizes pitch matches and then minimizes identity-timeline
    # onset cost. Pieces in the live UI are short, so retaining the matched
    # pairs makes the logic clearer and remains tiny.
    rows, columns = len(score_notes), len(performed)
    table: list[list[tuple[int, float, list[tuple[int, int]]]]] = [
        [(0, 0.0, []) for _ in range(columns + 1)] for _ in range(rows + 1)
    ]
    for score_index in range(rows + 1):
        for played_index in range(columns + 1):
            if score_index == 0 and played_index == 0:
                continue
            candidates: list[tuple[int, float, list[tuple[int, int]]]] = []
            if score_index:
                candidates.append(table[score_index - 1][played_index])
            if played_index:
                candidates.append(table[score_index][played_index - 1])
            if (
                score_index
                and played_index
                and int(score_notes[score_index - 1].pitch)
                == int(performed[played_index - 1]["pitch"])
            ):
                matches, cost, pairs = table[score_index - 1][played_index - 1]
                distance = abs(
                    float(score_notes[score_index - 1].start)
                    - float(performed[played_index - 1]["start"])
                )
                candidates.append(
                    (matches + 1, cost + distance, [*pairs, (score_index - 1, played_index - 1)])
                )
            table[score_index][played_index] = max(
                candidates, key=lambda candidate: (candidate[0], -candidate[1])
            )
    matches, timing_cost, pairs = table[rows][columns]
    similarity = matches / max(1, min(rows, columns))
    mean_timing_error = timing_cost / max(1, matches)
    return similarity, mean_timing_error, pairs


def _pitch_sequence_timing(
    score_notes: list[Any], performed: list[NoteDict]
) -> tuple[float, float]:
    similarity, timing_error, _ = _pitch_sequence_alignment(score_notes, performed)
    return similarity, timing_error


def estimate_score_time_map(
    raw_notes: dict[str, list[dict[str, Any]]],
    score_notes: Iterable[Any],
    *,
    min_matches: int = 8,
    min_pair_span: float = 1.5,
    max_residual: float = 0.04,
) -> dict[str, Any]:
    """Estimate ``performance_time = scale * score_time + offset``.

    All observations come from LadderSym's audio-derived correct/extra tracks;
    browser or hardware MIDI is intentionally not accepted by this API.
    """

    score = list(score_notes)
    performed = _deduplicate_performance_notes(
        [*raw_notes.get("correct", []), *raw_notes.get("extra", [])]
    )
    similarity, timing_error, pairs = _pitch_sequence_alignment(score, performed)
    slopes = [
        (float(performed[right_played]["start"]) - float(performed[left_played]["start"]))
        / (float(score[right_score].start) - float(score[left_score].start))
        for left_position, (left_score, left_played) in enumerate(pairs)
        for right_score, right_played in pairs[left_position + 1 :]
        if float(score[right_score].start) - float(score[left_score].start) >= min_pair_span
    ]
    scale = float(median(slopes)) if slopes else 1.0
    offsets = [
        float(performed[played_index]["start"]) - scale * float(score[score_index].start)
        for score_index, played_index in pairs
    ]
    offset = float(median(offsets)) if offsets else 0.0
    residuals = [
        abs(
            float(performed[played_index]["start"])
            - (scale * float(score[score_index].start) + offset)
        )
        for score_index, played_index in pairs
    ]
    residual = float(median(residuals)) if residuals else float("inf")
    confident = (
        len(pairs) >= min_matches
        and bool(slopes)
        and 0.5 <= scale <= 2.0
        and residual <= max_residual
    )
    return {
        "confident": confident,
        "scale": round(scale, 6),
        "offset": round(offset, 6),
        "matched_notes": len(pairs),
        "pitch_sequence_similarity": round(similarity, 6),
        "identity_timing_error": round(timing_error, 6),
        "median_residual": round(residual, 6) if residual != float("inf") else None,
    }


def apply_consistency_heuristics(
    raw_notes: dict[str, list[dict[str, Any]]],
    score_notes: Iterable[Any],
    *,
    stable_before: float,
    missed_score_tolerance: float = 0.6,
    correct_score_tolerance: float = 1.0,
    conflict_tolerance: float = 0.05,
    monophonic_onset_tolerance: float = 0.42,
    monophonic_min_coverage: float = 0.8,
    monophonic_min_adherence: float = 0.75,
    native_sequence_min_similarity: float = 0.7,
    native_sequence_min_correct_fraction: float = 0.65,
) -> tuple[dict[str, list[NoteDict]], dict[str, Any]]:
    """Apply conservative invariants plus a tightly gated monophonic fallback."""

    score = [note for note in score_notes if float(note.start) < stable_before + 0.01]
    performed = _deduplicate_performance_notes(
        [*raw_notes.get("correct", []), *raw_notes.get("extra", [])]
    )
    coverage = len(performed) / max(1, len(score))
    adherence = _onset_adherence(score, performed, monophonic_onset_tolerance)
    sequence_similarity, sequence_timing_error = _pitch_sequence_timing(score, performed)
    native_correct_fraction = len(raw_notes.get("correct", [])) / max(1, len(performed))
    # A fast/early player can preserve the score's pitch order while drifting
    # beyond the fixed-onset tolerance. In that case LadderSym's native labels
    # are better evidence than rebuilding labels against wall-clock score time.
    native_sequence_gate = (
        sequence_similarity >= native_sequence_min_similarity
        and sequence_timing_error > monophonic_onset_tolerance
        and native_correct_fraction >= native_sequence_min_correct_fraction
    )
    if native_sequence_gate:
        result = {
            name: [_copy_note(note) for note in raw_notes.get(name, [])]
            for name in ("extra", "missed", "correct")
        }
        for track in result.values():
            track.sort(key=lambda note: (float(note["start"]), int(note["pitch"]), float(note["end"])))
        return result, {
            "mode": "consistency_heuristics_v1",
            "route": "native_tempo_drift",
            "score_monophonic": _is_monophonic(score),
            "performed_coverage": round(coverage, 4),
            "onset_adherence": round(adherence, 4),
            "pitch_sequence_similarity": round(sequence_similarity, 4),
            "sequence_timing_error": round(sequence_timing_error, 4),
            "native_correct_fraction": round(native_correct_fraction, 4),
        }
    degenerate_native_pattern = (
        sequence_similarity < 0.6 and native_correct_fraction >= 0.9
    )
    monophonic_gate = (
        bool(score)
        and _is_monophonic(score)
        and monophonic_min_coverage <= coverage <= 1.25
        and adherence >= monophonic_min_adherence
        and degenerate_native_pattern
    )
    if monophonic_gate:
        notes, detail = reconcile_notes_with_score(
            raw_notes,
            score,
            stable_before=stable_before,
            onset_tolerance=monophonic_onset_tolerance,
        )
        return notes, {
            "mode": "consistency_heuristics_v1",
            "route": "monophonic_score_reconciliation",
            "score_monophonic": True,
            "performed_coverage": round(coverage, 4),
            "onset_adherence": round(adherence, 4),
            "pitch_sequence_similarity": round(sequence_similarity, 4),
            "sequence_timing_error": round(sequence_timing_error, 4),
            "degenerate_native_pattern": degenerate_native_pattern,
            "detail": detail,
        }

    score_onsets = _score_onsets_by_pitch(score)
    # A correct note is positive audio evidence from LadderSym. Rejecting it
    # solely because its wall-clock onset is far from the unwarped score
    # deletes valid notes when the player changes tempo.
    correct = [_copy_note(note) for note in raw_notes.get("correct", [])]
    correct_onsets: dict[int, list[float]] = defaultdict(list)
    for note in correct:
        correct_onsets[int(note["pitch"])].append(float(note["start"]))
    for onsets in correct_onsets.values():
        onsets.sort()
    extra = [
        _copy_note(note)
        for note in raw_notes.get("extra", [])
        if not _has_nearby_onset(
            correct_onsets[int(note["pitch"])],
            float(note["start"]),
            conflict_tolerance,
        )
    ]
    missed = [
        _copy_note(note)
        for note in raw_notes.get("missed", [])
        if _has_nearby_onset(
            score_onsets[int(note["pitch"])],
            float(note["start"]),
            missed_score_tolerance,
        )
        and not _has_nearby_onset(
            correct_onsets[int(note["pitch"])],
            float(note["start"]),
            conflict_tolerance,
        )
    ]
    result = {"extra": extra, "missed": missed, "correct": correct}
    for track in result.values():
        track.sort(key=lambda note: (float(note["start"]), int(note["pitch"]), float(note["end"])))
    return result, {
        "mode": "consistency_heuristics_v1",
        "route": "conservative_constraints",
        "score_monophonic": _is_monophonic(score),
        "performed_coverage": round(coverage, 4),
        "onset_adherence": round(adherence, 4),
        "pitch_sequence_similarity": round(sequence_similarity, 4),
        "sequence_timing_error": round(sequence_timing_error, 4),
        "degenerate_native_pattern": degenerate_native_pattern,
        "removed": {
            name: len(raw_notes.get(name, [])) - len(result[name])
            for name in ("extra", "missed", "correct")
        },
        "tolerances": {
            "missed_score": missed_score_tolerance,
            "correct_score": "native_audio_preserved",
            "cross_track_conflict": conflict_tolerance,
        },
    }


def reconcile_notes_with_score(
    raw_notes: dict[str, list[dict[str, Any]]],
    score_notes: Iterable[GameNote],
    *,
    stable_before: float,
    onset_tolerance: float = 0.42,
    fill_unmatched_score: bool = True,
    use_performed_correct_timing: bool = False,
) -> tuple[dict[str, list[NoteDict]], dict[str, int | float | str]]:
    """Rebuild mutually consistent labels from LadderSym's performed-note stream.

    LadderSym can decode a played note but assign it to the wrong error track,
    leaving an expected score event neither correct nor missed.  The union of
    its ``correct`` and ``extra`` tracks is a substantially stronger estimate
    of what was played.  Match that audio-derived stream to the known score:
    same-pitch matches are correct, unmatched score events are missed, and
    unmatched performed events are extra.
    """

    horizon = float(stable_before)
    expected = [note for note in score_notes if float(note.start) < horizon + 0.01]
    performed = _deduplicate_performance_notes(
        [*raw_notes.get("correct", []), *raw_notes.get("extra", [])]
    )
    eligible_performed = [note for note in performed if float(note["start"]) < horizon + onset_tolerance]

    candidates: list[tuple[float, int, int]] = []
    for score_index, score_note in enumerate(expected):
        for played_index, played_note in enumerate(eligible_performed):
            if int(played_note["pitch"]) != int(score_note.pitch):
                continue
            distance = abs(float(played_note["start"]) - float(score_note.start))
            if distance <= onset_tolerance:
                candidates.append((distance, score_index, played_index))

    matched_score: dict[int, int] = {}
    matched_played: set[int] = set()
    for _, score_index, played_index in sorted(candidates):
        if score_index in matched_score or played_index in matched_played:
            continue
        matched_score[score_index] = played_index
        matched_played.add(played_index)

    result: dict[str, list[NoteDict]] = {"extra": [], "missed": [], "correct": []}
    for score_index, score_note in enumerate(expected):
        score_dict = _score_note_dict(score_note)
        if score_index in matched_score:
            result["correct"].append(
                eligible_performed[matched_score[score_index]]
                if use_performed_correct_timing else score_dict
            )
        elif fill_unmatched_score:
            result["missed"].append(score_dict)
    if not fill_unmatched_score:
        result["missed"] = [
            _copy_note(note)
            for note in raw_notes.get("missed", [])
            if float(note["start"]) < horizon + 0.01
        ]
    for played_index, played_note in enumerate(eligible_performed):
        if played_index not in matched_played:
            result["extra"].append(played_note)
    for track in result.values():
        track.sort(key=lambda note: (float(note["start"]), int(note["pitch"]), float(note["end"])))

    audit: dict[str, int | float | str] = {
        "mode": "score_constrained_audio_note_union_v1",
        "stable_before": round(horizon, 4),
        "onset_tolerance": float(onset_tolerance),
        "expected_events": len(expected),
        "audio_performed_events": len(eligible_performed),
        "matched_correct": len(matched_score),
        "filled_missed": len(expected) - len(matched_score) if fill_unmatched_score else 0,
        "kept_raw_missed": len(result["missed"]) if not fill_unmatched_score else 0,
        "unmatched_extra": len(eligible_performed) - len(matched_played),
    }
    return result, audit
