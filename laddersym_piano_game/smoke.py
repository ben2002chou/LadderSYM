"""Run real checkpoint inference over every bundled live-app score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from laddersym_piano_game.piece import game_pieces, prepare_piece_assets
from laddersym_piano_game.runtime import LadderSymRuntime
from laddersym_piano_game.score_reconcile import (
    apply_audio_score_invariants,
    apply_consistency_heuristics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--asset-root", type=Path, default=Path("artifacts/live_piano_app/smoke-assets")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--decoder-mode",
        choices=("native", "cached_streaming", "cached_full_history_streaming"),
        default="cached_full_history_streaming",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pieces = game_pieces()
    assets = {
        piece.piece_id: prepare_piece_assets(args.asset_root, piece=piece)
        for piece in pieces
    }
    first = pieces[0]
    runtime = LadderSymRuntime(
        args.checkpoint,
        assets[first.piece_id]["midi"],
        assets[first.piece_id]["wav"],
        device=args.device,
        decoder_mode=args.decoder_mode,
    )
    for piece in pieces:
        runtime.register_score(
            piece.piece_id,
            assets[piece.piece_id]["midi"],
            assets[piece.piece_id]["wav"],
        )

    records = []
    for piece in pieces:
        audio, sample_rate = sf.read(assets[piece.piece_id]["wav"], dtype="float32")
        if sample_rate != 16_000:
            raise ValueError(f"Expected 16 kHz score audio, got {sample_rate}")
        padded = np.pad(np.asarray(audio, dtype=np.float32), (2 * 16_000, 0))
        duration = padded.size / 16_000
        result = runtime.analyze(
            padded,
            window_start_seconds=-2.0,
            retain_after_seconds=2.0,
            retain_before_seconds=duration - 1e-3,
            valid_before_seconds=duration - 1e-3,
            score_id=piece.piece_id,
        )
        model_raw_notes = result["notes"]
        invariant_notes, invariant_audit = apply_audio_score_invariants(
            model_raw_notes,
            piece.notes,
            padded,
            sample_rate=16_000,
            window_start=-2.0,
        )
        displayed_notes, reconciliation = apply_consistency_heuristics(
            invariant_notes,
            piece.notes,
            stable_before=float(result["stable_before"]),
        )
        records.append(
            {
                "piece_id": piece.piece_id,
                "expected_score_notes": len(piece.notes),
                "model_raw_counts": {
                    name: len(notes) for name, notes in model_raw_notes.items()
                },
                "displayed_counts": {
                    name: len(notes) for name, notes in displayed_notes.items()
                },
                "invariant_audit": invariant_audit,
                "reconciliation_route": reconciliation["route"],
                "inference_seconds": result["inference_seconds"],
            }
        )

    report = {
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "decoder_mode": args.decoder_mode,
        "device": str(runtime.device),
        "pieces": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
