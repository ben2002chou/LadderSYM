#!/usr/bin/env python3
"""Serve the real-audio LadderSym piano game."""

from __future__ import annotations

import argparse
from collections import deque
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import posixpath
import socket
import tempfile
import time
from urllib.parse import parse_qs, unquote, urlsplit

from laddersym_piano_game.piece import GamePiece, game_pieces, ode_to_joy, prepare_piece_assets
from laddersym_piano_game.runtime import LadderSymRuntime, decode_pcm16_wav
from laddersym_piano_game.score_reconcile import (
    apply_audio_score_invariants,
    apply_consistency_heuristics,
    estimate_score_time_map,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "LADDERSYM_LIVE_CHECKPOINT",
        REPO_ROOT / "pretrained/laddersym/checkpoints/maestro/prompted/model.ckpt",
    )
)
DEFAULT_ASSETS = Path(
    os.environ.get("LADDERSYM_LIVE_ASSETS", REPO_ROOT / "artifacts/live_piano_app")
)


class GameHandler(SimpleHTTPRequestHandler):
    static_root: Path
    runtime: LadderSymRuntime
    config: dict[str, object]
    recent_results: deque[dict[str, object]] = deque(maxlen=64)
    recent_client_errors: deque[dict[str, object]] = deque(maxlen=32)
    piece = ode_to_joy()
    pieces: dict[str, GamePiece] = {piece.piece_id: piece}
    score_audio_paths: dict[str, Path] = {}
    capture_root: Path

    def _json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/api/config":
            self._json(HTTPStatus.OK, self.config)
            return
        if path == "/api/health":
            self._json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "device": str(self.runtime.device),
                    "model": self.config["model"],
                },
            )
            return
        if path == "/api/debug/recent":
            self._json(
                HTTPStatus.OK,
                {
                    "results": list(self.recent_results),
                    "client_errors": list(self.recent_client_errors),
                },
            )
            return
        if path == "/api/score.wav":
            query = parse_qs(urlsplit(self.path).query)
            piece_id = query.get("piece", [self.piece.piece_id])[0]
            score_path = self.score_audio_paths.get(piece_id)
            if score_path is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": f"unknown piece: {piece_id}"})
                return
            payload = score_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/api/client-error":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 2 or length > 16 * 1024:
                    raise ValueError("invalid client error payload")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("client error payload must be an object")
                event = {
                    "message": str(payload.get("message", ""))[:1000],
                    "user_agent": str(payload.get("userAgent", ""))[:1000],
                    "client": self.client_address[0],
                }
                self.recent_client_errors.append(event)
                print("[laddersym-client-error] " + json.dumps(event), flush=True)
                self._json(HTTPStatus.OK, {"ok": True})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if path != "/api/analyze":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 44 or length > 32 * 1024 * 1024:
                raise ValueError("WAV payload must be between 44 bytes and 32 MiB")
            window_start = float(self.headers.get("X-LadderSym-Window-Start", "0"))
            retain_after = float(self.headers.get("X-LadderSym-Retain-After", "0"))
            retain_before_header = self.headers.get("X-LadderSym-Retain-Before")
            valid_before_header = self.headers.get("X-LadderSym-Valid-Before")
            score_time_scale = float(
                self.headers.get("X-LadderSym-Score-Time-Scale", "1")
            )
            score_time_offset = float(
                self.headers.get("X-LadderSym-Score-Time-Offset", "0")
            )
            is_final = self.headers.get("X-LadderSym-Final", "0") == "1"
            take_id = self.headers.get("X-LadderSym-Take-Id", "unknown")[:64]
            piece_id = self.headers.get("X-LadderSym-Piece", self.piece.piece_id)
            input_mode = self.headers.get("X-LadderSym-Input-Mode", "unknown")[:16]
            guide_playback = self.headers.get("X-LadderSym-Guide-Playback", "0") == "1"
            piece = self.pieces.get(piece_id)
            if piece is None:
                raise ValueError(f"Unknown piece: {piece_id}")
            if not self.config.get("audio_tempo_following"):
                score_time_scale, score_time_offset = 1.0, 0.0
            payload = self.rfile.read(length)
            decoded_audio = decode_pcm16_wav(payload)
            result = self.runtime.analyze(
                decoded_audio,
                window_start_seconds=window_start,
                retain_after_seconds=retain_after,
                retain_before_seconds=(
                    float(retain_before_header) if retain_before_header is not None else None
                ),
                valid_before_seconds=(
                    float(valid_before_header) if valid_before_header is not None else None
                ),
                score_time_scale=score_time_scale,
                score_time_offset=score_time_offset,
                score_id=piece_id,
            )
            model_raw_notes = result["notes"]
            raw_notes, invariant_audit = apply_audio_score_invariants(
                model_raw_notes,
                piece.notes,
                decoded_audio,
                sample_rate=16_000,
                window_start=window_start,
                score_time_scale=score_time_scale,
                score_time_offset=score_time_offset,
            )
            reconciled_notes, reconciliation = apply_consistency_heuristics(
                raw_notes,
                piece.notes,
                stable_before=float(result["stable_before"]),
            )
            result["raw_notes"] = raw_notes
            result["model_raw_notes"] = model_raw_notes
            result["audio_score_invariants"] = invariant_audit
            result["notes"] = reconciled_notes
            result["reconciliation"] = reconciliation
            result["score_time_scale"] = score_time_scale
            result["score_time_offset"] = score_time_offset
            result["score_time_estimate"] = estimate_score_time_map(
                raw_notes,
                piece.notes,
            )
            if is_final:
                self.capture_root.mkdir(parents=True, exist_ok=True)
                wav_path = self.capture_root / "latest_take.wav"
                metadata_path = self.capture_root / "latest_take.json"
                with tempfile.NamedTemporaryFile(
                    dir=self.capture_root, prefix="latest_take-", suffix=".wav", delete=False
                ) as temporary:
                    temporary.write(payload)
                    temporary_path = Path(temporary.name)
                temporary_path.replace(wav_path)
                captured_at = time.time()
                metadata = {
                    "take_id": take_id,
                    "piece_id": piece_id,
                    "input_mode": input_mode,
                    "guide_playback": guide_playback,
                    "captured_at_unix": captured_at,
                    "window_start": window_start,
                    "retain_after": retain_after,
                    "retain_before": float(result["replace_before"]),
                    "valid_before": float(result["stable_before"]),
                    "result": result,
                }
                metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
                # Retain a small bounded history so a newly reported edge case
                # is not destroyed by the next take. Thirty-two PCM captures
                # are roughly 25 MiB for these short pieces and only 64 files.
                recent_root = self.capture_root / "recent"
                recent_root.mkdir(parents=True, exist_ok=True)
                safe_take_id = "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in take_id
                )[:32]
                stem = f"{time.time_ns()}-{piece_id}-take-{safe_take_id}"
                (recent_root / f"{stem}.wav").write_bytes(payload)
                (recent_root / f"{stem}.json").write_text(
                    json.dumps(metadata, indent=2) + "\n"
                )
                history = sorted(recent_root.glob("*.json"))
                for expired_metadata in history[:-32]:
                    expired_metadata.unlink(missing_ok=True)
                    expired_metadata.with_suffix(".wav").unlink(missing_ok=True)
            self.recent_results.append(result)
            print(
                "[laddersym-game-result] "
                + json.dumps(
                    {
                        "window_start": result["window_start"],
                        "replace_from": result["replace_from"],
                        "replace_before": result["replace_before"],
                        "inference_seconds": result["inference_seconds"],
                        "notes": result["notes"],
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
            self._json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self.log_error("analysis failed: %s", exc)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def translate_path(self, request_path: str) -> str:
        path = unquote(urlsplit(request_path).path)
        if path in {"", "/"}:
            return str(self.static_root / "index.html")
        normalized = posixpath.normpath(path.lstrip("/"))
        parts = [part for part in normalized.split("/") if part not in {"", ".", ".."}]
        candidate = self.static_root.joinpath(*parts).resolve()
        try:
            candidate.relative_to(self.static_root.resolve())
        except ValueError:
            return str(self.static_root / "__forbidden__")
        return str(candidate)

    def end_headers(self) -> None:
        if urlsplit(self.path).path.endswith((".html", ".js", ".css")) or self.path == "/":
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[laddersym-game] {self.address_string()} {fmt % args}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument(
        "--capture-root",
        type=Path,
        default=DEFAULT_ASSETS / "captures",
        help="Scratch location for the latest completed take and its model result.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--audio-tempo-following",
        action="store_true",
        help="Allow confidence-gated score-time scale/offset headers derived from audio predictions.",
    )
    parser.add_argument(
        "--decoder-mode",
        choices=(
            "native",
            "cached_streaming",
            "cached_overlap_streaming",
            "cached_full_history_streaming",
        ),
        default="cached_full_history_streaming",
        help="Keep cached/token-streaming decoding opt-in.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pieces = game_pieces()
    piece = pieces[0]
    piece_assets = {
        candidate.piece_id: prepare_piece_assets(args.asset_root, piece=candidate)
        for candidate in pieces
    }
    assets = piece_assets[piece.piece_id]
    runtime = LadderSymRuntime(
        args.checkpoint,
        assets["midi"],
        assets["wav"],
        device=args.device,
        decoder_mode=args.decoder_mode,
    )
    for candidate in pieces:
        candidate_assets = piece_assets[candidate.piece_id]
        runtime.register_score(
            candidate.piece_id,
            candidate_assets["midi"],
            candidate_assets["wav"],
        )
    GameHandler.static_root = Path(__file__).resolve().parent
    GameHandler.runtime = runtime
    GameHandler.piece = piece
    GameHandler.pieces = {candidate.piece_id: candidate for candidate in pieces}
    GameHandler.score_audio_paths = {
        piece_id: candidate_assets["wav"]
        for piece_id, candidate_assets in piece_assets.items()
    }
    GameHandler.capture_root = args.capture_root.expanduser().resolve()
    overlap = args.decoder_mode == "cached_overlap_streaming"
    full_history = args.decoder_mode == "cached_full_history_streaming"
    GameHandler.config = {
        "model": f"LadderSym · {args.checkpoint.name}",
        "decoder_mode": args.decoder_mode,
        "input_contract": "captured audio waveform; MIDI is synth control only",
        # Cached decoding leaves enough headroom for a one-second cadence;
        # retain the conservative cadence on the normal native path.
        "analysis_interval_seconds": 1.0 if args.decoder_mode != "native" else 2.0,
        "analysis_window_seconds": (
            piece.duration + 2.0 if full_history else (3.5 if overlap else 4.5)
        ),
        "retain_after_seconds": 1.0 if overlap else 0.0,
        "retain_before_seconds": 2.0 if overlap else None,
        "initial_padding": "left" if overlap else "none",
        "minimum_capture_seconds": 2.0 if full_history else (2.5 if overlap else 2.0),
        "full_history": full_history,
        # LadderSym needs pre-roll to decode events on the score boundary. A
        # controlled browser-synth fixture is 30/30 with 2 s versus 29/30
        # without it. The retained interval still begins at take time zero.
        "initial_context_seconds": 2.0 if full_history else 0.0,
        "audio_tempo_following": bool(args.audio_tempo_following),
        "score_reconciliation": "consistency_heuristics_v1",
        "score_audio_url": "/api/score.wav",
        "piece": piece.public_dict(),
        "pieces": [candidate.public_dict() for candidate in pieces],
    }
    server = ThreadingHTTPServer((args.host, args.port), GameHandler)
    print(
        f"READY node={socket.gethostname()} bind={args.host} port={args.port}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
