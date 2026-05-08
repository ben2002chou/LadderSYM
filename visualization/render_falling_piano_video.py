#!/usr/bin/env python3
"""Render a falling-note piano tutorial style video from a performance MIDI."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

BLACK_PITCH_CLASSES = {1, 3, 6, 8, 10}

WHITE_KEY_COLOR = "#fffef9"
WHITE_KEY_EDGE = "#161616"
BLACK_KEY_COLOR = "#121212"
BLACK_KEY_EDGE = "#050505"
WHITE_KEY_ACTIVE = "#ffe86a"
BLACK_KEY_ACTIVE = "#d8b84f"
WHITE_KEY_EXTRA = "#ff867d"
BLACK_KEY_EXTRA = "#c7544d"
WHITE_KEY_MISSED = "#74a7ff"
BLACK_KEY_MISSED = "#4d73c7"
PLAYFIELD_BOTTOM = "#181818"
PLAYFIELD_TOP = "#121212"
PLAYFIELD_CENTER = "#24282b"
GRID_COLOR = "#ffffff"
STRIKE_LINE_COLOR = "#b2251a"
NOTE_COLOR = "#ffe86a"
NOTE_EDGE = "#ccb63f"
NOTE_GLOW = "#fff7bb"
EXTRA_NOTE_COLOR = "#ff7c72"
EXTRA_NOTE_EDGE = "#bf433d"
EXTRA_NOTE_GLOW = "#ffb0a7"
MISSED_NOTE_COLOR = "#73a6ff"
MISSED_NOTE_EDGE = "#3e6ec8"
MISSED_NOTE_GLOW = "#b8d0ff"
LABEL_COLOR = "#1e1e1e"
KEY_TEXT_COLOR = "#111111"
HUD_TEXT_COLOR = "#f0f0f0"
SUBTLE_TEXT_COLOR = "#8d8d8d"

BLACK_KEY_WIDTH = 0.62
BLACK_KEY_HEIGHT = 0.68
WHITE_KEY_HEIGHT = 1.32
PLAYFIELD_HEIGHT = 5.05
STRIKE_LINE_Y = WHITE_KEY_HEIGHT + 0.04
SCENE_TOP = STRIKE_LINE_Y + PLAYFIELD_HEIGHT
VISIBLE_AHEAD_SECONDS = 4.0
TAIL_EXTENSION = 0.12


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render a falling-note piano video from MIDI, with optional LadderSYM error overlays."
    )
    parser.add_argument(
        "--laddersym-output-midi",
        help=(
            "Single LadderSYM output MIDI with Track 1 extra, Track 2 missing, "
            "and Track 3 correct notes. When set, extra+correct notes are drawn "
            "as the falling performance and extra/missing notes light the keys."
        ),
    )
    parser.add_argument("--performance-midi", help="Performance MIDI to draw as yellow falling notes.")
    parser.add_argument("--extra-midi")
    parser.add_argument("--missed-midi")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio")
    parser.add_argument("--video-fps", type=int, default=25)
    parser.add_argument("--title", default="LadderSYM Falling Notes")
    args = parser.parse_args()

    if args.laddersym_output_midi:
        incompatible_args = [args.performance_midi, args.extra_midi, args.missed_midi]
        if any(incompatible_args):
            parser.error("--laddersym-output-midi cannot be combined with performance/error MIDI arguments")
    elif not args.performance_midi:
        parser.error("either --laddersym-output-midi or --performance-midi is required")

    return args


def pitch_to_name(pitch: int) -> str:
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    note = note_names[pitch % 12]
    octave = (pitch // 12) - 1
    return f"{note}{octave}"


def pitch_to_letter(pitch: int) -> str:
    return pitch_to_name(pitch).rstrip("0123456789")


def is_black_key(pitch: int) -> bool:
    return (pitch % 12) in BLACK_PITCH_CLASSES


def get_media_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nw=1:nk=1",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def empty_payload():
    return {"notes": [], "lowest_midi": 60, "highest_midi": 72, "total_seconds": 0.0}


def extract_note_dicts(instruments: list[pretty_midi.Instrument]) -> list[dict]:
    notes = []

    for instrument in instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            notes.append(
                {
                    "start": float(note.start),
                    "end": float(note.end),
                    "pitch": int(note.pitch),
                }
            )

    notes.sort(key=lambda note: (note["start"], note["pitch"]))
    return notes


def payload_from_notes(notes: list[dict], total_seconds: float = 0.0):
    if not notes:
        payload = empty_payload()
        payload["total_seconds"] = float(total_seconds)
        return payload

    notes.sort(key=lambda note: (note["start"], note["pitch"]))
    return {
        "notes": notes,
        "lowest_midi": min(note["pitch"] for note in notes),
        "highest_midi": max(note["pitch"] for note in notes),
        "total_seconds": max(float(total_seconds), max(note["end"] for note in notes)),
    }


def load_note_payload(midi_path: Path):
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    return payload_from_notes(extract_note_dicts(midi.instruments), midi.get_end_time())


def load_laddersym_output_payload(midi_path: Path):
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    instruments = [instrument for instrument in midi.instruments if not instrument.is_drum]

    if len(instruments) < 3:
        raise ValueError(
            f"{midi_path} should contain at least three non-drum tracks: extra, missing, correct"
        )

    extra_payload = payload_from_notes(extract_note_dicts([instruments[0]]), midi.get_end_time())
    missed_payload = payload_from_notes(extract_note_dicts([instruments[1]]), midi.get_end_time())
    correct_payload = payload_from_notes(extract_note_dicts([instruments[2]]), midi.get_end_time())
    played_notes = [*extra_payload["notes"], *correct_payload["notes"]]
    played_payload = payload_from_notes(played_notes, midi.get_end_time())

    return played_payload, extra_payload, missed_payload


def combine_pitch_bounds(*payloads: dict) -> tuple[int, int]:
    note_payloads = [payload for payload in payloads if payload["notes"]]
    if not note_payloads:
        return 60, 72
    return (
        min(payload["lowest_midi"] for payload in note_payloads),
        max(payload["highest_midi"] for payload in note_payloads),
    )


def expand_to_display_range(lowest_midi: int, highest_midi: int) -> tuple[int, int]:
    display_low = max(0, lowest_midi - 5)
    while display_low > 0 and is_black_key(display_low):
        display_low -= 1

    display_high = min(127, highest_midi + 7)
    while display_high < 127 and is_black_key(display_high):
        display_high += 1

    return display_low, display_high


def build_keyboard_layout(lowest_midi: int, highest_midi: int):
    display_low, display_high = expand_to_display_range(lowest_midi, highest_midi)

    key_layout = {}
    visible_pitches = list(range(display_low, display_high + 1))
    white_key_pitches = []
    black_key_pitches = []
    white_index = 0

    for pitch in visible_pitches:
        if is_black_key(pitch):
            key_layout[pitch] = {
                "x": white_index - (BLACK_KEY_WIDTH / 2),
                "width": BLACK_KEY_WIDTH,
                "is_black": True,
            }
            black_key_pitches.append(pitch)
        else:
            key_layout[pitch] = {
                "x": float(white_index),
                "width": 1.0,
                "is_black": False,
            }
            white_key_pitches.append(pitch)
            white_index += 1

    return {
        "visible_pitches": visible_pitches,
        "white_key_pitches": white_key_pitches,
        "black_key_pitches": black_key_pitches,
        "key_layout": key_layout,
        "white_key_count": white_index,
    }


def note_lane_geometry(pitch: int, keyboard: dict) -> tuple[float, float]:
    layout = keyboard["key_layout"][pitch]
    if layout["is_black"]:
        margin = 0.04
    else:
        margin = 0.08
    width = layout["width"] - (2 * margin)
    x = layout["x"] + margin
    return x, width


def draw_playfield_background(ax, keyboard: dict):
    white_key_count = keyboard["white_key_count"]
    width_px = max(300, white_key_count * 40)
    height_px = 260
    xs = np.linspace(-1.0, 1.0, width_px)
    ys = np.linspace(0.0, 1.0, height_px)
    xx, yy = np.meshgrid(xs, ys)
    radial = np.exp(-((xx * 0.9) ** 2 + ((yy - 0.55) * 1.5) ** 2) * 2.2)

    top_rgb = np.array([int(PLAYFIELD_TOP[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    bottom_rgb = np.array([int(PLAYFIELD_BOTTOM[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    center_rgb = np.array([int(PLAYFIELD_CENTER[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0

    vertical = ys[:, None, None]
    base = (top_rgb * vertical) + (bottom_rgb * (1 - vertical))
    image = np.repeat(base, width_px, axis=1)
    image = np.clip(image + (radial[..., None] * (center_rgb - image) * 0.75), 0, 1)

    ax.imshow(
        image,
        extent=(0, white_key_count, STRIKE_LINE_Y, SCENE_TOP),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=0,
    )


def draw_grid(ax, keyboard: dict):
    top_y = SCENE_TOP
    for pitch in keyboard["white_key_pitches"]:
        x = keyboard["key_layout"][pitch]["x"]
        ax.plot([x, x], [STRIKE_LINE_Y, top_y], color=GRID_COLOR, alpha=0.05, linewidth=1.0, zorder=1)
    ax.plot(
        [keyboard["white_key_count"], keyboard["white_key_count"]],
        [STRIKE_LINE_Y, top_y],
        color=GRID_COLOR,
        alpha=0.05,
        linewidth=1.0,
        zorder=1,
    )


def draw_keyboard(ax, keyboard: dict):
    white_key_patches = {}
    black_key_patches = {}

    for pitch in keyboard["white_key_pitches"]:
        layout = keyboard["key_layout"][pitch]
        patch = Rectangle(
            (layout["x"], 0),
            layout["width"],
            WHITE_KEY_HEIGHT,
            facecolor=WHITE_KEY_COLOR,
            edgecolor=WHITE_KEY_EDGE,
            linewidth=1.2,
            zorder=8,
        )
        ax.add_patch(patch)
        white_key_patches[pitch] = patch

        ax.text(
            layout["x"] + 0.5,
            0.28,
            pitch_to_letter(pitch),
            ha="center",
            va="center",
            fontsize=16,
            color=KEY_TEXT_COLOR,
            zorder=11,
        )

    for pitch in keyboard["black_key_pitches"]:
        layout = keyboard["key_layout"][pitch]
        patch = Rectangle(
            (layout["x"], WHITE_KEY_HEIGHT - BLACK_KEY_HEIGHT),
            layout["width"],
            BLACK_KEY_HEIGHT,
            facecolor=BLACK_KEY_COLOR,
            edgecolor=BLACK_KEY_EDGE,
            linewidth=1.0,
            zorder=10,
        )
        ax.add_patch(patch)
        black_key_patches[pitch] = patch

    strike_line = Rectangle(
        (0, WHITE_KEY_HEIGHT),
        keyboard["white_key_count"],
        0.05,
        facecolor=STRIKE_LINE_COLOR,
        edgecolor="none",
        zorder=12,
    )
    ax.add_patch(strike_line)

    return {
        "white": white_key_patches,
        "black": black_key_patches,
        "strike_line": strike_line,
    }


def create_note_artists(ax, notes: list[dict], keyboard: dict, style: dict):
    note_artists = []

    for note in notes:
        x, width = note_lane_geometry(note["pitch"], keyboard)
        patch = FancyBboxPatch(
            (x, SCENE_TOP + 1),
            width,
            0.4,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=style["facecolor"],
            edgecolor=style["edgecolor"],
            linewidth=1.1,
            zorder=style["zorder"],
            alpha=0.98,
            visible=False,
        )
        ax.add_patch(patch)

        label = ax.text(
            x + (width / 2),
            SCENE_TOP + 1.2,
            pitch_to_letter(note["pitch"]),
            ha="center",
            va="center",
            fontsize=16,
            color=LABEL_COLOR,
            zorder=style["zorder"] + 1,
            visible=False,
        )
        label.set_path_effects([pe.withStroke(linewidth=3, foreground=style["glow"], alpha=0.4)])

        note_artists.append(
            {
                "note": note,
                "x": x,
                "width": width,
                "patch": patch,
                "label": label,
            }
        )

    return note_artists


def create_glow_patches(ax, keyboard: dict):
    glow_patches = {}

    for pitch in keyboard["visible_pitches"]:
        layout = keyboard["key_layout"][pitch]
        center_x = layout["x"] + (layout["width"] / 2)
        glow_width = 1.1 if not layout["is_black"] else 0.7
        outer = Ellipse(
            (center_x, WHITE_KEY_HEIGHT + 0.07),
            width=glow_width,
            height=0.66,
            facecolor=NOTE_GLOW,
            edgecolor="none",
            alpha=0.0,
            zorder=7,
        )
        inner = Ellipse(
            (center_x, WHITE_KEY_HEIGHT + 0.03),
            width=glow_width * 0.7,
            height=0.36,
            facecolor=NOTE_GLOW,
            edgecolor="none",
            alpha=0.0,
            zorder=7,
        )
        ax.add_patch(outer)
        ax.add_patch(inner)
        glow_patches[pitch] = (outer, inner)

    return glow_patches


def build_active_pitches_by_frame(notes: list[dict], total_frames: int, video_fps: int):
    active_pitches = [[] for _ in range(total_frames)]

    for note in notes:
        start_frame = max(0, int(math.floor(note["start"] * video_fps)))
        end_frame = min(total_frames, int(math.ceil(note["end"] * video_fps)))
        for frame_idx in range(start_frame, end_frame):
            active_pitches[frame_idx].append(note["pitch"])

    for frame_idx in range(total_frames):
        active_pitches[frame_idx].sort()

    return active_pitches


def update_key_states(
    keyboard_artists: dict,
    glow_patches: dict,
    extra_pitch_set: set[int],
    missed_pitch_set: set[int],
):
    for pitch, patch in keyboard_artists["white"].items():
        if pitch in extra_pitch_set:
            patch.set_facecolor(WHITE_KEY_EXTRA)
        elif pitch in missed_pitch_set:
            patch.set_facecolor(WHITE_KEY_MISSED)
        else:
            patch.set_facecolor(WHITE_KEY_COLOR)

    for pitch, patch in keyboard_artists["black"].items():
        if pitch in extra_pitch_set:
            patch.set_facecolor(BLACK_KEY_EXTRA)
        elif pitch in missed_pitch_set:
            patch.set_facecolor(BLACK_KEY_MISSED)
        else:
            patch.set_facecolor(BLACK_KEY_COLOR)

    for pitch, (outer, inner) in glow_patches.items():
        if pitch in extra_pitch_set:
            outer.set_facecolor(EXTRA_NOTE_GLOW)
            inner.set_facecolor(EXTRA_NOTE_GLOW)
            outer.set_alpha(0.24)
            inner.set_alpha(0.52)
        elif pitch in missed_pitch_set:
            outer.set_facecolor(MISSED_NOTE_GLOW)
            inner.set_facecolor(MISSED_NOTE_GLOW)
            outer.set_alpha(0.22)
            inner.set_alpha(0.48)
        else:
            outer.set_alpha(0.0)
            inner.set_alpha(0.0)


def render_silent_video(
    played_notes: list[dict],
    extra_notes: list[dict],
    missed_notes: list[dict],
    lowest_midi: int,
    highest_midi: int,
    target_seconds: float,
    video_fps: int,
    output_path: Path,
    title: str,
):
    total_frames = max(1, int(math.ceil(target_seconds * video_fps)))
    played_by_frame = build_active_pitches_by_frame(played_notes, total_frames, video_fps)
    extra_by_frame = build_active_pitches_by_frame(extra_notes, total_frames, video_fps)
    missed_by_frame = build_active_pitches_by_frame(missed_notes, total_frames, video_fps)
    keyboard = build_keyboard_layout(lowest_midi, highest_midi)

    fig, ax = plt.subplots(figsize=(13.6, 7.65))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0f0f0f")
    ax.set_xlim(0, keyboard["white_key_count"])
    ax.set_ylim(0, SCENE_TOP)
    ax.axis("off")

    draw_playfield_background(ax, keyboard)
    draw_grid(ax, keyboard)
    keyboard_artists = draw_keyboard(ax, keyboard)
    glow_patches = create_glow_patches(ax, keyboard)
    played_artists = create_note_artists(
        ax,
        played_notes,
        keyboard,
        {"facecolor": NOTE_COLOR, "edgecolor": NOTE_EDGE, "glow": NOTE_GLOW, "zorder": 3},
    )

    title_text = ax.text(
        0.35,
        SCENE_TOP - 0.40,
        title,
        ha="left",
        va="center",
        fontsize=18,
        color=HUD_TEXT_COLOR,
        fontweight="bold",
        zorder=13,
    )

    def update(frame_idx: int):
        current_time = frame_idx / video_fps
        extra_pitch_set = set(extra_by_frame[frame_idx])
        missed_pitch_set = set(missed_by_frame[frame_idx])
        update_key_states(
            keyboard_artists,
            glow_patches,
            extra_pitch_set,
            missed_pitch_set,
        )

        for artist in played_artists:
            note = artist["note"]
            onset_y = STRIKE_LINE_Y + ((note["start"] - current_time) / VISIBLE_AHEAD_SECONDS) * PLAYFIELD_HEIGHT
            release_y = STRIKE_LINE_Y + ((note["end"] - current_time) / VISIBLE_AHEAD_SECONDS) * PLAYFIELD_HEIGHT

            if release_y < STRIKE_LINE_Y or onset_y > SCENE_TOP:
                artist["patch"].set_visible(False)
                artist["label"].set_visible(False)
                continue

            y0 = max(STRIKE_LINE_Y - TAIL_EXTENSION, onset_y)
            y1 = min(SCENE_TOP + 0.2, release_y)
            height = max(0.16, y1 - y0)
            artist["patch"].set_bounds(artist["x"], y0, artist["width"], height)
            artist["patch"].set_visible(True)

            if height >= 0.62:
                label_y = min(y1 - 0.20, y0 + 0.36)
                artist["label"].set_position((artist["x"] + (artist["width"] / 2), label_y))
                artist["label"].set_visible(True)
            else:
                artist["label"].set_visible(False)
        return [
            *keyboard_artists["white"].values(),
            *keyboard_artists["black"].values(),
            keyboard_artists["strike_line"],
            *[glow for pair in glow_patches.values() for glow in pair],
            *[artist["patch"] for artist in played_artists],
            *[artist["label"] for artist in played_artists],
            title_text,
        ]

    writer = FFMpegWriter(
        fps=video_fps,
        codec="h264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.02)
    ani = FuncAnimation(
        fig,
        update,
        frames=total_frames,
        interval=1000 / video_fps,
        blit=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ani.save(str(output_path), writer=writer)
    plt.close(fig)


def mux_audio(video_path: Path, audio_path: Path, output_path: Path):
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    output_path = Path(args.output).resolve()
    audio_path = Path(args.audio).resolve() if args.audio else None

    if args.laddersym_output_midi:
        payload, extra_payload, missed_payload = load_laddersym_output_payload(
            Path(args.laddersym_output_midi).resolve()
        )
    else:
        midi_path = Path(args.performance_midi).resolve()
        extra_midi_path = Path(args.extra_midi).resolve() if args.extra_midi else None
        missed_midi_path = Path(args.missed_midi).resolve() if args.missed_midi else None

        payload = load_note_payload(midi_path)
        extra_payload = load_note_payload(extra_midi_path) if extra_midi_path else empty_payload()
        missed_payload = load_note_payload(missed_midi_path) if missed_midi_path else empty_payload()

    audio_seconds = get_media_duration(audio_path) if audio_path else 0.0
    target_seconds = max(
        payload["total_seconds"],
        extra_payload["total_seconds"],
        missed_payload["total_seconds"],
        audio_seconds,
    )
    lowest_midi, highest_midi = combine_pitch_bounds(payload, extra_payload, missed_payload)

    if audio_path:
        with tempfile.NamedTemporaryFile(
            suffix="_silent.mp4",
            delete=False,
            dir=output_path.parent,
        ) as temp_file:
            silent_video_path = Path(temp_file.name)
    else:
        silent_video_path = output_path

    try:
        render_silent_video(
            played_notes=payload["notes"],
            extra_notes=extra_payload["notes"],
            missed_notes=missed_payload["notes"],
            lowest_midi=lowest_midi,
            highest_midi=highest_midi,
            target_seconds=target_seconds,
            video_fps=args.video_fps,
            output_path=silent_video_path,
            title=args.title,
        )

        if audio_path:
            mux_audio(
                video_path=silent_video_path,
                audio_path=audio_path,
                output_path=output_path,
            )

        print(output_path)
    finally:
        if audio_path and silent_video_path.exists():
            silent_video_path.unlink()


if __name__ == "__main__":
    main()
