"""Generate clean non-copyrighted synthetic WAV audio chimes for local alert tones."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOUNDS_DIR = PROJECT_ROOT / "assets" / "sounds"


def _write_tone_wav(
    path: Path,
    frequencies_hz: list[tuple[float, float]],
    sample_rate: int = 22050,
    amplitude: float = 0.45,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for freq, duration_s in frequencies_hz:
        total_samples = int(sample_rate * duration_s)
        fade_samples = max(1, int(sample_rate * 0.015))
        for i in range(total_samples):
            if freq <= 0:
                sample = 0.0
            else:
                env = 1.0
                if i < fade_samples:
                    env = i / fade_samples
                elif i > total_samples - fade_samples:
                    env = (total_samples - i) / fade_samples
                sample = amplitude * env * math.sin(2.0 * math.pi * freq * (i / sample_rate))
            frames.extend(struct.pack("<h", int(max(-1.0, min(1.0, sample)) * 32767)))

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))


def generate_all_sounds() -> None:
    _write_tone_wav(
        SOUNDS_DIR / "info_chime.wav",
        [(587.33, 0.12), (0.0, 0.04), (783.99, 0.16)],
    )
    _write_tone_wav(
        SOUNDS_DIR / "warning_chime.wav",
        [(740.0, 0.14), (0.0, 0.06), (740.0, 0.18)],
    )
    _write_tone_wav(
        SOUNDS_DIR / "critical_alarm.wav",
        [
            (1046.5, 0.16),
            (1396.9, 0.16),
            (0.0, 0.05),
            (1046.5, 0.16),
            (1396.9, 0.16),
            (0.0, 0.05),
            (1046.5, 0.16),
            (1396.9, 0.16),
            (0.0, 0.05),
            (1567.98, 0.28),
        ],
        amplitude=0.88,
    )
    print(f"[OK] Generated audio alert tones in {SOUNDS_DIR}")


if __name__ == "__main__":
    generate_all_sounds()
