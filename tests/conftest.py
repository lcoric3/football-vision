"""Zajednicke fixture za testove video_analysis modula.

Testovi ne preuzimaju YOLO tezine niti pristupaju mrezi: stvarno YOLO/
ByteTrack ponasanje provjerava se rucno na stvarnoj snimci (vidi
docs/video_analysis.md), dok ovi testovi provjeravaju nas kod (I/O,
koordinate, pipeline orkestraciju) uz lazne (stub) detekcije.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def _make_synthetic_video(path: Path, num_frames: int, fps: float, width: int = 64, height: int = 48) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 5) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture()
def synthetic_video(tmp_path: Path) -> Path:
    """10-sekundni sinteticki video, 10 fps (100 kadrova), 64x48."""
    path = tmp_path / "synthetic.mp4"
    _make_synthetic_video(path, num_frames=100, fps=10.0, width=64, height=48)
    return path
