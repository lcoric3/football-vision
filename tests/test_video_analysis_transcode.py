"""Regresijski test za popravak prikaza videa u pregledniku.

Uzrok: `SegmentVideoWriter` zapisuje mp4v (OpenCV/FFmpeg fourcc "FMP4"), sto
vecina preglednika ne zna dekodirati u HTML5 <video> (koji `st.video()`
koristi) - iako je datoteka ispravno i potpuno zapisana. Popravak pravi
zasebnu H.264/yuv420p/+faststart kopiju preko `video_io.transcode_to_browser_mp4`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from video_analysis import video_io


def _make_mp4v_video(path: Path, num_frames: int = 20, fps: float = 10.0, width: int = 64, height: int = 48) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(num_frames):
            import numpy as np

            frame = np.full((height, width, 3), fill_value=(i * 7) % 255, dtype="uint8")
            writer.write(frame)
    finally:
        writer.release()


def test_transcode_raises_clear_error_when_ffmpeg_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Kad FFmpeg nije dostupan, pretvorba mora jasno prijaviti gresku - ne smije
    tiho vratiti pola/losu datoteku niti tvrditi uspjeh."""
    monkeypatch.setattr(video_io, "find_ffmpeg_exe", lambda: None)

    src = tmp_path / "annotated.mp4"
    _make_mp4v_video(src)
    dst = tmp_path / "annotated_web.mp4"

    with pytest.raises(video_io.TranscodeError, match="FFmpeg nije pronadjen"):
        video_io.transcode_to_browser_mp4(src, dst)
    assert not dst.exists()


def test_transcode_produces_decodable_h264_copy(tmp_path: Path):
    """Ako je FFmpeg dostupan (npr. preko paketa imageio-ffmpeg), izlazna
    kopija mora postojati i stvarno se dekodirati - ne samo formalno postojati."""
    if video_io.find_ffmpeg_exe() is None:
        pytest.skip("FFmpeg nije dostupan u ovom okruzenju (system PATH ni imageio-ffmpeg).")

    src = tmp_path / "annotated.mp4"
    _make_mp4v_video(src, num_frames=20, fps=10.0)
    dst = tmp_path / "annotated_web.mp4"

    result_path = video_io.transcode_to_browser_mp4(src, dst)

    assert result_path == dst
    assert dst.exists() and dst.stat().st_size > 0

    cap = cv2.VideoCapture(str(dst))
    try:
        assert cap.isOpened()
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
        # H.264 se u MP4 spremniku prijavljuje kao "avc1" (za razliku od
        # izvornog "FMP4"/mp4v koji OpenCV VideoWriter zapisuje).
        assert fourcc_str.strip("\x00").lower() in ("avc1", "h264")
        ok, _ = cap.read()
        assert ok
    finally:
        cap.release()
