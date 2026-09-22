"""Pipeline orkestracija s laznim (stub) trackerom - bez preuzimanja YOLO tezina.

Stub simulira sucelje `tracking.Tracker` (metoda `.track(frame) -> list[Detection]`)
i ubacuje se u `pipeline.process_video` preko parametra `model_loader`, pa ovi
testovi ne trebaju mrezu ni stvarni model.
"""

from pathlib import Path

import pytest

from video_analysis import pipeline, tracking, video_io
from video_analysis.config import ProcessingConfig


class _NoDetectionsTracker:
    def track(self, frame_bgr):
        return []


def _no_detections_loader(config, models_dir):
    return _NoDetectionsTracker()


class _SequentialIdTracker:
    """Svaka NOVA instanca pocinje brojati track ID-ove od 1."""

    def __init__(self):
        self._next_id = 1

    def track(self, frame_bgr):
        det = tracking.Detection(
            track_id=self._next_id,
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(5.0, 5.0, 15.0, 15.0),
        )
        self._next_id += 1
        return [det]


def test_process_video_handles_empty_detections_without_crash(synthetic_video: Path, tmp_path: Path):
    config = ProcessingConfig(segment_start_s=0.0, segment_duration_s=0.5)

    result = pipeline.process_video(
        synthetic_video,
        config,
        model_loader=_no_detections_loader,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
    )

    assert result.status == "no_detections"
    assert result.error_message is None
    assert result.frames_processed > 0
    assert result.tracks_df.empty
    assert result.metadata_path is not None and result.metadata_path.exists()


def test_process_video_resets_tracker_state_between_runs(synthetic_video: Path, tmp_path: Path):
    load_calls: list[int] = []

    def stub_loader(config, models_dir):
        load_calls.append(1)
        return _SequentialIdTracker()

    config = ProcessingConfig(segment_start_s=0.0, segment_duration_s=0.5)
    runs_dir = tmp_path / "runs"

    result_1 = pipeline.process_video(
        synthetic_video, config, model_loader=stub_loader, models_dir=tmp_path / "models", runs_dir=runs_dir,
    )
    result_2 = pipeline.process_video(
        synthetic_video, config, model_loader=stub_loader, models_dir=tmp_path / "models", runs_dir=runs_dir,
    )

    assert len(load_calls) == 2  # model_loader (pa time i tracker state) se poziva iznova za svaku obradu
    assert result_1.status == "success"
    assert result_2.status == "success"

    # Da je stanje trackera procurilo iz prve u drugu obradu, track_id u drugoj
    # obradi ne bi pocinjao ponovno od 1.
    assert result_1.tracks_df["track_id"].min() == 1
    assert result_2.tracks_df["track_id"].min() == 1
    assert result_1.run_id != result_2.run_id


def test_process_video_creates_browser_playable_web_copy(synthetic_video: Path, tmp_path: Path):
    """Regresija za bug 'obradeni video se ne ucitava u Streamlitu': annotated.mp4
    se zapisuje mp4v kodekom koji preglednici ne dekodiraju, pa pipeline mora
    ponuditi zasebnu H.264 kopiju koju st.video() stvarno moze prikazati."""
    if video_io.find_ffmpeg_exe() is None:
        pytest.skip("FFmpeg nije dostupan u ovom okruzenju.")

    config = ProcessingConfig(segment_start_s=0.0, segment_duration_s=0.5)
    result = pipeline.process_video(
        synthetic_video,
        config,
        model_loader=_no_detections_loader,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
    )

    assert result.video_path is not None and result.video_path.exists()
    assert result.video_web_path is not None
    assert result.video_web_path.exists()
    assert result.video_web_path != result.video_path

    import cv2

    cap = cv2.VideoCapture(str(result.video_web_path))
    try:
        assert cap.isOpened()
        ok, _ = cap.read()
        assert ok
    finally:
        cap.release()


def test_process_video_reports_missing_ffmpeg_instead_of_hiding_it(
    synthetic_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Kad FFmpeg nije dostupan, obrada i dalje uspije (izvorni video/CSV su
    dobri), ali to se ne smije prikazati kao da je pregled u pregledniku
    dostupan - mora ostati jasno vidljivo upozorenje bez video_web_path."""
    monkeypatch.setattr(video_io, "find_ffmpeg_exe", lambda: None)

    config = ProcessingConfig(segment_start_s=0.0, segment_duration_s=0.5)
    result = pipeline.process_video(
        synthetic_video,
        config,
        model_loader=_no_detections_loader,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
    )

    assert result.status == "no_detections"  # obrada samog videa i dalje uspije
    assert result.video_path is not None and result.video_path.exists()
    assert result.video_web_path is None
    assert any("FFmpeg" in w for w in result.warnings)


def test_process_video_invalid_segment_start(synthetic_video: Path, tmp_path: Path):
    config = ProcessingConfig(segment_start_s=9999.0, segment_duration_s=5.0)

    result = pipeline.process_video(
        synthetic_video,
        config,
        model_loader=_no_detections_loader,
        models_dir=tmp_path / "models",
        runs_dir=tmp_path / "runs",
    )

    assert result.status == "invalid_video"
    assert result.error_message is not None
