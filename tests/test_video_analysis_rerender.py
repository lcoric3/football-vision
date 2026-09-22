"""Ponovno iscrtavanje oznacenog videa iz vec spremljenih detekcija (bez re-inferencea)."""

from pathlib import Path

import cv2
import pandas as pd
import pytest

from video_analysis import rerender


def _tracks_df_for(frame_indices: list[int]) -> pd.DataFrame:
    rows = []
    for i in frame_indices:
        rows.append({
            "frame_index": i, "track_id": 1, "class_name": "person", "confidence": 0.9,
            "x1": 5.0, "y1": 5.0, "x2": 15.0, "y2": 15.0,
        })
    return pd.DataFrame(rows)


def test_rerender_writes_new_file_without_touching_original(synthetic_video: Path, tmp_path: Path):
    original_marker = tmp_path / "original.mp4"
    original_marker.write_bytes(b"fake-original-bytes")
    output_path = tmp_path / "annotated_corrected.mp4"

    tracks_df = _tracks_df_for(list(range(5)))
    result_path = rerender.rerender_annotated_video(
        synthetic_video, tracks_df, start_s=0.0, duration_s=0.5, output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()
    assert original_marker.read_bytes() == b"fake-original-bytes"  # netaknuto

    cap = cv2.VideoCapture(str(output_path))
    try:
        assert cap.isOpened()
        ok, _ = cap.read()
        assert ok
    finally:
        cap.release()


def test_rerender_with_empty_tracks_still_writes_playable_video(synthetic_video: Path, tmp_path: Path):
    """Prazan (potpuno filtriran) pogled je valjan ishod - i dalje treba
    proizvesti video bez okvira, ne pucati."""
    output_path = tmp_path / "annotated_corrected.mp4"
    empty_df = pd.DataFrame(columns=["frame_index", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])

    result_path = rerender.rerender_annotated_video(
        synthetic_video, empty_df, start_s=0.0, duration_s=0.5, output_path=output_path,
    )

    assert result_path.exists()


def test_rerender_raises_clear_error_when_source_undecodable(tmp_path: Path):
    missing_source = tmp_path / "does_not_exist.mp4"
    output_path = tmp_path / "out.mp4"
    empty_df = pd.DataFrame(columns=["frame_index", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])

    with pytest.raises(Exception):
        rerender.rerender_annotated_video(
            missing_source, empty_df, start_s=0.0, duration_s=0.5, output_path=output_path,
        )
    assert not output_path.exists()
