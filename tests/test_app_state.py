"""Regresije za Streamlit sucelje: putanje, upload, zastarjeli rezultati, korekcije, graf."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from video_analysis import app_state, corrections, visualization
from video_analysis.config import MAX_UPLOAD_MB, PROJECT_ROOT


@pytest.mark.parametrize("raw", [
    '"C:\\Videos\\my match.mp4"',
    "  'C:\\Videos\\my match.mp4'  ",
    'C:\\Videos\\my match.mp4',
    '  "  C:\\Videos\\my match.mp4  " ',
])
def test_normalize_local_path_accepts_quotes_and_spaces(raw):
    assert app_state.normalize_local_path(raw) == Path("C:\\Videos\\my match.mp4")


def test_normalize_local_path_relative_and_empty(tmp_path):
    assert app_state.normalize_local_path("data/videos/a b.mp4", base_dir=tmp_path) == tmp_path / "data/videos/a b.mp4"
    for raw in ("", "   ", '""', None):
        with pytest.raises(ValueError):
            app_state.normalize_local_path(raw)


def test_uploads_with_same_name_do_not_overwrite_each_other(tmp_path):
    first = app_state.save_upload(tmp_path, "match.mp4", b"first video")
    second = app_state.save_upload(tmp_path, "match.mp4", b"other video")
    assert first != second
    assert first.read_bytes() == b"first video" and second.read_bytes() == b"other video"
    again = app_state.save_upload(tmp_path, "match.mp4", b"first video")
    assert again == first
    assert app_state.upload_destination(tmp_path, "../../evil name.mp4", "abc").parent == tmp_path


def test_results_are_tied_to_the_exact_video(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    fa = app_state.VideoFingerprint.of(a)
    assert app_state.result_belongs_to(fa, app_state.VideoFingerprint.of(a))
    assert not app_state.result_belongs_to(fa, app_state.VideoFingerprint.of(b))
    assert not app_state.result_belongs_to(None, fa)
    # same path, different content (e.g. overwritten file) -> stale
    a.write_bytes(b"changed content")
    os.utime(a, ns=(fa.mtime_ns + 10_000_000, fa.mtime_ns + 10_000_000))
    assert not app_state.result_belongs_to(fa, app_state.VideoFingerprint.of(a))


def test_upload_limit_is_consistent_everywhere():
    assert MAX_UPLOAD_MB == 1024
    cfg = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["maxUploadSize"] == MAX_UPLOAD_MB
    app_src = (PROJECT_ROOT / "video_app.py").read_text(encoding="utf-8")
    assert "max_upload_size=MAX_UPLOAD_MB" in app_src


def test_corrections_do_not_leak_between_runs_with_equal_track_ids():
    tracks = pd.DataFrame({
        "run_id": ["r1", "r1", "r2", "r1"], "segment_id": ["seg000", "seg000", "seg000", "seg001"],
        "track_id": [5, 5, 5, 5], "timestamp_s": [1.0, 2.0, 1.0, 1.0], "frame_index": [1, 2, 1, 1],
    })
    corr = pd.DataFrame([{"run_id": "r1", "segment_id": "seg000", "track_id": 5, "label": "sudac",
                          "start_s": None, "end_s": None, "created_at": "", "note": ""}])
    out = corrections.apply_corrections(tracks, corr)
    assert out["excluded"].tolist() == [True, True, False, False]


def test_trajectory_breaks_across_missing_observations():
    df = pd.DataFrame({"track_id": [1, 1, 1, 1, 2], "frame_index": [10, 11, 15, 16, 10],
                       "foot_x_px": [0.0, 1.0, 5.0, 6.0, 9.0], "foot_y_px": [0.0, 0.0, 0.0, 0.0, 9.0]})
    pts = visualization.trajectory_with_gaps(df, 1)
    assert len(pts) == 5 and np.isnan(pts.iloc[2]["foot_x_px"])
    assert visualization.trajectory_with_gaps(df, 3).empty
    # rows excluded by the caller (ROI / manual correction) create a gap as well
    contiguous = pd.DataFrame({"track_id": [1, 1, 1], "frame_index": [1, 2, 3],
                               "foot_x_px": [0.0, 1.0, 2.0], "foot_y_px": [0.0, 0.0, 0.0]})
    assert visualization.trajectory_with_gaps(contiguous, 1)["foot_x_px"].isna().sum() == 0
    assert visualization.trajectory_with_gaps(contiguous.drop(index=1), 1)["foot_x_px"].isna().sum() == 1
