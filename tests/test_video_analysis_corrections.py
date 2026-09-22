"""Rucne korekcije (sudac/iskljuceno) po track ID-u - odvojene od tracks.csv."""

from pathlib import Path

import pandas as pd
import pytest

from video_analysis import corrections


def _tracks_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": [47, 47, 47, 8, 8],
            "timestamp_s": [6.2, 7.5, 9.56, 1.0, 2.0],
            "frame_index": [155, 187, 239, 25, 50],
        }
    )


def test_append_and_load_correction_roundtrip(tmp_path: Path):
    run_dir = tmp_path / "run"
    corr = corrections.TrackCorrection(run_id="r1", segment_id="seg000", track_id=47, label="sudac")

    updated = corrections.append_correction(run_dir, corr)
    assert len(updated) == 1

    reloaded = corrections.load_corrections(run_dir)
    assert len(reloaded) == 1
    assert reloaded.iloc[0]["track_id"] == 47
    assert reloaded.iloc[0]["label"] == "sudac"


def test_append_correction_never_touches_tracks_csv(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    tracks_path = run_dir / "tracks.csv"
    _tracks_df().to_csv(tracks_path, index=False)
    original_bytes = tracks_path.read_bytes()

    corrections.append_correction(
        run_dir, corrections.TrackCorrection(run_id="r1", segment_id="seg000", track_id=47, label="sudac")
    )

    assert tracks_path.read_bytes() == original_bytes
    assert (run_dir / corrections.CORRECTIONS_FILENAME).exists()


def test_apply_corrections_marks_matching_track_excluded_without_mutating_input():
    tracks_df = _tracks_df()
    corr_df = pd.DataFrame(
        [{"run_id": "r1", "segment_id": "seg000", "track_id": 47, "label": "sudac",
          "start_s": None, "end_s": None, "created_at": "", "note": ""}]
    )

    result = corrections.apply_corrections(tracks_df, corr_df)

    assert "excluded" not in tracks_df.columns  # izvorni df nije mutiran
    assert list(result[result["track_id"] == 47]["excluded"]) == [True, True, True]
    assert list(result[result["track_id"] == 47]["exclusion_reason"]) == ["sudac", "sudac", "sudac"]
    assert list(result[result["track_id"] == 8]["excluded"]) == [False, False]


def test_apply_corrections_respects_time_range():
    tracks_df = _tracks_df()
    corr_df = pd.DataFrame(
        [{"run_id": "r1", "segment_id": "seg000", "track_id": 47, "label": "sudac",
          "start_s": 6.0, "end_s": 8.0, "created_at": "", "note": ""}]
    )

    result = corrections.apply_corrections(tracks_df, corr_df)
    subset = result[result["track_id"] == 47].sort_values("timestamp_s")

    # Samo 6.2s i 7.5s su u [6.0, 8.0]; 9.56s ostaje neoznacen.
    assert list(subset["excluded"]) == [True, True, False]


def test_apply_corrections_player_label_reverses_exclusion():
    tracks_df = _tracks_df()
    corr_df = pd.DataFrame(
        [
            {"run_id": "r1", "segment_id": "seg000", "track_id": 47, "label": "sudac",
             "start_s": None, "end_s": None, "created_at": "t1", "note": ""},
            {"run_id": "r1", "segment_id": "seg000", "track_id": 47, "label": "igrac",
             "start_s": None, "end_s": None, "created_at": "t2", "note": "pogresan klik"},
        ]
    )

    result = corrections.apply_corrections(tracks_df, corr_df)

    assert list(result[result["track_id"] == 47]["excluded"]) == [False, False, False]


def test_track_correction_rejects_invalid_label():
    with pytest.raises(ValueError):
        corrections.TrackCorrection(run_id="r1", segment_id="seg000", track_id=1, label="nepoznato")


def test_track_correction_rejects_inverted_time_range():
    with pytest.raises(ValueError):
        corrections.TrackCorrection(
            run_id="r1", segment_id="seg000", track_id=1, label="sudac", start_s=10.0, end_s=5.0
        )


def test_load_corrections_missing_file_returns_empty_dataframe(tmp_path: Path):
    result = corrections.load_corrections(tmp_path / "no_such_run")
    assert result.empty
    assert list(result.columns) == corrections.CORRECTIONS_COLUMNS
