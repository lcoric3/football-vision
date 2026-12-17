"""Event selection (detector geometry) and review summary - offline."""

from __future__ import annotations

import pandas as pd
import pytest

import compare_tracking
from video_analysis import events, review

# ---------------------------------------------------------------------------
# events.py
# ---------------------------------------------------------------------------


def test_overlap_ratio_and_duplicate_filter():
    a = (0, 0, 10, 20)
    assert events.overlap_ratio(a, (20, 0, 30, 20)) == 0.0
    assert events.overlap_ratio(a, (5, 0, 15, 20)) == pytest.approx(0.5)
    # upper-body box nested in a full-body box with the same centre = one person
    assert events.is_probable_duplicate((0, 0, 10, 40), (0, 0, 10, 20))
    assert not events.is_probable_duplicate((0, 0, 10, 20), (5, 0, 15, 20))


def _dets(rows):
    return pd.DataFrame(rows, columns=["frame_index", "timestamp_s", "x1", "y1", "x2", "y2", "confidence"])


def _pass_by(t0: float, n: int = 4, step: float = 0.2, x: float = 100.0):
    """Two people overlapping for n samples starting at t0."""
    rows = []
    for k in range(n):
        t = t0 + k * step
        fi = int(round(t * 25))
        rows.append((fi, t, x, 0, x + 10, 20, 0.9))
        rows.append((fi, t, x + 5, 0, x + 15, 20, 0.9))
    return rows


def test_episodes_window_and_event_selection():
    rows = _pass_by(10.0) + _pass_by(14.0, x=400) + _pass_by(30.0)
    # a pair standing together the whole time is not a transient crossing
    for k in range(60):
        t = 2 + k * 0.2
        rows += [(int(t * 25), t, 900, 0, 910, 20, 0.9), (int(t * 25), t, 905, 0, 915, 20, 0.9)]
    dets = _dets(rows)
    eps = events.build_episodes(events.overlapping_pairs(dets))
    transient = events.transient_episodes(eps)
    assert len(transient) == 3
    start, count = events.best_window(transient, video_duration_s=60.0, window_s=10.0)
    assert count == 2 and start <= 10.0 - 1.5 and start + 10.0 >= 14.6 + 1.5
    chosen = events.select_events(transient, start, 10.0)
    assert [e.event_id for e in chosen] == ["E1", "E2"]
    assert all(e.t_before_s < e.overlap_start_s and e.t_after_s > e.overlap_end_s for e in chosen)
    df = events.events_to_dataframe(chosen)
    assert events.parse_box(df.loc[0, "target_box_before"])[0] == pytest.approx(100.0)


def test_best_window_ties_prefer_more_overlap_time():
    short = events.Episode(2.0, 2.2, 2, 0.9, 0, 0, 50, (0,) * 4, (0,) * 4, (0,) * 4, (0,) * 4, False)
    long = events.Episode(22.0, 23.5, 6, 0.9, 0, 0, 50, (0,) * 4, (0,) * 4, (0,) * 4, (0,) * 4, False)
    start, count = events.best_window([short, long], video_duration_s=40.0, window_s=8.0)
    assert count == 1 and start <= 22.0 - 1.5


# ---------------------------------------------------------------------------
# review.py
# ---------------------------------------------------------------------------


def _event_row():
    return pd.DataFrame([{
        "event_id": "E1", "kind": "partial_occlusion_candidate", "t_before_s": 0.5, "t_during_s": 1.5,
        "t_after_s": 3.0, "overlap_start_s": 1.0, "overlap_end_s": 2.0, "max_overlap": 0.8,
        "loc_x": 115.0, "loc_y": 20.0, "box_h": 40.0,
        # target enters on the left, leaves on the right (detector geometry)
        "target_box_before": "90;0;110;40", "neighbour_box_before": "120;0;140;40",
        "target_box_after_geom": "120;0;140;40", "neighbour_box_after_geom": "90;0;110;40",
        "description": "test",
    }])


L, R = (90, 0, 110, 40), (120, 0, 140, 40)


def _run(rows):
    """rows: (frame_index, track_id, box). Frames 25/50/75 = overlap start / end / after."""
    tracks = pd.DataFrame([(f, t, *box) for f, t, box in rows], columns=["frame_index", "track_id", "x1", "y1", "x2", "y2"])
    tracks["roi_excluded"] = False
    frames = pd.DataFrame({"frame_index": [25, 50, 75], "timestamp_s": [1.0, 2.0, 3.0]})
    return tracks, frames


def test_review_rows_report_tracker_output_and_stay_pending():
    kept = _run([(25, 1, L), (25, 2, R), (50, 1, R), (50, 2, L), (75, 1, R)])
    swapped = _run([(25, 1, L), (25, 2, R), (50, 2, R), (50, 1, L), (75, 1, L)])
    lost = _run([(25, 1, L), (25, 2, R), (50, 7, R), (75, 7, R)])
    nothing = _run([(50, 3, R)])
    df = review.build_review_rows(_event_row(), {"A": kept, "B": swapped, "C": lost, "D": nothing}).set_index("run")
    assert df.loc["A", "target_id_before"] == 1 and df.loc["A", "id_at_target_pos_after"] == 1
    assert df.loc["A", "auto_hint"].startswith("target's ID leaves the overlap")
    assert "exchanged" in df.loc["B", "auto_hint"]
    assert "absent" in df.loc["C", "auto_hint"]
    assert df.loc["D", "auto_hint"].startswith("no ID")
    assert set(df["review_status"]) == {"pending"} and set(df["outcome"]) == {"pending"}


def test_summarize_review_counts_only_reviewed_like_for_like():
    sheet = pd.DataFrame([
        {"event_id": "E1", "run": "A", "review_status": "reviewed", "outcome": "same_player_new_id"},
        {"event_id": "E1", "run": "B", "review_status": "reviewed", "outcome": "same_player_kept_id"},
        {"event_id": "E2", "run": "A", "review_status": "reviewed", "outcome": "uncertain"},
        {"event_id": "E2", "run": "B", "review_status": "pending", "outcome": "pending"},
        {"event_id": "E3", "run": "A", "review_status": "reviewed", "outcome": "typo"},
        {"event_id": "E3", "run": "B", "review_status": None, "outcome": None},
    ])
    s = review.summarize_review(sheet)
    assert s["events_reviewed_in_all_runs"] == ["E1"]
    a, b = s["runs"]["A"], s["runs"]["B"]
    assert a["reviewed"] == 2 and a["pending"] == 1  # the typo row is not counted as reviewed
    assert a["outcomes_all_reviewed"]["uncertain"] == 1
    assert a["common_denominator"] == 1 and a["outcomes_common_events"]["same_player_new_id"] == 1
    assert b["reviewed"] == 1 and b["pending"] == 2
    assert b["outcomes_common_events"]["same_player_kept_id"] == 1
    assert s["invalid_rows"] == [{"event_id": "E3", "run": "A", "outcome": "typo"}]
    text = review.format_review_summary(s)
    assert "1/1" in text


def test_cli_summarize_review(tmp_path):
    path = tmp_path / "review_sheet.csv"
    pd.DataFrame([{"event_id": "E1", "run": "A", "review_status": "pending", "outcome": "pending"}]).to_csv(path, index=False)
    assert compare_tracking.main(["--summarize-review", str(path)]) == 0
    assert (tmp_path / "review_summary.json").exists()
    bad = tmp_path / "bad.csv"
    pd.DataFrame([{"x": 1}]).to_csv(bad, index=False)
    assert compare_tracking.main(["--summarize-review", str(bad)]) == 2


def test_side_by_side_video_is_aligned_and_decodable(synthetic_video, tmp_path):
    from video_analysis import video_io

    if video_io.find_ffmpeg_exe() is None:
        pytest.skip("FFmpeg not available")
    frames = pd.DataFrame({"frame_index": list(range(10, 20)), "timestamp_s": [i / 10 for i in range(10, 20)]})
    tracks = pd.DataFrame([{"frame_index": f, "track_id": 1, "x1": 5, "y1": 5, "x2": 20, "y2": 30,
                            "roi_excluded": False} for f in range(10, 20)])
    info = review.write_side_by_side_video(synthetic_video, ("A", tracks), ("B", tracks.iloc[0:0]), frames,
                                           1.0, 1.0, review.Crop(0, 0, 64, 48), tmp_path / "demo.mp4", scale=4.0)
    assert info["ok"] and info["frames_decoded"] == 10
    assert info["codec"].lower().startswith(("avc1", "h264"))


def test_contact_sheet_marks_entry_not_earlier_context(tmp_path, monkeypatch):
    import numpy as np

    frames = pd.DataFrame({"frame_index": [5, 10, 15, 20, 30], "timestamp_s": [0.5, 1, 1.5, 2, 3]})
    tables = {"A": (_run([(10, 7, L), (20, 7, R)])[0], frames)}
    ev = _event_row()
    ev.loc[0, "description"] = "Target = the person marked T before the overlap"
    sheet = review.build_review_rows(ev, tables)
    assert sheet.loc[0, "target_id_before"] == 7
    assert sheet.loc[0, "overlap_start_s"] == 1
    assert sheet.loc[0, "overlap_end_s"] == 2
    assert "at the start" in sheet.loc[0, "target_description"]

    def decode(path, indices, start, duration):
        return {i: np.full((120, 320, 3), i, dtype=np.uint8) for i in indices}

    seen = []
    real_draw = review.draw_ids_on_crop

    def draw(frame, rows, crop, scale, marker_box):
        seen.append((int(frame[0, 0, 0]), marker_box))
        return real_draw(frame, rows, crop, scale, marker_box=marker_box)

    monkeypatch.setattr(review, "collect_frames", decode)
    monkeypatch.setattr(review, "draw_ids_on_crop", draw)
    saved = review.write_contact_sheets("example.mp4", ev, tables, 0, 4, tmp_path, {})
    assert saved[0].is_file()
    assert seen == [(5, None), (10, L), (15, None), (20, None), (30, None)]


def test_reexport_preserves_existing_verdicts_and_images(tmp_path, synthetic_video):
    import json

    directory = tmp_path / "existing"
    folder = directory / "review"
    folder.mkdir(parents=True)
    (folder / "review_sheet.csv").write_bytes(b"human verdicts and notes")
    (folder / "E1.jpg").write_bytes(b"original evidence")
    _event_row().to_csv(folder / "events.csv", index=False)
    metadata = []
    for label in "ABCD":
        run = directory / f"run_{label}"
        run.mkdir()
        tracks, _ = _run([(10, 7, L), (20, 7, R)])
        tracks.to_csv(run / "tracks.csv", index=False)
        pd.DataFrame({"frame_index": range(40), "timestamp_s": [i / 10 for i in range(40)]}).to_csv(
            run / "frames.csv", index=False
        )
        metadata.append(dict(
            label=label, title=label, purpose="test", status="success", run_dir=str(run),
            tracker_config="test.yaml", confidence=0.1, settings={}, tracker_settings={},
            tracker_diagnostics={}, timing={}, summary={}, excluded_reason=None, reid_verified=None,
        ))
    context = dict(video=synthetic_video.name, segment_start_s=0, segment_duration_s=4)
    (directory / "comparison.json").write_text(json.dumps(dict(context=context, runs=metadata)), encoding="utf-8")
    cmd = ["--from-comparison", str(directory), "--video", str(synthetic_video)]
    assert compare_tracking.main(cmd) == 0
    aligned = folder / "aligned"
    assert (aligned / "E1.jpg").stat().st_size > 1000
    fresh = pd.read_csv(aligned / "review_sheet.csv")
    assert len(fresh) == 4 and set(fresh["review_status"]) == {"pending"}
    (aligned / "review_sheet.csv").write_bytes(b"new notes")
    assert compare_tracking.main(cmd) == 0
    assert (folder / "review_sheet.csv").read_bytes() == b"human verdicts and notes"
    assert (folder / "E1.jpg").read_bytes() == b"original evidence"
    assert (aligned / "review_sheet.csv").read_bytes() == b"new notes"
    assert (folder / "aligned_2" / "E1.jpg").is_file()
    (folder / "events.csv").write_text("\n")
    assert compare_tracking.main(cmd) == 0
    assert not (folder / "aligned_3").exists()


def test_duplicate_decision_is_not_counted_twice(tmp_path):
    path = tmp_path / "review_sheet.csv"
    row = dict(event_id="E1", run="B", review_status="reviewed", outcome="same_player_kept_id")
    pd.DataFrame([row, row]).to_csv(path, index=False)
    assert compare_tracking.main(["--summarize-review", str(path)]) == 2
    assert not (tmp_path / "review_summary.json").exists()
