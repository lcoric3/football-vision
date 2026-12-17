"""Offline tests for the tracker comparison (no YOLO weights, no private video)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import compare_tracking
from video_analysis import comparison, synthetic_demo, tracking
from video_analysis.config import ProcessingConfig

# ---------------------------------------------------------------------------
# Tracker selection and configuration
# ---------------------------------------------------------------------------


def test_run_specs_match_experiment_table():
    a, b, c, d = (comparison.RUN_SPECS[k] for k in "ABCD")
    assert (a.tracker_config, a.confidence) == ("bytetrack.yaml", 0.25)
    assert (b.tracker_config, b.confidence) == ("bytetrack.yaml", 0.10)
    assert (c.tracker_config, c.confidence) == ("botsort.yaml", 0.10)
    assert d.confidence == 0.10 and d.expect_reid
    assert comparison.suite_labels("default") == ["A", "B"]
    assert comparison.suite_labels("portfolio") == ["A", "B", "C", "D"]
    with pytest.raises(ValueError):
        comparison.suite_labels("everything")


def test_config_for_changes_only_tracker_and_confidence():
    base = ProcessingConfig(segment_start_s=97.0, segment_duration_s=25.0, imgsz=1280, device="cpu",
                            roi=(1, 2, 3, 4), weights_path="w.pt")
    for spec in comparison.RUN_SPECS.values():
        cfg = comparison.config_for(spec, base)
        assert cfg.tracker_config == spec.tracker_config
        assert cfg.confidence_threshold == spec.confidence
        for field in ("segment_start_s", "segment_duration_s", "imgsz", "device", "roi", "weights_path",
                      "person_class_id", "model_name"):
            assert getattr(cfg, field) == getattr(base, field)


def test_app_default_is_still_the_baseline_run():
    default = ProcessingConfig()
    assert default.tracker_config == comparison.RUN_SPECS["A"].tracker_config
    assert default.confidence_threshold == comparison.RUN_SPECS["A"].confidence


def test_tracker_yaml_resolution_and_effective_settings():
    assert tracking.load_tracker_settings("bytetrack.yaml")["tracker_type"] == "bytetrack"
    botsort = tracking.load_tracker_settings("botsort.yaml")
    assert botsort["tracker_type"] == "botsort" and botsort["with_reid"] is False  # run C = ReID off
    local = tracking.load_tracker_settings("configs/trackers/botsort_reid.yaml")
    assert local["with_reid"] is True and local["model"] == "auto"
    # Run D must differ from run C ONLY in with_reid, otherwise C vs D does not isolate appearance.
    diff = {k for k in set(botsort) | set(local) if botsort.get(k) != local.get(k)}
    assert diff == {"with_reid"}
    with pytest.raises(FileNotFoundError):
        tracking.resolve_tracker_config("does_not_exist.yaml")


# ---------------------------------------------------------------------------
# Summary counts, gaps and empty detections
# ---------------------------------------------------------------------------


def _frames(n: int, start: int = 100) -> pd.DataFrame:
    return pd.DataFrame({"frame_index": range(start, start + n), "timestamp_s": [i / 25 for i in range(n)]})


def _tracks(rows: list[tuple[int, int]], roi_excluded: set[tuple[int, int]] = frozenset()) -> pd.DataFrame:
    return pd.DataFrame([
        {"frame_index": f, "track_id": t, "timestamp_s": 0.0, "x1": 0, "y1": 0, "x2": 1, "y2": 1,
         "roi_excluded": (f, t) in roi_excluded}
        for f, t in rows
    ])


def test_summarize_run_counts_and_gaps():
    frames = _frames(10)  # frame indices 100..109
    rows = [(100 + i, 1) for i in range(10) if i != 5]  # ID 1 with a one-frame gap at 105
    rows += [(100, 2), (101, 2)]  # short-lived ID
    rows += [(108, 3)]  # very short
    s = comparison.summarize_run(_tracks(rows), frames)
    assert s["processed_frames"] == 10
    assert s["unique_track_ids"] == 3
    assert s["ids_seen_in_fewer_than_3_frames"] == 2
    assert s["longest_consecutive_frames"] == 5  # 100..104, the gap breaks the span
    assert s["frames_with_confirmed_id"] == 9  # frame 105 has no ID at all


def test_summarize_run_applies_same_roi_filter_and_handles_empty():
    frames = _frames(4)
    rows = [(100, 1), (101, 1), (102, 1), (100, 9)]
    s = comparison.summarize_run(_tracks(rows, roi_excluded={(100, 9)}), frames)
    assert s["unique_track_ids"] == 1
    empty = comparison.summarize_run(_tracks([]), frames)
    assert empty["processed_frames"] == 4 and empty["unique_track_ids"] == 0
    assert empty["longest_consecutive_frames"] == 0


# ---------------------------------------------------------------------------
# Invalid comparisons
# ---------------------------------------------------------------------------


def _record(label: str, frames: list[int], status: str = "success", **kw) -> comparison.RunRecord:
    settings = {k: "same" for k in comparison.ALIGN_KEYS}
    settings.update(kw.pop("settings", {}))
    return comparison.RunRecord(
        label=label, title=label, purpose="", status=status, run_dir=None, tracker_config="bytetrack.yaml",
        confidence=0.25, settings=settings, tracker_settings={}, tracker_diagnostics=kw.pop("diag", None),
        timing=None, frame_indices=frames, summary={"unique_track_ids": 1, "ids_seen_in_fewer_than_3_frames": 0,
                                                    "longest_consecutive_frames": 1, "frames_with_confirmed_id": 1},
        **kw,
    )


def test_invalid_runs_are_excluded_with_a_reason():
    partial = _record("A", [1, 2, 3], status="partial")
    assert "partial" in comparison.check_run_validity(partial, expect_reid=False)
    skipped_steps = _record("B", [1, 2, 3], diag={"tracker_frame_id": 2})
    assert "stepped 2 times" in comparison.check_run_validity(skipped_steps, expect_reid=False)
    no_reid = _record("D", [1, 2, 3], reid_verified=False)
    assert "ReID" in comparison.check_run_validity(no_reid, expect_reid=True)
    ok = _record("C", [1, 2, 3], diag={"tracker_frame_id": 3})
    assert comparison.check_run_validity(ok, expect_reid=False) is None


def test_misaligned_runs_are_not_compared():
    a = _record("A", [1, 2, 3])
    b = _record("B", [1, 2, 3, 4])
    c = _record("C", [1, 2, 3], settings={"imgsz": 640})
    problems = comparison.alignment_problems([a, b, c])
    assert "decoded frames differ" in problems["B"]
    assert "imgsz" in problems["C"]
    b.excluded_reason = "misaligned: " + problems["B"]
    pairs = {p["pair"]: p for p in comparison.paired_comparisons([a, b, c])}
    assert pairs["A vs B"]["status"] == "excluded"


def test_aligned_pair_reports_absolute_differences_only():
    a, b = _record("A", [1, 2]), _record("B", [1, 2])
    b.summary = dict(a.summary, unique_track_ids=4)
    (pair,) = comparison.paired_comparisons([a, b])
    assert pair["status"] == "compared"
    assert pair["difference_b_minus_a"]["unique_track_ids"] == 3


# ---------------------------------------------------------------------------
# Fresh state per run, separate outputs (stub tracker, synthetic video)
# ---------------------------------------------------------------------------


class _CountingTracker:
    """Each instance starts at ID 1 - a leaked state would show up as larger IDs."""

    def __init__(self):
        self.calls = 0

    def track(self, frame_bgr):
        self.calls += 1
        if self.calls % 4 == 0:  # some empty frames
            return []
        return [tracking.Detection(track_id=self.calls // 4 + 1, class_id=0, class_name="person",
                                   confidence=0.9, bbox_xyxy=(5.0, 5.0, 15.0, 25.0))]

    def diagnostics(self):
        return {"tracker_frame_id": self.calls, "with_reid_runtime": False, "frames_with_reid_features": 0}


def test_run_comparison_fresh_state_separate_dirs_and_reid_guard(synthetic_video: Path, tmp_path: Path):
    loads = []

    def loader(config, models_dir):
        loads.append(config.tracker_config)
        return _CountingTracker()

    base = ProcessingConfig(segment_start_s=1.0, segment_duration_s=1.0)
    out = tmp_path / "cmp"
    records = comparison.run_comparison(synthetic_video, base, ["A", "B", "C", "D"], out, model_loader=loader,
                                        models_dir=tmp_path / "models", log=lambda m: None)
    assert loads == ["bytetrack.yaml", "bytetrack.yaml", "botsort.yaml", "configs/trackers/botsort_reid.yaml"]
    dirs = {r.run_dir for r in records}
    assert len(dirs) == 4
    for r in records[:3]:
        assert r.excluded_reason is None, r.excluded_reason
        assert r.summary["processed_frames"] == 10
        assert r.tracker_diagnostics["tracker_frame_id"] == 10  # stepped on empty frames too
    assert records[0].frame_indices == records[1].frame_indices
    # Fresh tracker per run: identical outputs, IDs restart at 1.
    assert records[0].summary == records[1].summary
    # The stub never produced appearance features, so D must not be labelled as ReID.
    assert records[3].reid_verified is False
    assert "ReID" in records[3].excluded_reason
    report = comparison.build_report(records, {"segment_start_s": 1.0})
    json_path, md_path = comparison.write_report(report, out)
    assert json_path.exists() and "not compared" in md_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Synthetic demo (installed ByteTrack, generated boxes)
# ---------------------------------------------------------------------------


def test_demo_inputs_follow_the_specification():
    assert synthetic_demo.target_box(1) == synthetic_demo.target_box(5)
    x1_6 = synthetic_demo.target_box(6)[0]
    assert x1_6 - synthetic_demo.target_box(5)[0] == 2.0
    assert synthetic_demo.raw_detections("missing", 7) == []
    assert synthetic_demo.raw_detections("weak", 7)[0][4] == 0.18
    assert synthetic_demo.apply_cutoff(synthetic_demo.raw_detections("weak", 7), 0.25) == []
    assert synthetic_demo.apply_cutoff(synthetic_demo.raw_detections("weak", 7), 0.10)


def test_demo_runs_installed_bytetrack_with_fresh_state():
    runs, settings = synthetic_demo.run_demo()
    assert settings["tracker_type"] == "bytetrack"
    assert len(runs) == 4
    for r in runs:
        assert r.tracker_steps == synthetic_demo.NUM_FRAMES  # stepped on empty frames too
        assert r.ids[0] == 1  # fresh ID counter for every run
    by = {(r.scenario, r.cutoff): r for r in runs}
    # Without any box in the gap the tracker cannot report the target there.
    assert all(by[("missing", c)].ids[f - 1] is None for c in (0.25, 0.10) for f in synthetic_demo.GAP_FRAMES)
    # At cutoff 0.25 the weak boxes never reach the tracker, so it behaves like "missing".
    assert by[("weak", 0.25)].ids == by[("missing", 0.25)].ids
    # ByteTrack's low-score second association keeps the ID when weak boxes are passed on.
    assert set(by[("weak", 0.10)].ids) == {1}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_demo_writes_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(compare_tracking, "DEMO_OUT", tmp_path / "demo")
    fig = tmp_path / "continuity.png"
    assert compare_tracking.main(["--demo", "--figure", str(fig)]) == 0
    assert fig.exists() and fig.stat().st_size > 0
    assert (tmp_path / "demo" / "demo_results.json").exists()
    assert "SYNTHETIC" not in capsys.readouterr().err


def test_cli_failure_paths(tmp_path: Path, capsys):
    assert compare_tracking.main([]) == 2
    assert compare_tracking.main(["--video", str(tmp_path / "missing.mp4"), "--start", "0"]) == 2
    assert "Video not found" in capsys.readouterr().err
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    assert compare_tracking.main(["--video", f'"{video}"', "--start", "0", "--weights", str(tmp_path / "no.pt")]) == 2
    assert "weights not found" in capsys.readouterr().err
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    assert compare_tracking.main(["--video", str(video), "--start", "0", "--weights", str(weights), "--runs", "A,Z"]) == 2
    assert "Unknown run label" in capsys.readouterr().err
    assert compare_tracking.main(["--video", str(video), "--weights", str(weights)]) == 2  # no --start
    assert compare_tracking.main(["--summarize-review", str(tmp_path / "none.csv")]) == 2
