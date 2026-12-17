"""Tracklet continuity experiment for Football Vision.

Question: when a player is partly hidden or leaves the frame, what helps the
tracker keep the same ID on the same person - and where does it still fail?

Modes (run from the project root):

    # 1. Weight-free synthetic test of the installed ByteTrack (no video, no network)
    python compare_tracking.py --demo

    # 2. Tracker-independent choice of interval and events (detector only, no tracker)
    python compare_tracking.py --scan --video "data/videos/match.mp4" --seconds 25

    # 3. Paired comparison on the same decoded frames (A,B by default; --suite portfolio adds C,D)
    python compare_tracking.py --video "data/videos/match.mp4" --start 97 --seconds 25 --suite portfolio

    # 4. After filling in review_sheet.csv by hand
    python compare_tracking.py --summarize-review data/video_runs/comparisons/<dir>/review/review_sheet.csv

Outputs from real footage go to data/video_runs/ and data/application/
(both ignored by Git). Only the synthetic figure docs/continuity.png is meant
to be public.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from video_analysis.app_state import normalize_local_path  # noqa: E402
from video_analysis.config import (  # noqa: E402
    APPLICATION_DIR,
    DEFAULT_IMGSZ,
    MAX_SEGMENT_SECONDS,
    MODELS_DIR,
    RUNS_DIR,
    ProcessingConfig,
)

DEMO_FIGURE = ROOT / "docs" / "continuity.png"
DEMO_OUT = RUNS_DIR / "demo"
SCANS_DIR = RUNS_DIR / "scans"
COMPARISONS_DIR = RUNS_DIR / "comparisons"
MAX_DEMO_VIDEO_S = 25.0


class CliError(Exception):
    """User-facing error: printed without a traceback, exit code 2."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="synthetic ByteTrack test (no weights, no video)")
    mode.add_argument("--scan", action="store_true", help="detector-only scan to choose interval and events")
    mode.add_argument("--summarize-review", metavar="CSV", help="summarise a filled-in review_sheet.csv")
    mode.add_argument("--from-comparison", metavar="DIR", help="re-export review sheets / demo video from finished runs")
    p.add_argument("--video", help="path to the source MP4 (quotes and spaces are fine)")
    p.add_argument("--start", type=float, help="interval start in seconds (source video time)")
    p.add_argument("--seconds", type=float, default=25.0, help="interval length in seconds (default 25)")
    p.add_argument("--suite", default="default", choices=["default", "portfolio", "portfolio-no-reid"],
                   help="default = A,B; portfolio = A,B,C,D; portfolio-no-reid = A,B,C")
    p.add_argument("--runs", help="explicit comma-separated run labels, e.g. A,C (overrides --suite)")
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    p.add_argument("--device", default="cpu", help='"cpu" or a CUDA index such as "0"')
    p.add_argument("--weights", help="local YOLO weights (default data/models/yolo11n.pt)")
    p.add_argument("--render-video", action="store_true", help="also write annotated.mp4 for every run (slower)")
    p.add_argument("--no-review", action="store_true", help="skip review sheet and contact sheets")
    p.add_argument("--export-demo", metavar="RUN",
                   help="write a private side-by-side H.264 video of A vs RUN to data/application/")
    p.add_argument("--figure", default=str(DEMO_FIGURE), help="output path of the synthetic timeline (--demo)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# --demo
# ---------------------------------------------------------------------------

def cmd_demo(args) -> int:
    from video_analysis import synthetic_demo

    runs, settings = synthetic_demo.run_demo()
    print("Synthetic ByteTrack continuity test (generated boxes, installed tracker, no YOLO weights)")
    print(synthetic_demo.format_table(runs))
    print()
    for r in runs:
        print(f"  {r.label:<34s} -> {synthetic_demo.describe(r)}  (tracker stepped {r.tracker_steps}x)")
    json_path = synthetic_demo.save_results(runs, settings, DEMO_OUT)
    fig = synthetic_demo.plot_timeline(runs, args.figure, settings)
    print(f"\nResults: {_rel(json_path)}\nFigure:  {_rel(fig)}")
    return 0


# ---------------------------------------------------------------------------
# --scan
# ---------------------------------------------------------------------------

def _video_arg(args) -> Path:
    if not args.video:
        raise CliError("--video is required for this mode.")
    path = normalize_local_path(args.video, base_dir=ROOT)
    if not path.is_file():
        raise CliError(f"Video not found: {path}")
    return path


def _scan_dir(video: Path) -> Path:
    return SCANS_DIR / video.stem


def _video_fingerprint(video: Path) -> dict:
    st = video.stat()
    return {"name": video.name, "size_bytes": st.st_size, "mtime": int(st.st_mtime)}


def load_or_scan(video: Path, weights: Path, imgsz: int, device: str, start_s: float | None = None,
                 duration_s: float | None = None, force: bool = False):
    """Detector-only scan cached per video. A partial scan is used only for its own interval."""
    import pandas as pd

    from video_analysis import events

    d = _scan_dir(video)
    meta_path = d / "scan_meta.json"
    params = {"sample_fps": 5.0, "imgsz": imgsz, "conf": 0.25, "video": _video_fingerprint(video)}
    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        covers = meta.get("start_s") is None or (
            start_s is not None and meta["start_s"] <= start_s and meta["end_s"] >= start_s + (duration_s or 0))
        if meta.get("params") == params and covers:
            return pd.read_csv(d / "scan_detections.csv"), meta
    d.mkdir(parents=True, exist_ok=True)
    print(f"Detector-only scan ({'full video' if start_s is None else f'{start_s}s + {duration_s}s'}), 5 samples/s ...")
    dets, frames = events.scan_detections(video, weights, sample_fps=5.0, imgsz=imgsz, conf=0.25, device=device,
                                          start_s=start_s or 0.0, duration_s=duration_s)
    dets.to_csv(d / "scan_detections.csv", index=False)
    frames.to_csv(d / "scan_frames.csv", index=False)
    meta = {"params": params, "start_s": start_s, "end_s": (start_s + duration_s) if start_s is not None else None,
            "sampled_frames": int(len(frames)), "detections": int(len(dets)),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dets, meta


def events_for_interval(dets, start_s: float, seconds: float):
    from video_analysis import events

    episodes = events.transient_episodes(events.build_episodes(events.overlapping_pairs(dets)))
    return events.select_events(episodes, start_s, seconds), episodes


def cmd_scan(args) -> int:
    from video_analysis import events, video_io

    video = _video_arg(args)
    weights = _weights(args)
    meta = video_io.get_video_metadata(video)
    dets, _ = load_or_scan(video, weights, args.imgsz, args.device)
    episodes = events.transient_episodes(events.build_episodes(events.overlapping_pairs(dets)))
    start, count = events.best_window(episodes, meta.duration_s_nominal, window_s=args.seconds)
    chosen = events.select_events(episodes, start, args.seconds)
    d = _scan_dir(video)
    events.events_to_dataframe(chosen).to_csv(d / "events.csv", index=False)
    selection = {
        "rule": "window with most short (<=6s) two-person box overlaps from detector-only scan; ties -> more overlap time, then earliest. No tracker output used.",
        "video": video.name, "window_start_s": start, "window_s": args.seconds, "episodes_in_window": count,
        "transient_episodes_in_video": len(episodes), "events": [e.event_id for e in chosen],
    }
    (d / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"Short two-person overlaps in the whole video: {len(episodes)}")
    print(f"Suggested interval: start {start:.0f}s, {args.seconds:.0f}s long ({count} overlaps inside)")
    for e in chosen:
        print(f"  {e.event_id}: overlap {e.overlap_start_s}-{e.overlap_end_s}s near ({e.loc_x:.0f},{e.loc_y:.0f}) px, {e.kind}")
    print(f"\nNext:\n  python compare_tracking.py --video \"{_rel(video)}\" --start {start:.0f} --seconds {args.seconds:.0f} --suite portfolio")
    print(f"Saved: {_rel(d / 'selection.json')}, {_rel(d / 'events.csv')}")
    return 0


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def _weights(args) -> Path:
    w = normalize_local_path(args.weights, base_dir=ROOT) if args.weights else MODELS_DIR / "yolo11n.pt"
    if not w.is_file():
        raise CliError(f"YOLO weights not found: {w}. Put yolo11n.pt in data/models/ (see docs/video_analysis.md).")
    return w


def _labels(args) -> list[str]:
    from video_analysis import comparison

    if args.runs:
        labels = [x.strip().upper() for x in args.runs.split(",") if x.strip()]
        unknown = [x for x in labels if x not in comparison.RUN_SPECS]
        if unknown:
            raise CliError(f"Unknown run label(s): {unknown}. Known: {sorted(comparison.RUN_SPECS)}")
        return labels
    return comparison.suite_labels(args.suite)


def _context(args, video: Path, start: float, seconds: float, labels: list[str]) -> dict:
    import torch
    import ultralytics

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": video.name, "segment_start_s": start, "segment_duration_s": seconds, "runs": labels,
        "imgsz": args.imgsz, "device": args.device, "class": "person (COCO 0)", "roi": None,
        "ultralytics": ultralytics.__version__, "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "command": "python compare_tracking.py " + " ".join(sys.argv[1:]),
    }


def cmd_compare(args) -> int:
    from video_analysis import comparison

    video = _video_arg(args)
    weights = _weights(args)
    if args.start is None:
        raise CliError("--start is required (run --scan first to get a tracker-independent suggestion).")
    if not (0 < args.seconds <= MAX_SEGMENT_SECONDS):
        raise CliError(f"--seconds must be in (0, {MAX_SEGMENT_SECONDS}].")
    labels = _labels(args)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = COMPARISONS_DIR / f"{stamp}_{video.stem}_{args.start:g}s_{args.seconds:g}s"
    base = ProcessingConfig(segment_start_s=args.start, segment_duration_s=args.seconds, imgsz=args.imgsz,
                            device=args.device, weights_path=str(weights))

    # Events are fixed BEFORE any tracker runs (detector geometry only).
    events_df = None
    if not args.no_review:
        from video_analysis import events as ev_mod

        dets, _ = load_or_scan(video, weights, args.imgsz, args.device, start_s=args.start, duration_s=args.seconds)
        chosen, _ = events_for_interval(dets, args.start, args.seconds)
        events_df = ev_mod.events_to_dataframe(chosen)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "review").mkdir(exist_ok=True)
        events_df.to_csv(out_dir / "review" / "events.csv", index=False)
        print(f"Events fixed before tracking: {len(chosen)} ({', '.join(e.event_id for e in chosen) or 'none found'})")

    records = comparison.run_comparison(video, base, labels, out_dir, render_video=args.render_video)
    context = _context(args, video, args.start, args.seconds, labels)
    report = comparison.build_report(records, context)
    json_path, md_path = comparison.write_report(report, out_dir)
    print()
    print(md_path.read_text(encoding="utf-8"))
    for r in records:
        if r.label == "D" or r.reid_verified is not None:
            diag = r.tracker_diagnostics or {}
            print(f"[{r.label}] ReID check: with_reid={diag.get('with_reid_runtime')}, model={diag.get('reid_model_runtime')}, "
                  f"frames with appearance features on tracks={diag.get('frames_with_reid_features')}, verified={r.reid_verified}")
    if events_df is not None and len(events_df):
        _write_review(video, out_dir, records, events_df, args.start, args.seconds)
    if args.export_demo:
        _export_demo(video, out_dir, records, events_df, args.start, args.seconds, args.export_demo.upper())
    print(f"\nComparison: {_rel(json_path)}\nSummary:    {_rel(md_path)}")
    return 0 if all(r.excluded_reason is None for r in records) else 1


def _run_tables(out_dir: Path, records) -> dict:
    import pandas as pd

    tables = {}
    for r in records:
        if r.excluded_reason is not None or not r.run_dir:
            continue
        run_dir = ROOT / r.run_dir if not Path(r.run_dir).is_absolute() else Path(r.run_dir)
        tables[r.label] = (pd.read_csv(run_dir / "tracks.csv"), pd.read_csv(run_dir / "frames.csv"))
    return tables


def _write_review(video: Path, out_dir: Path, records, events_df, start: float, seconds: float,
                  *, reexport: bool = False) -> None:
    from video_analysis import review

    tables = _run_tables(out_dir, records)
    if not tables:
        print("No completed aligned runs - review sheet skipped.")
        return
    sheet = review.build_review_rows(events_df, tables)
    review_dir = out_dir / "review"
    # Never reset human decisions, notes or evidence on re-export.
    if reexport or (review_dir / "review_sheet.csv").exists():
        parent = review_dir
        review_dir = parent / "aligned"
        n = 2
        while review_dir.exists():
            review_dir = parent / f"aligned_{n}"
            n += 1
        review_dir.mkdir(parents=True, exist_ok=False)
        print(f"Fresh review in {_rel(review_dir)}. Earlier reviews are unchanged.")
    sheet_path = review_dir / "review_sheet.csv"
    titles = {r.label: r.title for r in records}
    images = review.write_contact_sheets(video, events_df, tables, start, seconds, review_dir, titles)
    sheet.to_csv(sheet_path, index=False, mode="x")
    print(f"\nReview sheet (all rows pending until a person checks them): {_rel(sheet_path)}")
    print(sheet[["event_id", "run", "target_id_before", "id_at_target_pos_after", "auto_hint"]].to_string(index=False))
    print(f"Contact sheets: {', '.join(_rel(p) for p in images)}")


def _export_demo(video: Path, out_dir: Path, records, events_df, start: float, seconds: float, other: str) -> None:
    import numpy as np

    from video_analysis import review, video_io

    tables = _run_tables(out_dir, records)
    if "A" not in tables or other not in tables:
        print(f"Demo video skipped: runs A and {other} must both be complete and aligned.")
        return
    titles = {r.label: r.title for r in records}
    meta = video_io.get_video_metadata(video)
    if events_df is not None and len(events_df):
        cx, cy = float(np.median(events_df["loc_x"])), float(np.median(events_df["loc_y"]))
    else:
        cx, cy = meta.width / 2.0, meta.height / 2.0
    w, h = min(1280, meta.width), min(720, meta.height)
    crop = review.Crop(int(min(max(0, cx - w / 2), meta.width - w)), int(min(max(0, cy - h / 2), meta.height - h)), w, h)
    dur = min(seconds, MAX_DEMO_VIDEO_S)
    frames = tables["A"][1]
    frames = frames[frames["timestamp_s"] < start + dur]
    APPLICATION_DIR.mkdir(parents=True, exist_ok=True)
    out = APPLICATION_DIR / f"demo_A_vs_{other}_{video.stem}_{start:g}s.mp4"
    info = review.write_side_by_side_video(video, (titles["A"], tables["A"][0]), (titles[other], tables[other][0]),
                                           frames, start, dur, crop, out, scale=0.75)
    info["crop_xywh"] = [crop.x, crop.y, crop.w, crop.h]
    info["source_interval_s"] = [start, start + dur]
    (out_dir / f"demo_A_vs_{other}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nPrivate demo video: {_rel(out)}  verified={info['ok']} frames={info['frames_decoded']} "
          f"duration={info['duration_s']}s codec={info['codec']} size={info['size']}")


def cmd_from_comparison(args) -> int:
    import pandas as pd

    from video_analysis import comparison

    out_dir = normalize_local_path(args.from_comparison, base_dir=ROOT)
    report_path = out_dir / "comparison.json"
    if not report_path.is_file():
        raise CliError(f"comparison.json not found in {out_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ctx = report["context"]
    video = _video_arg(args) if args.video else None
    if video is None:
        raise CliError("--video is required with --from-comparison (paths are not stored in public outputs).")
    if ctx.get("video") and video.name != ctx["video"]:
        raise CliError("Use the original video recorded in comparison.json.")
    records = []
    for r in report["runs"]:
        if r.get("excluded_reason"):
            continue
        frames = pd.read_csv(ROOT / r["run_dir"] / "frames.csv") if r.get("run_dir") else pd.DataFrame(columns=["frame_index"])
        rec = comparison.RunRecord(
            label=r["label"], title=r["title"], purpose=r["purpose"], status=r["status"], run_dir=r["run_dir"],
            tracker_config=r["tracker_config"], confidence=r["confidence"], settings=r["settings"],
            tracker_settings=r["tracker_settings"], tracker_diagnostics=r["tracker_diagnostics"], timing=r["timing"],
            frame_indices=[int(v) for v in frames["frame_index"]], summary=r["summary"],
            reid_verified=r.get("reid_verified"), excluded_reason=r.get("excluded_reason"))
        records.append(rec)
    ev_path = out_dir / "review" / "events.csv"
    try:
        events_df = pd.read_csv(ev_path) if ev_path.exists() else None
    except pd.errors.EmptyDataError:
        events_df = None
    start, seconds = float(ctx["segment_start_s"]), float(ctx["segment_duration_s"])
    if not args.no_review:
        if events_df is None or events_df.empty:
            print("No selected events in this comparison. Review skipped.")
        else:
            _write_review(video, out_dir, records, events_df, start, seconds, reexport=True)
    if args.export_demo:
        _export_demo(video, out_dir, records, events_df, start, seconds, args.export_demo.upper())
    return 0


# ---------------------------------------------------------------------------
# --summarize-review
# ---------------------------------------------------------------------------

def cmd_summarize_review(args) -> int:
    import pandas as pd

    from video_analysis import review

    path = normalize_local_path(args.summarize_review, base_dir=ROOT)
    if not path.is_file():
        raise CliError(f"Review sheet not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in ("event_id", "run", "review_status", "outcome") if c not in df.columns]
    if missing:
        raise CliError(f"Review sheet is missing columns: {missing}")
    if df[["event_id", "run"]].isna().any().any() or df.duplicated(["event_id", "run"]).any():
        raise CliError("Each row needs a unique (event_id, run) pair. Check missing or duplicate values.")
    summary = review.summarize_review(df)
    print(review.format_review_summary(summary))
    out = path.with_name("review_summary.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {_rel(out)}")
    return 0


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.demo:
            return cmd_demo(args)
        if args.scan:
            return cmd_scan(args)
        if args.summarize_review:
            return cmd_summarize_review(args)
        if args.from_comparison:
            return cmd_from_comparison(args)
        if args.video:
            return cmd_compare(args)
        raise CliError("Choose a mode: --demo, --scan --video ..., --video ... --start ..., or --summarize-review CSV.")
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
