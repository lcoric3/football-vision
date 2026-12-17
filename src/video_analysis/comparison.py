"""Controlled tracker comparison on one clip (runs A-D of compare_tracking.py).

Every run re-uses ``pipeline.process_video`` with the same source interval,
weights, image size, class, device and ROI; only the tracker YAML and the
detector confidence differ. Each run gets a fresh tracker (new model
instance) and its own output directory. Runs are compared only when they
finished successfully and decoded exactly the same frames.

The summary numbers below describe *fragmentation*, not identity accuracy:
without ground truth they cannot say whether an ID stayed on the right
person. Identity is checked separately on reviewed events (``review.py``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import pandas as pd

from . import pipeline, tracking
from .config import MODELS_DIR, PROJECT_ROOT, ProcessingConfig

SHORT_ID_FRAMES = 3  # "IDs observed in fewer than three frames"
BASELINE_CONF = 0.25  # app default; boxes below it can only come from runs with a lower detector cutoff


@dataclass(frozen=True)
class RunSpec:
    label: str
    tracker_config: str
    confidence: float
    purpose: str
    expect_reid: bool = False

    @property
    def title(self) -> str:
        name = {"bytetrack.yaml": "ByteTrack", "botsort.yaml": "BoT-SORT (ReID off)"}.get(
            self.tracker_config, "BoT-SORT (ReID on)" if self.expect_reid else self.tracker_config
        )
        return f"{self.label}: {name}, conf {self.confidence:.2f}"


RUN_SPECS: dict[str, RunSpec] = {
    "A": RunSpec("A", "bytetrack.yaml", 0.25, "Existing baseline (app default)"),
    "B": RunSpec("B", "bytetrack.yaml", 0.10, "Do weak detections help ByteTrack keep IDs?"),
    "C": RunSpec("C", "botsort.yaml", 0.10, "Different tracker at the same detector threshold"),
    "D": RunSpec("D", "configs/trackers/botsort_reid.yaml", 0.10, "Isolate the effect of appearance features",
                 expect_reid=True),
}
SUITES = {"default": ["A", "B"], "portfolio": ["A", "B", "C", "D"], "portfolio-no-reid": ["A", "B", "C"]}
PAIRS = [("A", "B"), ("B", "C"), ("C", "D")]


def suite_labels(suite: str) -> list[str]:
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; choose one of {sorted(SUITES)}")
    return list(SUITES[suite])


def config_for(spec: RunSpec, base: ProcessingConfig) -> ProcessingConfig:
    """Same base settings for every run; only tracker YAML and detector confidence change."""
    return replace(base, tracker_config=spec.tracker_config, confidence_threshold=spec.confidence)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _longest_consecutive(positions: list[int]) -> int:
    best = cur = 0
    prev = None
    for p in positions:
        cur = cur + 1 if prev is not None and p == prev + 1 else 1
        best = max(best, cur)
        prev = p
    return best


def filtered_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    """Same filtering policy for every run: drop polygon-ROI exclusions, no manual corrections."""
    if tracks.empty:
        return tracks
    df = tracks[tracks["track_id"].notna()]
    if "roi_excluded" in df.columns:
        df = df[~df["roi_excluded"].fillna(False).astype(bool)]
    return df


def summarize_run(tracks: pd.DataFrame, frames: pd.DataFrame) -> dict:
    """Fragmentation summary of one run.

    ``longest_consecutive_frames`` counts consecutive *processed* frames
    (rows of frames.csv) in which the same ID was reported.
    """
    df = filtered_tracks(tracks)
    processed = int(len(frames))
    if df.empty:
        return {"processed_frames": processed, "frames_with_confirmed_id": 0, "unique_track_ids": 0,
                "ids_seen_in_fewer_than_3_frames": 0, "longest_consecutive_frames": 0,
                "median_frames_per_id": 0.0, "confirmed_boxes": 0, "boxes_below_baseline_conf": 0,
                "mean_ids_per_frame": 0.0}
    position = {int(fi): k for k, fi in enumerate(frames["frame_index"].tolist())}
    per_id = df.groupby("track_id")["frame_index"].apply(lambda s: sorted({position[int(v)] for v in s if int(v) in position}))
    counts = per_id.apply(len)
    return {
        "processed_frames": processed,
        "frames_with_confirmed_id": int(df["frame_index"].nunique()),
        "unique_track_ids": int(df["track_id"].nunique()),
        "ids_seen_in_fewer_than_3_frames": int((counts < SHORT_ID_FRAMES).sum()),
        "longest_consecutive_frames": int(max(_longest_consecutive(p) for p in per_id)),
        "median_frames_per_id": float(counts.median()),
        "confirmed_boxes": int(len(df)),
        # boxes kept by the tracker although the detector score was below the app default 0.25
        "boxes_below_baseline_conf": int((df["confidence"] < BASELINE_CONF).sum()) if "confidence" in df.columns else 0,
        "mean_ids_per_frame": round(len(df) / processed, 2) if processed else 0.0,
    }


# ---------------------------------------------------------------------------
# Alignment / validity
# ---------------------------------------------------------------------------

ALIGN_KEYS = ("source_video_path", "segment_start_s", "segment_duration_s", "imgsz", "device", "roi",
              "roi_polygon", "weights_sha256", "model_name")


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class RunRecord:
    label: str
    title: str
    purpose: str
    status: str
    run_dir: str | None
    tracker_config: str
    confidence: float
    settings: dict
    tracker_settings: dict | None
    tracker_diagnostics: dict | None
    timing: dict | None
    frame_indices: list[int]
    summary: dict | None
    reid_verified: bool | None = None
    excluded_reason: str | None = None

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("frame_indices")
        d["frames_first_last"] = [self.frame_indices[0], self.frame_indices[-1]] if self.frame_indices else None
        return d


def check_run_validity(rec: RunRecord, expect_reid: bool) -> str | None:
    """Reason why a run cannot enter paired comparisons, or None if usable."""
    if rec.status not in ("success", "no_detections"):
        return f"run status is {rec.status!r}"
    if not rec.frame_indices:
        return "no frames processed"
    diag = rec.tracker_diagnostics or {}
    if diag and diag.get("tracker_frame_id") not in (None, -1) and diag["tracker_frame_id"] != len(rec.frame_indices):
        return (f"tracker was stepped {diag['tracker_frame_id']} times for {len(rec.frame_indices)} frames "
                "(empty frames skipped?)")
    if expect_reid and not rec.reid_verified:
        return "ReID requested but no appearance features were observed on tracks"
    return None


def alignment_problems(records: list[RunRecord]) -> dict[str, str]:
    """Compare every usable run to the first usable one; return {label: problem}."""
    usable = [r for r in records if r.excluded_reason is None]
    if not usable:
        return {}
    ref = usable[0]
    problems: dict[str, str] = {}
    for r in usable[1:]:
        if r.frame_indices != ref.frame_indices:
            problems[r.label] = (f"decoded frames differ from run {ref.label} "
                                 f"({len(r.frame_indices)} vs {len(ref.frame_indices)} frames)")
            continue
        for key in ALIGN_KEYS:
            if r.settings.get(key) != ref.settings.get(key):
                problems[r.label] = f"setting {key!r} differs from run {ref.label}"
                break
    return problems


def paired_comparisons(records: list[RunRecord], pairs=PAIRS) -> list[dict]:
    by_label = {r.label: r for r in records}
    out = []
    for a, b in pairs:
        ra, rb = by_label.get(a), by_label.get(b)
        if ra is None or rb is None:
            continue
        entry = {"pair": f"{a} vs {b}", "changed": _changed(ra, rb)}
        reasons = [f"{r.label}: {r.excluded_reason}" for r in (ra, rb) if r.excluded_reason]
        if reasons:
            entry.update(status="excluded", reason="; ".join(reasons))
        else:
            entry.update(status="compared", values={a: ra.summary, b: rb.summary},
                         difference_b_minus_a={k: _diff(rb.summary[k], ra.summary[k]) for k in ra.summary})
        out.append(entry)
    return out


def _changed(ra: RunRecord, rb: RunRecord) -> str:
    parts = []
    if ra.tracker_config != rb.tracker_config:
        parts.append(f"tracker {ra.tracker_config} -> {rb.tracker_config}")
    if ra.confidence != rb.confidence:
        parts.append(f"detector conf {ra.confidence} -> {rb.confidence}")
    return ", ".join(parts) or "nothing"


def _diff(b, a):
    try:
        return round(b - a, 3)
    except TypeError:
        return None


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_comparison(
    video_path: str | Path,
    base_config: ProcessingConfig,
    labels: list[str],
    out_dir: Path,
    model_loader: Callable = tracking.load_model,
    models_dir: Path = MODELS_DIR,
    render_video: bool = False,
    log: Callable[[str], None] = print,
) -> list[RunRecord]:
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = tracking.resolve_weights_path(base_config, models_dir)
    weights_sha = file_sha256(weights) if weights.exists() else None
    records: list[RunRecord] = []
    for label in labels:
        spec = RUN_SPECS[label]
        cfg = config_for(spec, base_config)
        log(f"[{label}] {spec.title} ...")
        result = pipeline.process_video(
            video_path, cfg, model_loader=model_loader, models_dir=models_dir, runs_dir=out_dir,
            render_video=render_video, run_id=f"run_{label}",
            progress_callback=_progress_printer(label, log),
        )
        meta = json.loads(result.metadata_path.read_text(encoding="utf-8")) if result.metadata_path and result.metadata_path.exists() else {}
        frames = pd.read_csv(result.frames_csv_path) if result.frames_csv_path else pd.DataFrame(columns=["frame_index"])
        diag = result.tracker_diagnostics or meta.get("tracker_diagnostics")
        settings = {
            "source_video_path": str(Path(video_path).resolve()),
            "segment_start_s": result.segment_start_s, "segment_duration_s": result.segment_duration_s,
            "imgsz": cfg.imgsz, "device": cfg.device, "roi": cfg.roi, "roi_polygon": cfg.roi_polygon,
            "model_name": cfg.model_name, "weights_path": str(weights), "weights_sha256": weights_sha,
            "person_class_id": cfg.person_class_id, "render_video": render_video,
        }
        reid_verified = None
        if spec.expect_reid or (meta.get("tracker_settings") or {}).get("with_reid"):
            reid_verified = bool(diag and diag.get("with_reid_runtime") and diag.get("frames_with_reid_features", 0) > 0)
        rec = RunRecord(
            label=label, title=spec.title, purpose=spec.purpose, status=result.status,
            run_dir=_rel(result.run_dir), tracker_config=spec.tracker_config, confidence=spec.confidence,
            settings=settings, tracker_settings=meta.get("tracker_settings"), tracker_diagnostics=diag,
            timing=result.timing, frame_indices=[int(v) for v in frames["frame_index"].tolist()],
            summary=summarize_run(result.tracks_df, frames) if result.frames_csv_path else None,
            reid_verified=reid_verified,
        )
        rec.excluded_reason = check_run_validity(rec, spec.expect_reid)
        if result.error_message:
            log(f"[{label}] {result.status}: {result.error_message}")
        records.append(rec)
    for label, problem in alignment_problems(records).items():
        next(r for r in records if r.label == label).excluded_reason = f"misaligned: {problem}"
    return records


def _progress_printer(label: str, log: Callable[[str], None]):
    def cb(done: int, total: int | None) -> None:
        if done % 125 == 0 or (total and done == total):
            log(f"[{label}]   {done}/{total or '?'} frames")
    return cb


def _rel(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def build_report(records: list[RunRecord], context: dict) -> dict:
    return {
        "kind": "tracker_comparison",
        "context": context,
        "metric_notes": {
            "filtering": "Same policy in every run: rows with a track ID, polygon-ROI exclusions removed, no manual corrections.",
            "processed_frames": "Frames decoded from the interval and passed to the tracker (empty frames included).",
            "frames_with_confirmed_id": "Frames in which the tracker returned at least one confirmed ID.",
            "unique_track_ids": "Distinct IDs in the run. NOT a player count: one player can receive several IDs.",
            "ids_seen_in_fewer_than_3_frames": "Very short-lived IDs - usually fragments or false positives.",
            "longest_consecutive_frames": "Longest run of consecutive processed frames carrying the same ID.",
            "boxes_below_baseline_conf": "Confirmed boxes whose detector score was below 0.25 (only possible when the detector cutoff is lower) - shows whether weak detections were actually used.",
            "mean_ids_per_frame": "Confirmed boxes per processed frame.",
            "elapsed": "timing.frame_loop_s = decode + YOLO + tracker + CSV row building (video rendering only if render_video). Model loading reported separately.",
            "limits": "These summaries describe fragmentation. They cannot establish identity accuracy (no ground truth). No IDF1/HOTA/ID-switch counts are reported.",
        },
        "runs": [r.public_dict() for r in records],
        "paired_comparisons": paired_comparisons(records),
    }


def interpretation_text(report: dict) -> str:
    """Short, cautious plain-English reading of the numbers (written next to comparison.json)."""
    lines = ["# Tracker comparison - automatic summary", ""]
    ctx = report["context"]
    lines.append(f"Interval: {ctx.get('segment_start_s')} s + {ctx.get('segment_duration_s')} s, "
                 f"imgsz {ctx.get('imgsz')}, device {ctx.get('device')}, ultralytics {ctx.get('ultralytics')}.")
    lines.append("")
    lines.append("| Run | Status | Frames | Frames with ID | Unique IDs | IDs < 3 frames | Longest span (frames) | Boxes < 0.25 | IDs per frame | Loop time (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in report["runs"]:
        s = r.get("summary") or {}
        t = (r.get("timing") or {}).get("frame_loop_s", "")
        status = r["status"] if not r.get("excluded_reason") else f"{r['status']} (excluded: {r['excluded_reason']})"
        lines.append(f"| {r['title']} | {status} | {s.get('processed_frames', '')} | {s.get('frames_with_confirmed_id', '')} | "
                     f"{s.get('unique_track_ids', '')} | {s.get('ids_seen_in_fewer_than_3_frames', '')} | "
                     f"{s.get('longest_consecutive_frames', '')} | {s.get('boxes_below_baseline_conf', '')} | "
                     f"{s.get('mean_ids_per_frame', '')} | {t} |")
    lines.append("")
    for p in report["paired_comparisons"]:
        if p["status"] != "compared":
            lines.append(f"- {p['pair']}: not compared ({p['reason']}).")
            continue
        d = p["difference_b_minus_a"]
        lines.append(
            f"- {p['pair']} ({p['changed']}): unique IDs {d['unique_track_ids']:+}, short IDs {d['ids_seen_in_fewer_than_3_frames']:+}, "
            f"longest span {d['longest_consecutive_frames']:+} frames, frames with an ID {d['frames_with_confirmed_id']:+}."
        )
    lines += ["", "Fewer IDs and longer spans mean less fragmentation, not necessarily correct identity: an ID can survive "
              "an occlusion on the wrong person. Check the reviewed events (review/) before drawing conclusions."]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    json_path = out_dir / "comparison.json"
    md_path = out_dir / "interpretation.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text(interpretation_text(report), encoding="utf-8")
    return json_path, md_path
