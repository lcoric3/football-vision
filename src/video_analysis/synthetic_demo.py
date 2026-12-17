"""Deterministic, weight-free test of the installed ByteTrack implementation.

The same synthetic target motion is fed twice to Ultralytics' ``BYTETracker``:

* ``weak``    - during frames 6-13 the detector still "sees" the person, but
                with a low score (0.18), as happens under partial occlusion;
* ``missing`` - during frames 6-13 there is no detection at all, as happens
                under full occlusion or when the player leaves the frame.

Each scenario is run with a detector cutoff of 0.25 (the app default) and
0.10, applied *before* tracking exactly like YOLO's ``conf`` argument. The
tracker is stepped on every frame, including empty ones, and every run
starts from fresh tracker state. Nothing about the outcome is hard-coded:
the reported IDs are whatever the installed tracker returns.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

NUM_FRAMES = 18
GAP_FRAMES = tuple(range(6, 14))  # 1-based frames 6..13
BOX_W, BOX_H = 20, 40
START_X, START_Y = 100.0, 100.0
STATIONARY_FRAMES = 5
SPEED_PX = 2.0
STRONG_SCORE = 0.90
WEAK_SCORE = 0.18
IMAGE_SHAPE = (360, 640)  # (h, w) of the imaginary frame
CUTOFFS = (0.25, 0.10)
SCENARIOS = ("weak", "missing")


def target_box(frame_no: int) -> tuple[float, float, float, float]:
    """xyxy of the synthetic person at 1-based ``frame_no``: still for 5 frames, then +2 px/frame."""
    moved = max(0, frame_no - STATIONARY_FRAMES) * SPEED_PX
    x1 = START_X + moved
    return (x1, START_Y, x1 + BOX_W, START_Y + BOX_H)


def raw_detections(scenario: str, frame_no: int) -> list[tuple[float, float, float, float, float]]:
    """Detector output BEFORE the cutoff: list of (x1, y1, x2, y2, score)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}")
    in_gap = frame_no in GAP_FRAMES
    if in_gap and scenario == "missing":
        return []
    score = WEAK_SCORE if in_gap else STRONG_SCORE
    return [(*target_box(frame_no), score)]


def apply_cutoff(dets, cutoff: float):
    """Mirror YOLO's ``conf`` filter (keeps scores strictly above the threshold)."""
    return [d for d in dets if d[4] > cutoff]


def _to_boxes(dets):
    from ultralytics.engine.results import Boxes

    if dets:
        data = np.array([[*d[:4], d[4], 0.0] for d in dets], dtype=np.float32)  # cls 0 = person
    else:
        data = np.zeros((0, 6), dtype=np.float32)
    return Boxes(data, IMAGE_SHAPE)


def make_tracker(tracker_yaml: str = "bytetrack.yaml"):
    """Fresh ``BYTETracker`` built from the installed YAML (same file the app uses)."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    from .tracking import load_tracker_settings

    settings = load_tracker_settings(tracker_yaml)
    if settings.get("tracker_type") != "bytetrack":
        raise ValueError(f"Demo expects a ByteTrack config, got {settings.get('tracker_type')!r}")
    return BYTETracker(args=IterableSimpleNamespace(**settings)), settings


@dataclass
class DemoRun:
    scenario: str
    cutoff: float
    ids: list[int | None]  # per 1-based frame; None = no confirmed track output
    raw_scores: list[float | None]
    passed_cutoff: list[bool]
    tracker_steps: int
    unique_ids: list[int] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.scenario} detections, cutoff {self.cutoff:.2f}"


def run_scenario(scenario: str, cutoff: float, tracker_yaml: str = "bytetrack.yaml") -> DemoRun:
    tracker, _ = make_tracker(tracker_yaml)  # fresh state for every run
    tracker.reset_id()  # ID counter is class-level in Ultralytics; make the restart explicit
    ids: list[int | None] = []
    scores: list[float | None] = []
    passed: list[bool] = []
    for frame_no in range(1, NUM_FRAMES + 1):
        raw = raw_detections(scenario, frame_no)
        kept = apply_cutoff(raw, cutoff)
        out = tracker.update(_to_boxes(kept))  # stepped even when `kept` is empty
        ids.append(int(out[0][4]) if len(out) else None)
        scores.append(raw[0][4] if raw else None)
        passed.append(bool(kept))
    unique = sorted({i for i in ids if i is not None})
    return DemoRun(scenario, cutoff, ids, scores, passed, int(tracker.frame_id), unique)


def run_demo(tracker_yaml: str = "bytetrack.yaml") -> tuple[list[DemoRun], dict]:
    _, settings = make_tracker(tracker_yaml)
    runs = [run_scenario(s, c, tracker_yaml) for s in SCENARIOS for c in CUTOFFS]
    return runs, settings


def describe(run: DemoRun) -> str:
    before = {i for i, f in zip(run.ids, range(1, NUM_FRAMES + 1)) if f < GAP_FRAMES[0] and i is not None}
    after = {i for i, f in zip(run.ids, range(1, NUM_FRAMES + 1)) if f > GAP_FRAMES[-1] and i is not None}
    during = [i for i, f in zip(run.ids, range(1, NUM_FRAMES + 1)) if f in GAP_FRAMES]
    covered = sum(i is not None for i in during)
    if not before:
        return "no confirmed ID before the gap"
    if not after:
        return f"ID {sorted(before)} before the gap, no confirmed ID after it"
    if before == after:
        return f"same ID {sorted(before)[0]} before and after the gap; reported in {covered}/{len(GAP_FRAMES)} gap frames"
    return f"ID {sorted(before)} before the gap, new ID {sorted(after)} after it; reported in {covered}/{len(GAP_FRAMES)} gap frames"


def short_outcome(run: DemoRun) -> str:
    """Compact label for the figure (derived from the real IDs, like ``describe``)."""
    first = next((i for i in run.ids if i is not None), None)
    last = next((i for i in reversed(run.ids) if i is not None), None)
    gap_hits = sum(run.ids[f - 1] is not None for f in GAP_FRAMES)
    if first is None:
        return "no ID"
    if last == first:
        return f"ID {first} kept (gap {gap_hits}/{len(GAP_FRAMES)})"
    return f"ID {first} -> new ID {last}"


def format_table(runs: list[DemoRun]) -> str:
    header = "frame            " + " ".join(f"{f:>3d}" for f in range(1, NUM_FRAMES + 1))
    lines = [header]
    for r in runs:
        cells = " ".join(f"{('-' if i is None else str(i)):>3s}" for i in r.ids)
        lines.append(f"{r.scenario:>7s} @ {r.cutoff:.2f}   {cells}")
    gap = " ".join(("  ^" if f in GAP_FRAMES else "   ") for f in range(1, NUM_FRAMES + 1))
    lines.append(f"gap (6-13)       {gap}")
    return "\n".join(lines)


def plot_timeline(runs: list[DemoRun], out_path: str | Path, settings: dict) -> Path:
    """Readable timeline of the real tracker outputs (one row per run)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    palette = ["#2b6cb0", "#c05621", "#2f855a", "#9b2c2c", "#6b46c1", "#b7791f"]
    all_ids = sorted({i for r in runs for i in r.ids if i is not None})
    color_of = {tid: palette[k % len(palette)] for k, tid in enumerate(all_ids)}

    fig, ax = plt.subplots(figsize=(10, 3.9), dpi=150)
    n = len(runs)
    ax.add_patch(Rectangle((GAP_FRAMES[0] - 0.5, -0.6), len(GAP_FRAMES), n + 0.2,
                           facecolor="#edf2f7", edgecolor="none", zorder=0))
    for row, r in enumerate(runs):
        y = n - 1 - row
        for f, (tid, score) in enumerate(zip(r.ids, r.raw_scores), start=1):
            if tid is None:
                ax.text(f, y, "–", ha="center", va="center", fontsize=10, color="#718096")
            else:
                ax.add_patch(Rectangle((f - 0.42, y - 0.32), 0.84, 0.64, facecolor=color_of[tid],
                                       edgecolor="none", alpha=0.5 if score == WEAK_SCORE else 1.0))
                ax.text(f, y, str(tid), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        ax.text(NUM_FRAMES + 0.8, y, short_outcome(r), va="center", fontsize=8.5, color="#2d3748",
                fontweight="bold" if short_outcome(r).startswith(f"ID {r.ids[0]} kept") else "normal")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r.label for r in reversed(runs)], fontsize=8.5)
    ax.set_xticks(range(1, NUM_FRAMES + 1))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(0.4, NUM_FRAMES + 0.6)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("frame (gap = frames 6–13: score 0.18 in 'weak', no box in 'missing')", fontsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.suptitle("Synthetic test: does ByteTrack keep the ID through a short gap?", x=0.01, y=0.97,
                 ha="left", fontsize=11, fontweight="bold")
    ax.set_title(
        "SYNTHETIC boxes fed to the installed ByteTrack - not match footage. Number = ID returned by the tracker; "
        "– = no confirmed track;\nlighter cell = ID kept on a low-score (0.18) box via ByteTrack's second association.",
        fontsize=7.5, loc="left", color="#4a5568",
    )
    fig.text(0.01, 0.01,
             f"ByteTrack settings: track_high_thresh={settings.get('track_high_thresh')}, "
             f"track_low_thresh={settings.get('track_low_thresh')}, new_track_thresh={settings.get('new_track_thresh')}, "
             f"track_buffer={settings.get('track_buffer')}, match_thresh={settings.get('match_thresh')}. "
             f"Box {BOX_W}x{BOX_H}px, still for {STATIONARY_FRAMES} frames, then {SPEED_PX:.0f}px/frame.",
             fontsize=6.5, color="#4a5568")
    fig.subplots_adjust(left=0.2, right=0.8, top=0.8, bottom=0.22)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_results(runs: list[DemoRun], settings: dict, out_dir: str | Path) -> Path:
    import ultralytics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "synthetic_bytetrack_demo",
        "ultralytics_version": ultralytics.__version__,
        "tracker_settings": settings,
        "setup": {
            "frames": NUM_FRAMES, "gap_frames_1based": list(GAP_FRAMES), "box_wh": [BOX_W, BOX_H],
            "stationary_frames": STATIONARY_FRAMES, "speed_px_per_frame": SPEED_PX,
            "strong_score": STRONG_SCORE, "weak_score": WEAK_SCORE, "cutoffs": list(CUTOFFS),
            "cutoff_rule": "score > cutoff (mirrors YOLO conf filter), applied before tracking",
        },
        "runs": [{**asdict(r), "summary": describe(r)} for r in runs],
    }
    path = out_dir / "demo_results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
