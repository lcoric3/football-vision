"""Tracker-independent selection of the clip interval and of reviewable events.

Why this exists: if the interval or the events were chosen after looking at
tracker output, the comparison could be biased towards cases that one
tracker happens to handle well. Here candidates come only from *detector*
geometry (YOLO ``predict`` without any tracker): two person boxes that
overlap for a short time are a candidate crossing / partial occlusion.

The output is a list of candidate events with timestamps and an anonymous
description. It says nothing about identity - who is who after an overlap
must be checked by a person (see ``review.py``).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .config import PERSON_CLASS_ID

SCAN_COLUMNS = ["frame_index", "timestamp_s", "x1", "y1", "x2", "y2", "confidence"]


# ---------------------------------------------------------------------------
# 1. Detection-only scan (no tracker state involved)
# ---------------------------------------------------------------------------

def scan_detections(
    video_path: str | Path,
    weights_path: str | Path,
    sample_fps: float = 5.0,
    imgsz: int = 1280,
    conf: float = 0.25,
    device: str = "cpu",
    start_s: float = 0.0,
    duration_s: float | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decode the video sequentially and run ``model.predict`` on every k-th frame.

    Returns ``(detections_df, sampled_frames_df)``. Uses ``predict`` only, so
    no tracker is created or stepped.
    """
    from ultralytics import YOLO  # heavy import, kept local

    from .tracking import predict_detections

    model = YOLO(str(weights_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    step = max(1, int(round(fps / sample_fps)))
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    end_s = start_s + duration_s if duration_s else float("inf")

    det_rows: list[dict] = []
    frame_rows: list[dict] = []
    done = 0
    try:
        while True:
            if not cap.grab():
                break
            frame_index = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t + 1e-6 < start_s:
                continue
            if t >= end_s:
                break
            if frame_index % step != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            t0 = time.perf_counter()
            dets = predict_detections(model, frame, imgsz=imgsz, conf=conf, person_class_id=PERSON_CLASS_ID, device=device)
            frame_rows.append({"frame_index": frame_index, "timestamp_s": round(t, 4),
                               "n_detections": len(dets), "predict_s": round(time.perf_counter() - t0, 4)})
            for d in dets:
                x1, y1, x2, y2 = d.bbox_xyxy
                det_rows.append({"frame_index": frame_index, "timestamp_s": round(t, 4),
                                 "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                                 "confidence": round(d.confidence, 4)})
            done += 1
            if progress is not None:
                progress(done, (total // step) if total else None)
    finally:
        cap.release()
    return pd.DataFrame(det_rows, columns=SCAN_COLUMNS), pd.DataFrame(frame_rows)


# ---------------------------------------------------------------------------
# 2. Overlapping pairs -> short overlap episodes
# ---------------------------------------------------------------------------

def overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection area divided by the smaller box area (1.0 = one box fully covers the other)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def is_probable_duplicate(a, b, min_center_dx_frac: float = 0.2, max_height_ratio: float = 1.6) -> bool:
    """Two boxes that are more likely ONE person detected twice than two people.

    Typical case: an upper-body box nested inside a full-body box with almost
    the same horizontal centre, or two boxes of very different height.
    """
    wa, wb = a[2] - a[0], b[2] - b[0]
    ha, hb = a[3] - a[1], b[3] - b[1]
    if min(ha, hb) <= 0 or min(wa, wb) <= 0:
        return True
    center_dx = abs((a[0] + a[2]) / 2.0 - (b[0] + b[2]) / 2.0)
    if center_dx < min_center_dx_frac * (wa + wb) / 2.0:
        return True
    return max(ha, hb) / min(ha, hb) > max_height_ratio


def overlapping_pairs(dets: pd.DataFrame, min_overlap: float = 0.25) -> pd.DataFrame:
    """Pairs of detections in the same frame whose overlap ratio >= ``min_overlap``.

    Probable duplicate detections of one person are skipped (see
    ``is_probable_duplicate``), so a pair is a candidate for two people.
    """
    rows: list[dict] = []
    for frame_index, group in dets.groupby("frame_index"):
        boxes = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        t = float(group["timestamp_s"].iloc[0])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                r = overlap_ratio(tuple(boxes[i]), tuple(boxes[j]))
                if r >= min_overlap and not is_probable_duplicate(boxes[i], boxes[j]):
                    a, b = boxes[i], boxes[j]
                    if (a[0] + a[2]) > (b[0] + b[2]):  # store left box first
                        a, b = b, a
                    rows.append({
                        "frame_index": int(frame_index), "timestamp_s": t, "overlap": round(r, 3),
                        "ax1": a[0], "ay1": a[1], "ax2": a[2], "ay2": a[3],
                        "bx1": b[0], "by1": b[1], "bx2": b[2], "by2": b[3],
                        "mid_x": (a[0] + a[2] + b[0] + b[2]) / 4.0,
                        "mid_y": (a[3] + b[3]) / 2.0,
                    })
    return pd.DataFrame(rows)


@dataclass
class Episode:
    start_s: float
    end_s: float
    n_samples: int
    max_overlap: float
    mid_x: float
    mid_y: float
    box_h: float
    a_first: tuple[float, float, float, float]
    b_first: tuple[float, float, float, float]
    a_last: tuple[float, float, float, float]
    b_last: tuple[float, float, float, float]
    order_swapped: bool  # left/right order of the two boxes changed (candidate crossing)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _center_x(box) -> float:
    return (box[0] + box[2]) / 2.0


def build_episodes(pairs: pd.DataFrame, max_link_px: float = 80.0, max_gap_s: float = 0.45) -> list[Episode]:
    """Link overlapping pairs over time into short episodes.

    Two consecutive pair observations belong to one episode if their
    midpoints are within ``max_link_px`` and at most ``max_gap_s`` apart.
    The two boxes are carried along by nearest-centre association, which is
    only a geometric heuristic (it can itself swap during a tight overlap).
    """
    if pairs.empty:
        return []
    open_eps: list[dict] = []
    closed: list[dict] = []
    for t, group in pairs.sort_values("timestamp_s").groupby("timestamp_s", sort=True):
        still_open = []
        for ep in open_eps:
            if t - ep["last_t"] > max_gap_s:
                closed.append(ep)
            else:
                still_open.append(ep)
        open_eps = still_open
        for _, p in group.iterrows():
            a = (p.ax1, p.ay1, p.ax2, p.ay2)
            b = (p.bx1, p.by1, p.bx2, p.by2)
            best = None
            best_d = max_link_px
            for ep in open_eps:
                if ep["last_t"] >= t:
                    continue
                d = float(np.hypot(p.mid_x - ep["last_mid"][0], p.mid_y - ep["last_mid"][1]))
                if d <= best_d:
                    best, best_d = ep, d
            if best is None:
                open_eps.append({
                    "start": t, "last_t": t, "n": 1, "max_ov": p.overlap, "mids": [(p.mid_x, p.mid_y)],
                    "hs": [a[3] - a[1], b[3] - b[1]], "a_first": a, "b_first": b, "a_last": a, "b_last": b,
                    "last_mid": (p.mid_x, p.mid_y),
                })
            else:
                pa, pb = best["a_last"], best["b_last"]
                keep = abs(_center_x(a) - _center_x(pa)) + abs(_center_x(b) - _center_x(pb))
                swap = abs(_center_x(b) - _center_x(pa)) + abs(_center_x(a) - _center_x(pb))
                if swap < keep:
                    a, b = b, a
                best.update(last_t=t, n=best["n"] + 1, max_ov=max(best["max_ov"], p.overlap),
                            a_last=a, b_last=b, last_mid=(p.mid_x, p.mid_y))
                best["mids"].append((p.mid_x, p.mid_y))
                best["hs"].extend([a[3] - a[1], b[3] - b[1]])
    closed.extend(open_eps)

    episodes = []
    for ep in closed:
        mids = np.array(ep["mids"], dtype=float)
        sign_first = np.sign(_center_x(ep["a_first"]) - _center_x(ep["b_first"]))
        sign_last = np.sign(_center_x(ep["a_last"]) - _center_x(ep["b_last"]))
        episodes.append(Episode(
            start_s=float(ep["start"]), end_s=float(ep["last_t"]), n_samples=int(ep["n"]),
            max_overlap=float(ep["max_ov"]), mid_x=float(mids[:, 0].mean()), mid_y=float(mids[:, 1].mean()),
            box_h=float(np.median(ep["hs"])),
            a_first=tuple(float(v) for v in ep["a_first"]), b_first=tuple(float(v) for v in ep["b_first"]),
            a_last=tuple(float(v) for v in ep["a_last"]), b_last=tuple(float(v) for v in ep["b_last"]),
            order_swapped=bool(sign_first != 0 and sign_last != 0 and sign_first != sign_last),
        ))
    return sorted(episodes, key=lambda e: e.start_s)


def transient_episodes(episodes: list[Episode], min_samples: int = 2, max_duration_s: float = 6.0) -> list[Episode]:
    """Keep short overlaps; persistent ones (e.g. people standing together by the touchline) are not crossings."""
    return [e for e in episodes if e.n_samples >= min_samples and e.duration_s <= max_duration_s]


# ---------------------------------------------------------------------------
# 3. Interval and event choice
# ---------------------------------------------------------------------------

def best_window(
    episodes: list[Episode],
    video_duration_s: float,
    window_s: float = 25.0,
    step_s: float = 1.0,
    margin_s: float = 1.5,
) -> tuple[float, int]:
    """Start time of the ``window_s`` interval containing the most transient episodes.

    An episode counts only if it fits inside the window with ``margin_s`` of
    context on both sides (so before/after moments exist). Ties are broken by
    the total overlap time, then by the earliest start. Returns
    ``(start_s, episode_count)``.
    """
    best_key, best_start, best_count = None, 0.0, 0
    last_start = max(0.0, video_duration_s - window_s)
    start = 0.0
    while start <= last_start + 1e-9:
        lo, hi = start + margin_s, start + window_s - margin_s
        inside = [e for e in episodes if e.start_s >= lo and e.end_s <= hi]
        key = (len(inside), round(sum(e.duration_s for e in inside), 3))
        if best_key is None or key > best_key:
            best_key, best_start, best_count = key, start, len(inside)
        start += step_s
    return round(best_start, 3), best_count


@dataclass
class ReviewEvent:
    event_id: str
    kind: str  # "crossing_candidate" | "partial_occlusion_candidate"
    t_before_s: float
    t_during_s: float
    t_after_s: float
    overlap_start_s: float
    overlap_end_s: float
    max_overlap: float
    loc_x: float
    loc_y: float
    box_h: float
    target_box_before: tuple[float, float, float, float]
    neighbour_box_before: tuple[float, float, float, float]
    target_box_after_geom: tuple[float, float, float, float]
    neighbour_box_after_geom: tuple[float, float, float, float]
    description: str

    def to_row(self) -> dict:
        row = asdict(self)
        for key in ("target_box_before", "neighbour_box_before", "target_box_after_geom", "neighbour_box_after_geom"):
            row[key] = ";".join(f"{v:.1f}" for v in row[key])
        return row


def _separated(a: Episode, b: Episode, min_separation_s: float) -> bool:
    """Distinct events: far enough apart in time, or in clearly different places in the image."""
    if abs(a.start_s - b.start_s) >= min_separation_s:
        return True
    dist = float(np.hypot(a.mid_x - b.mid_x, a.mid_y - b.mid_y))
    return dist > 4.0 * max(a.box_h, b.box_h)


def select_events(
    episodes: list[Episode],
    window_start_s: float,
    window_s: float,
    max_events: int = 5,
    min_separation_s: float = 2.5,
    context_s: float = 0.8,
) -> list[ReviewEvent]:
    """Pick up to ``max_events`` episodes inside the window, spread in time.

    Ranking uses only detector geometry (overlap strength x duration); it
    never looks at tracker IDs, so no tracker can be favoured by the choice.
    Crossing candidates (left/right order changed) are taken first, then
    partial occlusions, so both kinds are represented if present.
    """
    lo = window_start_s + context_s + 0.1
    hi = window_start_s + window_s - context_s - 0.1
    inside = [e for e in episodes if e.start_s >= lo and e.end_s <= hi]

    def score(e: Episode) -> float:
        return e.max_overlap * (1.0 + e.duration_s)

    crossings = sorted([e for e in inside if e.order_swapped], key=score, reverse=True)
    others = sorted([e for e in inside if not e.order_swapped], key=score, reverse=True)
    chosen: list[Episode] = []
    # alternate kinds so one kind cannot crowd out the other
    queues = [crossings, others]
    qi = 0
    while len(chosen) < max_events and any(queues):
        queue = queues[qi % 2]
        qi += 1
        while queue:
            cand = queue.pop(0)
            if all(_separated(cand, c, min_separation_s) for c in chosen):
                chosen.append(cand)
                break
    chosen.sort(key=lambda e: e.start_s)

    events = []
    for i, e in enumerate(chosen, start=1):
        kind = "crossing_candidate" if e.order_swapped else "partial_occlusion_candidate"
        desc = (
            f"Two detected persons overlap for {e.duration_s:.1f}s (max overlap {e.max_overlap:.2f}) "
            f"near image point ({e.mid_x:.0f}, {e.mid_y:.0f}) px. "
            f"Target = the person marked T at the start of the overlap ({'they swap left/right order' if e.order_swapped else 'one partly hides the other'} by detector geometry)."
        )
        events.append(ReviewEvent(
            event_id=f"E{i}", kind=kind,
            t_before_s=round(max(window_start_s, e.start_s - context_s), 2),
            t_during_s=round((e.start_s + e.end_s) / 2.0, 2),
            t_after_s=round(min(window_start_s + window_s - 0.05, e.end_s + context_s), 2),
            overlap_start_s=round(e.start_s, 2), overlap_end_s=round(e.end_s, 2), max_overlap=round(e.max_overlap, 3),
            loc_x=round(e.mid_x, 1), loc_y=round(e.mid_y, 1), box_h=round(e.box_h, 1),
            target_box_before=e.a_first, neighbour_box_before=e.b_first,
            target_box_after_geom=e.a_last, neighbour_box_after_geom=e.b_last,
            description=desc,
        ))
    return events


def events_to_dataframe(events: list[ReviewEvent]) -> pd.DataFrame:
    return pd.DataFrame([e.to_row() for e in events])


def parse_box(text: str) -> tuple[float, float, float, float]:
    vals = [float(v) for v in str(text).split(";")]
    if len(vals) != 4:
        raise ValueError(f"Expected 4 box values, got {text!r}")
    return (vals[0], vals[1], vals[2], vals[3])
