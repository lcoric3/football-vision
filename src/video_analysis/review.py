"""Event review: what each run reported around the same occlusion events.

For every event (chosen by ``events.py`` without looking at tracker output)
and every completed run this module writes:

* a row in ``review_sheet.csv`` with IDs at overlap entry and exit, a purely mechanical
  ``auto_hint`` and an empty human verdict (``review_status = pending``);
* a contact sheet image (runs x five source times) for a person to check.

Numeric IDs only mean something inside one run. The tracker output alone
cannot say who is who after an overlap, so outcomes stay ``pending`` until a
person fills them in. ``summarize_review`` then counts only reviewed rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .events import parse_box

OUTCOMES = (
    "same_player_kept_id",
    "same_player_new_id",
    "id_transferred_to_other",
    "no_usable_track",
    "uncertain",
)
PENDING = "pending"
REVIEW_COLUMNS = [
    "event_id", "run", "kind", "t_before_s", "overlap_start_s", "t_during_s",
    "overlap_end_s", "t_after_s", "target_description",
    "target_id_before", "neighbour_id_before", "id_at_target_pos_after", "id_at_neighbour_pos_after",
    "target_id_seen_after", "ids_near_event_after", "auto_hint", "review_status", "outcome", "reviewer_note",
]


# The stored target box comes from the first observed overlap, not the
# earlier context frame. Keep the two columns distinct even for old events.csv.
REVIEW_PANELS = (
    ("t_before_s", "before"),
    ("overlap_start_s", "entry (T)"),
    ("t_during_s", "during"),
    ("overlap_end_s", "exit"),
    ("t_after_s", "after"),
)


def _center(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def nearest_frame(frames: pd.DataFrame, t: float) -> int:
    idx = (frames["timestamp_s"] - t).abs().idxmin()
    return int(frames.loc[idx, "frame_index"])


def _rows_at(tracks: pd.DataFrame, frame_index: int) -> pd.DataFrame:
    df = tracks[(tracks["frame_index"] == frame_index) & tracks["track_id"].notna()]
    if "roi_excluded" in df.columns:
        df = df[~df["roi_excluded"].fillna(False).astype(bool)]
    return df


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def best_iou_id(rows: pd.DataFrame, box, min_iou: float = 0.5, exclude: set | None = None) -> int | None:
    """Track ID whose box overlaps ``box`` best (IoU >= ``min_iou``) - used where the
    detector box of the target is known for exactly this frame."""
    best, best_iou = None, min_iou
    for _, r in rows.iterrows():
        tid = int(r["track_id"])
        if exclude and tid in exclude:
            continue
        v = _iou((r["x1"], r["y1"], r["x2"], r["y2"]), box)
        if v >= best_iou:
            best, best_iou = tid, v
    return best


def nearest_id(rows: pd.DataFrame, box, max_dist: float, exclude: set | None = None) -> int | None:
    """Track ID whose box centre is closest to ``box`` centre (within ``max_dist`` px)."""
    if rows.empty:
        return None
    cx, cy = _center(box)
    best, best_d = None, max_dist
    for _, r in rows.iterrows():
        tid = int(r["track_id"])
        if exclude and tid in exclude:
            continue
        d = float(np.hypot((r["x1"] + r["x2"]) / 2.0 - cx, (r["y1"] + r["y2"]) / 2.0 - cy))
        if d <= best_d:
            best, best_d = tid, d
    return best


def ids_near(rows: pd.DataFrame, x: float, y: float, radius: float) -> list[int]:
    if rows.empty:
        return []
    cx = (rows["x1"] + rows["x2"]) / 2.0
    cy = (rows["y1"] + rows["y2"]) / 2.0
    mask = np.hypot(cx - x, cy - y) <= radius
    return sorted(int(v) for v in rows.loc[mask, "track_id"].unique())


def auto_hint(target_before, neighbour_before, at_target_after, at_neighbour_after, seen_after) -> str:
    """Mechanical description of the tracker output - NOT an identity verdict."""
    if target_before is None:
        return "no ID on the target's box when the overlap starts"
    if not seen_after:
        return "target's ID absent after the overlap (lost or replaced - check who carries the new ID)"
    if at_target_after == target_before:
        return "target's ID leaves the overlap on the geometric target box and is still present later (verify it is the same person)"
    if at_neighbour_after == target_before and neighbour_before is not None and at_target_after == neighbour_before:
        return "the two IDs exchanged positions (possible swap - verify)"
    if at_neighbour_after == target_before:
        return "target's ID now at the neighbour's position (possible transfer - verify)"
    return "target's ID still present but away from the expected position (verify)"


def build_review_rows(events_df: pd.DataFrame, run_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    """One row per (event, run). ``run_tables`` maps run label -> (tracks_df, frames_df).

    IDs entering/leaving the overlap are looked up by IoU against the
    detector boxes of the frames where the overlap starts/ends (the only
    frames whose target box is known). Whether the target's ID is still in
    the picture is checked at ``t_after_s``. All of this is tracker output,
    not an identity verdict.
    """
    rows = []
    for _, ev in events_df.iterrows():
        tb, nb = parse_box(ev["target_box_before"]), parse_box(ev["neighbour_box_before"])
        ta, na = parse_box(ev["target_box_after_geom"]), parse_box(ev["neighbour_box_after_geom"])
        radius = 2.5 * float(ev["box_h"])
        for label, (tracks, frames) in run_tables.items():
            f_in = nearest_frame(frames, float(ev["overlap_start_s"]))
            f_out = nearest_frame(frames, float(ev["overlap_end_s"]))
            f_after = nearest_frame(frames, float(ev["t_after_s"]))
            in_rows, out_rows, after_rows = _rows_at(tracks, f_in), _rows_at(tracks, f_out), _rows_at(tracks, f_after)
            t_id = best_iou_id(in_rows, tb)
            n_id = best_iou_id(in_rows, nb, exclude={t_id} if t_id is not None else None)
            at_t = best_iou_id(out_rows, ta)
            at_n = best_iou_id(out_rows, na, exclude={at_t} if at_t is not None else None)
            seen = t_id is not None and t_id in set(after_rows["track_id"].astype(int))
            rows.append({
                "event_id": ev["event_id"], "run": label, "kind": ev["kind"],
                "t_before_s": ev["t_before_s"], "t_during_s": ev["t_during_s"], "t_after_s": ev["t_after_s"],
                "overlap_start_s": ev["overlap_start_s"], "overlap_end_s": ev["overlap_end_s"],
                "target_description": str(ev["description"]).replace(
                    "marked T before the overlap", "marked T at the start of the overlap"
                ),
                "target_id_before": t_id, "neighbour_id_before": n_id,
                "id_at_target_pos_after": at_t, "id_at_neighbour_pos_after": at_n,
                "target_id_seen_after": bool(seen),
                "ids_near_event_after": " ".join(map(str, ids_near(after_rows, float(ev["loc_x"]), float(ev["loc_y"]), radius))),
                "auto_hint": auto_hint(t_id, n_id, at_t, at_n, seen),
                "review_status": PENDING, "outcome": PENDING, "reviewer_note": "",
            })
    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)


def summarize_review(review_df: pd.DataFrame) -> dict:
    """Counts per run over REVIEWED rows only, plus pending/invalid counts kept visible.

    Like-for-like: the shared denominator only includes events reviewed in
    every run that appears in the sheet.
    """
    df = review_df.copy()
    df["outcome"] = df["outcome"].fillna(PENDING).astype(str).str.strip()
    df["review_status"] = df["review_status"].fillna(PENDING).astype(str).str.strip()
    reviewed_mask = (df["review_status"] == "reviewed") & df["outcome"].isin(OUTCOMES)
    invalid = df[(df["review_status"] == "reviewed") & ~df["outcome"].isin(OUTCOMES)]
    runs = sorted(df["run"].unique())
    per_event = df[reviewed_mask].groupby("event_id")["run"].nunique()
    common_events = sorted(per_event[per_event == len(runs)].index) if runs else []
    out = {"runs": {}, "events_reviewed_in_all_runs": common_events, "invalid_rows": invalid[["event_id", "run", "outcome"]].to_dict("records")}
    for run in runs:
        r = df[df["run"] == run]
        rr = r[reviewed_mask.loc[r.index]]
        common = rr[rr["event_id"].isin(common_events)]
        out["runs"][run] = {
            "events_total": int(len(r)),
            "reviewed": int(len(rr)),
            "pending": int((~reviewed_mask.loc[r.index]).sum()),
            "outcomes_all_reviewed": {o: int((rr["outcome"] == o).sum()) for o in OUTCOMES},
            "outcomes_common_events": {o: int((common["outcome"] == o).sum()) for o in OUTCOMES},
            "common_denominator": int(len(common)),
        }
    return out


def format_review_summary(summary: dict) -> str:
    lines = [f"Events reviewed in every run (like-for-like): {summary['events_reviewed_in_all_runs'] or 'none yet'}"]
    for run, s in summary["runs"].items():
        kept = s["outcomes_common_events"]["same_player_kept_id"]
        lines.append(
            f"Run {run}: reviewed {s['reviewed']}/{s['events_total']} (pending {s['pending']}); "
            f"kept ID on common events: {kept}/{s['common_denominator']}; "
            + ", ".join(f"{k}={v}" for k, v in s["outcomes_all_reviewed"].items())
        )
    if summary["invalid_rows"]:
        lines.append(f"Rows marked reviewed with an unknown outcome (ignored): {summary['invalid_rows']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Images (local only - they contain match footage)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    w: int
    h: int


def crop_around(cx: float, cy: float, box_h: float, frame_w: int, frame_h: int, min_w: int = 420) -> Crop:
    w = int(max(min_w, 9 * box_h))
    h = int(w * 0.62)
    x = int(min(max(0, cx - w / 2), max(0, frame_w - w)))
    y = int(min(max(0, cy - h / 2), max(0, frame_h - h)))
    return Crop(x, y, min(w, frame_w), min(h, frame_h))


def _color(tid: int) -> tuple[int, int, int]:
    from .visualization import color_for_track

    return color_for_track(int(tid))


def draw_ids_on_crop(frame: np.ndarray, rows: pd.DataFrame, crop: Crop, scale: float,
                     marker_box=None, marker_text: str = "T") -> np.ndarray:
    img = frame[crop.y:crop.y + crop.h, crop.x:crop.x + crop.w].copy()
    img = cv2.resize(img, (int(crop.w * scale), int(crop.h * scale)), interpolation=cv2.INTER_CUBIC)
    for _, r in rows.iterrows():
        x1, y1 = (r["x1"] - crop.x) * scale, (r["y1"] - crop.y) * scale
        x2, y2 = (r["x2"] - crop.x) * scale, (r["y2"] - crop.y) * scale
        if x2 < 0 or y2 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
            continue
        color = _color(r["track_id"])
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = str(int(r["track_id"]))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(th + 4, int(y1) - 4)
        cv2.rectangle(img, (int(x1), ty - th - 4), (int(x1) + tw + 6, ty + 2), color, -1)
        cv2.putText(img, label, (int(x1) + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    if marker_box is not None:
        mx = int(((marker_box[0] + marker_box[2]) / 2 - crop.x) * scale)
        my = int((marker_box[3] - crop.y) * scale) + 6
        pts = np.array([[mx, my], [mx - 9, my + 16], [mx + 9, my + 16]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (255, 255, 255))
        cv2.putText(img, marker_text, (mx - 6, my + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _label_bar(text: str, width: int, height: int = 30, bg=(32, 32, 32)) -> np.ndarray:
    bar = np.full((height, width, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (8, int(height * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return bar


def collect_frames(video_path: str | Path, frame_indices: set[int], start_s: float, duration_s: float) -> dict[int, np.ndarray]:
    """Decode the interval once and keep only the requested frames (same decoder path as the pipeline)."""
    from . import video_io

    wanted: dict[int, np.ndarray] = {}
    for sf in video_io.iter_segment_frames(video_path, start_s, duration_s):
        if sf.frame_index in frame_indices:
            wanted[sf.frame_index] = sf.frame_bgr
        if len(wanted) == len(frame_indices):
            break
    return wanted


def write_contact_sheets(video_path, events_df: pd.DataFrame, run_tables: dict, start_s: float, duration_s: float,
                         out_dir: Path, run_titles: dict[str, str]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    any_frames = next(iter(run_tables.values()))[1]
    needed: dict[tuple[str, str], int] = {}
    for _, ev in events_df.iterrows():
        for col, _ in REVIEW_PANELS:
            needed[(ev["event_id"], col)] = nearest_frame(any_frames, float(ev[col]))
    frames = collect_frames(video_path, set(needed.values()), start_s, duration_s)
    missing = set(needed.values()) - frames.keys()
    if missing:
        raise ValueError(f"Missing source frames for review: {sorted(missing)}")
    paths = []
    for _, ev in events_df.iterrows():
        sample = next(iter(frames.values()))
        crop = crop_around(float(ev["loc_x"]), float(ev["loc_y"]), float(ev["box_h"]), sample.shape[1], sample.shape[0])
        scale = 520.0 / crop.w
        rows_img = []
        for label, (tracks, _) in run_tables.items():
            cells = []
            for col, name in REVIEW_PANELS:
                fi = needed[(ev["event_id"], col)]
                marker = parse_box(ev["target_box_before"]) if col == "overlap_start_s" else None
                cell = draw_ids_on_crop(frames[fi], _rows_at(tracks, fi), crop, scale, marker_box=marker)
                t = float(any_frames.loc[any_frames["frame_index"] == fi, "timestamp_s"].iloc[0])
                cells.append(np.vstack([_label_bar(f"{name}: t={t:.2f}s  frame {fi}", cell.shape[1]), cell]))
                cells.append(np.full((cells[-1].shape[0], 6, 3), 255, np.uint8))
            row = np.hstack(cells[:-1])
            rows_img.append(np.vstack([_label_bar(run_titles.get(label, label), row.shape[1], 30, (70, 50, 20)), row]))
            rows_img.append(np.full((6, row.shape[1], 3), 255, np.uint8))
        sheet = np.vstack(rows_img[:-1])
        header = _label_bar(f"{ev['event_id']} ({ev['kind']}): overlap {ev['overlap_start_s']}-{ev['overlap_end_s']}s. "
                            f"T = target at entry. Compare IDs only within one row.", sheet.shape[1], 34, (0, 0, 0))
        sheet = np.vstack([header, sheet])
        path = out_dir / f"{ev['event_id']}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"Could not write review image: {path}")
        paths.append(path)
    return paths


def write_side_by_side_video(video_path, run_a: tuple[str, pd.DataFrame], run_b: tuple[str, pd.DataFrame],
                             frames_df: pd.DataFrame, start_s: float, duration_s: float, crop: Crop,
                             out_path: Path, scale: float = 1.0) -> dict:
    """Muted, synchronised A|B video of the same decoded frames, cropped around the action.

    Both panels are drawn on the very same decoded frame, so alignment is
    by construction; the function still verifies the result after encoding.
    """
    from . import video_io

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".mp4v.mp4")
    (title_a, tracks_a), (title_b, tracks_b) = run_a, run_b
    ga = {k: g for k, g in tracks_a.groupby("frame_index")}
    gb = {k: g for k, g in tracks_b.groupby("frame_index")}
    allowed = set(int(v) for v in frames_df["frame_index"])
    empty = tracks_a.iloc[0:0]
    writer = None
    n = 0
    fps = 25.0
    try:
        for sf in video_io.iter_segment_frames(video_path, start_s, duration_s):
            if sf.frame_index not in allowed:
                continue
            pa = draw_ids_on_crop(sf.frame_bgr, _filter(ga.get(sf.frame_index, empty)), crop, scale)
            pb = draw_ids_on_crop(sf.frame_bgr, _filter(gb.get(sf.frame_index, empty)), crop, scale)
            w = pa.shape[1]
            left = np.vstack([_label_bar(title_a, w, 34, (70, 50, 20)), pa])
            right = np.vstack([_label_bar(title_b, w, 34, (20, 60, 70)), pb])
            panel = np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right])
            panel = np.vstack([panel, _label_bar(f"source t = {sf.timestamp_s:7.2f} s   frame {sf.frame_index}   (same decoded frame in both panels)", panel.shape[1], 30)])
            if panel.shape[1] % 2:
                panel = panel[:, :-1]
            if panel.shape[0] % 2:
                panel = panel[:-1]
            if writer is None:
                writer = video_io.SegmentVideoWriter(tmp, panel.shape[1], panel.shape[0], fps)
            writer.write(panel)
            n += 1
    finally:
        if writer is not None:
            writer.release()
    video_io.transcode_to_browser_mp4(tmp, out_path)
    tmp.unlink(missing_ok=True)
    return verify_video(out_path, expected_frames=n, fps=fps)


def _filter(rows: pd.DataFrame) -> pd.DataFrame:
    if "roi_excluded" in rows.columns:
        rows = rows[~rows["roi_excluded"].fillna(False).astype(bool)]
    return rows[rows["track_id"].notna()]


def verify_video(path: Path, expected_frames: int, fps: float) -> dict:
    """Decode the whole file and report frame count/duration (presence alone is not proof)."""
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    size = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = frame.shape[1], frame.shape[0]
            decoded += 1
        codec = int(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()
    codec_str = "".join(chr((codec >> 8 * i) & 0xFF) for i in range(4)) if codec else "?"
    return {"path": str(path), "frames_written": expected_frames, "frames_decoded": decoded,
            "duration_s": round(decoded / fps, 2), "size": size, "codec": codec_str,
            "ok": decoded == expected_frames and decoded > 0}
