"""Ponovno iscrtavanje oznacenog videa IZ VEC SPREMLJENIH detekcija (tracks.csv).

Kad korisnik naknadno oznaci trag kao suca/iskljucenog, ne treba ponovno
pokretati YOLO/ByteTrack - bounding boxevi za svaki kadar vec postoje u
CSV-u. Ova funkcija samo ponovno cita izvorne kadrove i iscrtava (filtrirani)
podskup detekcija preko njih, pa pise ZASEBNU izlaznu datoteku - izvorni
`annotated.mp4` iz prve obrade ostaje netaknut (vidi export.output_video_path).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import video_io, visualization
from .tracking import Detection


class RerenderError(RuntimeError):
    """Ponovno iscrtavanje nije uspjelo (npr. izvorni video nedostupan)."""


def _rows_to_detections(rows: pd.DataFrame) -> list[Detection]:
    detections: list[Detection] = []
    for _, row in rows.iterrows():
        detections.append(
            Detection(
                track_id=int(row["track_id"]),
                class_id=0,
                class_name=str(row.get("class_name", "person")),
                confidence=float(row["confidence"]),
                bbox_xyxy=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
            )
        )
    return detections


def rerender_annotated_video(
    source_path: str | Path,
    tracks_df: pd.DataFrame,
    start_s: float,
    duration_s: float,
    output_path: str | Path,
    trail_length: int = 20,
) -> Path:
    """Iscrtaj `tracks_df` (vec filtriran pogled - samo redci koje treba prikazati)
    preko izvornih kadrova [start_s, start_s+duration_s> i zapisi u `output_path`.

    `tracks_df` mora sadrzavati barem stupce: frame_index, track_id,
    class_name, confidence, x1, y1, x2, y2 (u izvornoj rezoluciji - isto kao
    u tracks.csv). Pozivatelj je odgovoran filtrirati redke koje ne zeli
    vidjeti (npr. iskljucene korekcijom ili roi_excluded) PRIJE poziva.
    """
    output_path = Path(output_path)
    grouped = {frame_index: group for frame_index, group in tracks_df.groupby("frame_index")}
    trails = visualization.TrailStore(max_len=trail_length)
    writer: video_io.SegmentVideoWriter | None = None
    frames_written = 0

    try:
        def on_open(width: int, height: int, fps_nominal: float) -> None:
            nonlocal writer
            writer = video_io.SegmentVideoWriter(output_path, width, height, fps_nominal)

        for source_frame in video_io.iter_segment_frames(source_path, start_s, duration_s, on_open=on_open):
            rows = grouped.get(source_frame.frame_index)
            detections = _rows_to_detections(rows) if rows is not None else []
            annotated = visualization.draw_detections(source_frame.frame_bgr, detections, trails)
            assert writer is not None
            writer.write(annotated)
            frames_written += 1
    finally:
        if writer is not None:
            writer.release()

    if frames_written == 0:
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        raise RerenderError(
            f"Nijedan kadar isjecka [{start_s}s, {start_s + duration_s}s> nije se mogao ponovno "
            f"dekodirati iz izvornog videa: {source_path}"
        )

    return output_path
