"""Iscrtavanje okvira/ID-ova/tragova na videu i graf putanje u koordinatama slike."""

from __future__ import annotations

import colorsys
from collections import deque
from typing import Deque

import cv2
import numpy as np
import pandas as pd

from .tracking import Detection

# Zlatni rez daje vizualno razmaknute boje bez unaprijed definirane palete
# fiksne duljine (broj track ID-ova nije unaprijed poznat).
_GOLDEN_RATIO_CONJUGATE = 0.61803398875


def color_for_track(track_id: int) -> tuple[int, int, int]:
    """Stabilna BGR boja za dani track ID (ista boja za isti ID unutar obrade)."""
    hue = (track_id * _GOLDEN_RATIO_CONJUGATE) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


def foot_point(bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    """Sredina donjeg ruba bounding boxa - priblizna tocka kontakta s tlom."""
    x1, y1, x2, y2 = bbox_xyxy
    return ((x1 + x2) / 2.0, y2)


class TrailStore:
    """Drzi kratke tragove kretanja (zadnjih N tocaka) po track ID-u za JEDNU obradu."""

    def __init__(self, max_len: int):
        self._max_len = max_len
        self._trails: dict[int, Deque[tuple[int, int]]] = {}

    def update(self, track_id: int, foot_xy: tuple[float, float]) -> None:
        trail = self._trails.setdefault(track_id, deque(maxlen=self._max_len))
        trail.append((int(foot_xy[0]), int(foot_xy[1])))

    def get(self, track_id: int) -> list[tuple[int, int]]:
        return list(self._trails.get(track_id, ()))


def draw_detections(frame_bgr: np.ndarray, detections: list[Detection], trails: TrailStore) -> np.ndarray:
    """Nacrtaj okvire, ID-ove i kratke tragove za sve detekcije s dodijeljenim track ID-om.

    Detekcije bez track ID-a (tracker jos nije potvrdio) crtaju se sivo, bez traga.
    """
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
        if det.track_id is None:
            color = (140, 140, 140)
            label = f"person {det.confidence:.2f}"
        else:
            color = color_for_track(det.track_id)
            label = f"ID {det.track_id} ({det.confidence:.2f})"
            trails.update(det.track_id, foot_point(det.bbox_xyxy))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated, label, (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )

        if det.track_id is not None:
            points = trails.get(det.track_id)
            for i in range(1, len(points)):
                cv2.line(annotated, points[i - 1], points[i], color, 2)

    return annotated


def trajectory_with_gaps(track_df: pd.DataFrame, track_id: int, max_frame_step: int = 1) -> pd.DataFrame:
    """Tocke putanje jednog ID-a s NaN retkom na svakoj rupi u opazanjima.

    Matplotlib prekida liniju na NaN vrijednostima, pa se dvije odvojene
    dionice istog ID-a (npr. prije i poslije preklapanja) ne spajaju ravnom
    crtom kao da je igrac stvarno opazen izmedju njih.
    """
    subset = track_df[track_df["track_id"] == track_id].sort_values("frame_index")
    cols = ["frame_index", "foot_x_px", "foot_y_px"]
    if subset.empty:
        return pd.DataFrame(columns=cols)
    pieces = []
    prev = None
    for _, row in subset[cols].iterrows():
        if prev is not None and row["frame_index"] - prev > max_frame_step:
            pieces.append({"frame_index": np.nan, "foot_x_px": np.nan, "foot_y_px": np.nan})
        pieces.append(row.to_dict())
        prev = row["frame_index"]
    return pd.DataFrame(pieces, columns=cols)


def plot_trajectory(track_df: pd.DataFrame, track_id: int):
    """Matplotlib graf putanje jednog track ID-a u koordinatama slike (px).

    `track_df` treba biti VEC FILTRIRAN pogled (bez redaka iskljucenih ROI-jem
    ili rucnom korekcijom). Linija se prekida gdje ID nije opazen (vidi
    `trajectory_with_gaps`). Os x raste udesno, os y raste prema dolje (kao
    slikovne koordinate), sto se postize invertiranjem y-osi na grafu.
    """
    import matplotlib.pyplot as plt

    points = trajectory_with_gaps(track_df, track_id)

    fig, ax = plt.subplots(figsize=(5, 4))
    if points.empty:
        ax.set_title(f"Nema podataka za track ID {track_id}")
        return fig

    ax.plot(points["foot_x_px"], points["foot_y_px"], "-o", markersize=3, linewidth=1)
    segments = int(points["frame_index"].isna().sum()) + 1
    ax.set_xlabel("x (piksel)")
    ax.set_ylabel("y (piksel)")
    ax.set_title(f"Putanja - track ID {track_id} (koordinate slike, dionica: {segments})")
    ax.invert_yaxis()  # y raste prema dolje, kao u slici
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    fig.tight_layout()
    return fig
