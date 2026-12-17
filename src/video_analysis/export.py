"""CSV, JSON metapodaci i putanje izlaznih datoteka jedne obrade."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CSV_COLUMNS, CSV_SCHEMA_VERSION, METADATA_SCHEMA_VERSION, RUNS_DIR


def create_run_dir(run_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def output_video_path(run_dir: Path) -> Path:
    return run_dir / "annotated.mp4"


def output_video_web_path(run_dir: Path) -> Path:
    """H.264 kopija `annotated.mp4` za pregled u pregledniku (vidi video_io.transcode_to_browser_mp4)."""
    return run_dir / "annotated_web.mp4"


def output_csv_path(run_dir: Path) -> Path:
    return run_dir / "tracks.csv"


def output_metadata_path(run_dir: Path) -> Path:
    return run_dir / "metadata.json"


def output_frames_csv_path(run_dir: Path) -> Path:
    """Jedan redak po obradjenom kadru (ukljucujuci kadrove bez detekcija)."""
    return run_dir / "frames.csv"


FRAMES_COLUMNS = ["frame_index", "timestamp_s", "n_detections", "n_with_track_id"]


def write_frames_csv(rows: list[dict[str, Any]], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=FRAMES_COLUMNS)
    df.to_csv(path, index=False)
    return df


def rows_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    return df


def write_csv(rows: list[dict[str, Any]], path: Path) -> pd.DataFrame:
    df = rows_to_dataframe(rows)
    df.to_csv(path, index=False)
    return df


@dataclass
class RunMetadata:
    schema_version: str
    run_id: str
    source_video_path: str
    source_width: int
    source_height: int
    fps_nominal: float
    timebase_mode: str  # "decoder_pos_msec" ili "cfr_fallback_pos_msec_unreliable"
    segment_start_s: float
    segment_duration_s: float
    roi: list[int] | None
    roi_polygon: list[list[int]] | None  # vrhovi poligonalnog ROI-ja, ili None ako nije koristen
    roi_tolerance_px: float
    model_name: str
    weights_path: str
    tracker_config: str
    confidence_threshold: float
    imgsz: int  # ulazna rezolucija proslijedjena YOLO modelu
    device: str
    dependency_versions: dict[str, str]
    frames_processed: int
    frames_with_detections: int
    status: str  # "success" | "partial" | "no_detections" | "invalid_video" | "model_unavailable" | "missing_dependency" | "write_error"
    error_message: str | None
    output_video_path: str | None
    output_csv_path: str | None
    output_video_web_path: str | None  # H.264 kopija za pregled u pregledniku; None ako pretvorba nije uspjela/dostupna
    video_web_error: str | None  # razlog ako output_video_web_path nije stvoren (npr. FFmpeg nedostupan)
    # 1.3: polja za kontroliranu usporedbu trackera (compare_tracking.py)
    output_frames_csv_path: str | None = None
    first_frame_index: int | None = None
    last_frame_index: int | None = None
    render_video: bool = True
    tracker_settings: dict[str, Any] | None = None  # efektivni YAML koji je Ultralytics ucitao
    tracker_diagnostics: dict[str, Any] | None = None  # sto je tracker stvarno radio (koraci, ReID znacajke)
    timing: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_metadata_json(metadata: RunMetadata, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata.to_dict(), f, ensure_ascii=False, indent=2)


def build_track_summary(df: pd.DataFrame, include_roi_excluded: bool = False) -> pd.DataFrame:
    """Popis privremenih track ID-ova s vremenom prve/zadnje detekcije i brojem kadrova.

    Prema zadanom izostavlja retke izvan poligonalnog ROI-ja
    (`roi_excluded=True`) - to je pogled za prikaz, izvorni `df` (npr.
    ucitan iz tracks.csv) ostaje netaknut. `include_roi_excluded=True`
    vraca sirovi pregled bez tog filtriranja (npr. za dijagnostiku).

    Napomena: broj redaka ovdje NIJE broj stvarnih igraca (moze ukljucivati
    suce, trenere ili osobe uz teren, te fragmentirane ID-ove).
    """
    if df.empty:
        return pd.DataFrame(columns=["track_id", "first_seen_s", "last_seen_s", "frame_count"])

    if not include_roi_excluded and "roi_excluded" in df.columns:
        df = df[~df["roi_excluded"].fillna(False).astype(bool)]
    if df.empty:
        return pd.DataFrame(columns=["track_id", "first_seen_s", "last_seen_s", "frame_count"])

    grouped = df.groupby("track_id").agg(
        first_seen_s=("timestamp_s", "min"),
        last_seen_s=("timestamp_s", "max"),
        frame_count=("frame_index", "count"),
    ).reset_index()
    return grouped.sort_values("track_id").reset_index(drop=True)
