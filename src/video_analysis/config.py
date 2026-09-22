"""Provjerene postavke obrade za Football Vision.

Sve vrijednosti koje ograničavaju obradu (trajanje, veličina uploada,
model, tracker) drže se na jednom mjestu kako bi UI i pipeline uvijek
koristili iste brojke.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Ultralytics službeni pretrained model s klasom "person" (COCO).
# Nano varijanta radi na CPU-u bez posebnog hardvera.
# https://docs.ultralytics.com/models/yolo11/
DEFAULT_MODEL_NAME = "yolo11n.pt"

# COCO klasa "person" ima indeks 0. Filtriramo detekcije na tu klasu
# da izbjegnemo lopte, dresove na klupi i sl. koje model ne detektira
# kao zasebnu klasu, ali za jasnoću eksplicitno zadržavamo samo osobe.
PERSON_CLASS_ID = 0

# Tracker je eksplicitno ByteTrack (ne oslanjamo se na promjenjivi
# zadani izbor Ultralytics biblioteke).
# https://docs.ultralytics.com/modes/track/#tracker-selection
TRACKER_CONFIG_NAME = "bytetrack.yaml"

DEFAULT_SEGMENT_SECONDS = 60
MAX_SEGMENT_SECONDS = 180
MAX_UPLOAD_MB = 200

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
RUNS_DIR = DATA_DIR / "video_runs"
MODELS_DIR = DATA_DIR / "models"

CSV_SCHEMA_VERSION = "1.0"
METADATA_SCHEMA_VERSION = "1.1"  # 1.1: dodan output_video_web_path/video_web_error (H.264 pregled)

CSV_COLUMNS = [
    "run_id",
    "segment_id",
    "frame_index",
    "timestamp_s",
    "track_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "foot_x_px",
    "foot_y_px",
    "observed",
]


@dataclass(frozen=True)
class ProcessingConfig:
    """Postavke jedne obrade. Nepromjenjivo (frozen) da se ne mijenja usred obrade."""

    model_name: str = DEFAULT_MODEL_NAME
    tracker_config: str = TRACKER_CONFIG_NAME
    confidence_threshold: float = 0.25
    device: str = "cpu"  # "cpu" ili "0" (prvi CUDA uređaj), postavlja UI prema dostupnosti
    person_class_id: int = PERSON_CLASS_ID
    segment_start_s: float = 0.0
    segment_duration_s: float = DEFAULT_SEGMENT_SECONDS
    roi: tuple[int, int, int, int] | None = None  # (x, y, w, h) u pikselima izvorne rezolucije
    trail_length: int = 20  # broj proslih tocaka u kratkom tragu na videu
    weights_path: str | None = None  # eksplicitna lokalna putanja do tezina, ako preuzimanje ne uspije


def ensure_data_dirs() -> None:
    """Stvori lokalne mape za snimke, rezultate i tezine ako ne postoje."""
    for directory in (VIDEOS_DIR, RUNS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
