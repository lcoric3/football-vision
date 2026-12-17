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
# Mora odgovarati `[server] maxUploadSize` u .streamlit/config.toml (Streamlit
# odbija vece datoteke prije nego sto ih nas kod uopce vidi).
MAX_UPLOAD_MB = 1024

# Zadana ulazna rezolucija za YOLO (imgsz). Ultralytics zadano koristi 640
# kad se ne postavi eksplicitno - za široke/panoramske kadrove (npr.
# 3840px) to smanjuje sliku ~6x i gubi vecinu udaljenih igraca. 1280 je
# evidencijski odabran nakon dijagnostike na stvarnoj snimci (vidi
# src/video_analysis/diagnostics.py i docs/video_analysis.md) - nije
# proizvoljna promjena.
DEFAULT_IMGSZ = 1280

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = DATA_DIR / "videos"
RUNS_DIR = DATA_DIR / "video_runs"
MODELS_DIR = DATA_DIR / "models"
UPLOADS_DIR = VIDEOS_DIR / "uploads"
APPLICATION_DIR = DATA_DIR / "application"  # privatni materijali (ne idu u Git)

CSV_SCHEMA_VERSION = "1.1"  # 1.1: dodan roi_excluded (poligonalni ROI filtar, vidljivo evidentiran, ne brise redak)
METADATA_SCHEMA_VERSION = "1.3"  # 1.2: imgsz, roi_polygon, roi_tolerance_px; 1.3: frames.csv, tracker postavke/dijagnostika, timing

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
    "roi_excluded",
]


@dataclass(frozen=True)
class ProcessingConfig:
    """Postavke jedne obrade. Nepromjenjivo (frozen) da se ne mijenja usred obrade."""

    model_name: str = DEFAULT_MODEL_NAME
    tracker_config: str = TRACKER_CONFIG_NAME
    confidence_threshold: float = 0.25
    device: str = "cpu"  # "cpu" ili "0" (prvi CUDA uređaj), postavlja UI prema dostupnosti
    person_class_id: int = PERSON_CLASS_ID
    imgsz: int = DEFAULT_IMGSZ  # ulazna rezolucija za YOLO; vidi napomenu kod DEFAULT_IMGSZ
    segment_start_s: float = 0.0
    segment_duration_s: float = DEFAULT_SEGMENT_SECONDS
    roi: tuple[int, int, int, int] | None = None  # (x, y, w, h) u pikselima izvorne rezolucije - crop PRIJE detekcije
    roi_polygon: tuple[tuple[int, int], ...] | None = None  # vrhovi poligona u pikselima izvorne rezolucije - filtar NAKON detekcije
    roi_tolerance_px: float = 0.0  # dopustena udaljenost izvan poligona (uz liniju terena) prije nego se tocka smatra izvan
    trail_length: int = 20  # broj proslih tocaka u kratkom tragu na videu
    weights_path: str | None = None  # eksplicitna lokalna putanja do tezina, ako preuzimanje ne uspije


def ensure_data_dirs() -> None:
    """Stvori lokalne mape za snimke, rezultate i tezine ako ne postoje."""
    for directory in (VIDEOS_DIR, RUNS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
