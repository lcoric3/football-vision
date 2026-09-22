"""YOLO detekcija osoba i ByteTrack praćenje za jednu obradu.

Svaki poziv `load_model()` stvara NOVU instancu Ultralytics modela, dakle
i novo, prazno stanje trackera. Time se stanje trackera nikad ne dijeli
između dviju obrada ili dviju korisničkih sesija (vidi zahtjev u
Football_Vision_Claude_Code_Prompt.md, odjeljak D). Ne koristi
`st.cache_resource` niti bilo koji drugi globalni cache za ovu funkciju.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import PERSON_CLASS_ID, ProcessingConfig


class ModelLoadError(RuntimeError):
    """Model se ne moze preuzeti niti ucitati s lokalne putanje."""


@dataclass(frozen=True)
class Detection:
    track_id: int | None  # None ako tracker (jos) nije dodijelio ID ovoj detekciji
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # u prostoru kadra koji je prosljeden modelu (nakon ROI cropa)


class Tracker(Protocol):
    """Sucelje koje pipeline.py ocekuje - omogucuje ubacivanje lazne (stub) implementacije u testovima."""

    def track(self, frame_bgr: np.ndarray) -> list[Detection]: ...


def _results_to_detections(result) -> list[Detection]:
    """Pretvori jedan Ultralytics `Results` objekt u listu `Detection`.

    Zajednicko za `YoloByteTrackTracker.track()` (persist=True, dodijeljeni
    track ID-ovi) i `predict_detections()` (bez trackera, track_id uvijek None).
    """
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    names = result.names
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    track_ids = boxes.id.cpu().numpy() if boxes.id is not None else [None] * len(xyxy)

    detections: list[Detection] = []
    for i in range(len(xyxy)):
        class_id = int(cls[i])
        tid = track_ids[i]
        detections.append(
            Detection(
                track_id=int(tid) if tid is not None else None,
                class_id=class_id,
                class_name=str(names.get(class_id, str(class_id))),
                confidence=float(conf[i]),
                bbox_xyxy=(float(xyxy[i][0]), float(xyxy[i][1]), float(xyxy[i][2]), float(xyxy[i][3])),
            )
        )
    return detections


def predict_detections(
    model,
    frame_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    person_class_id: int = PERSON_CLASS_ID,
    device: str = "cpu",
):
    """Izoliran `model.predict()` poziv (BEZ trackera/perzistentnog stanja).

    Koristi se iskljucivo za dijagnostiku (usporedba imgsz/modela na
    pojedinacnim kadrovima) - nikad ne smije zamijeniti `YoloByteTrackTracker.
    track()` u glavnom pipelineu jer ne dodjeljuje track ID-ove.
    """
    results = model.predict(
        frame_bgr,
        imgsz=imgsz,
        classes=[person_class_id],
        conf=conf,
        device=device,
        verbose=False,
    )
    return _results_to_detections(results[0])


class YoloByteTrackTracker:
    """Omotac oko Ultralytics YOLO.track() s eksplicitno postavljenim ByteTrack trackerom."""

    def __init__(self, config: ProcessingConfig, weights_path: Path):
        # Uvoz unutar funkcije: ultralytics/torch su teski importi i ne
        # trebaju biti potrebni za dijelove aplikacije koji ne rade detekciju
        # (npr. samo pregled metapodataka videa ili unit testovi).
        from ultralytics import YOLO

        self._config = config
        self._weights_path = weights_path
        self._model = YOLO(str(weights_path))

    @property
    def weights_path(self) -> Path:
        return self._weights_path

    def track(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker=self._config.tracker_config,
            classes=[self._config.person_class_id],
            conf=self._config.confidence_threshold,
            imgsz=self._config.imgsz,
            device=self._config.device,
            verbose=False,
        )
        return _results_to_detections(results[0])


def resolve_weights_path(config: ProcessingConfig, models_dir: Path) -> Path:
    """Odredi koju datoteku tezina koristiti, bez preuzimanja.

    Prioritet: eksplicitna lokalna putanja iz konfiguracije, zatim
    `models_dir/model_name` ako vec postoji lokalno. Ako nista od toga ne
    postoji, vraca `models_dir/model_name` kao ciljnu putanju na koju ce
    Ultralytics pokusati preuzeti sluzbene tezine pri prvom ucitavanju.
    """
    if config.weights_path:
        candidate = Path(config.weights_path)
        if not candidate.exists():
            raise ModelLoadError(
                f"Navedena lokalna putanja do tezina ne postoji: {candidate}"
            )
        return candidate

    local_default = models_dir / config.model_name
    return local_default


def load_model(config: ProcessingConfig, models_dir: Path) -> YoloByteTrackTracker:
    """Ucitaj (i po potrebi preuzmi) sluzbeni YOLO model te vrati svjezu tracker instancu.

    Baca ModelLoadError s jasnom porukom ako preuzimanje/ucitavanje ne uspije
    (npr. nema mreznog pristupa, a lokalna kopija tezina ne postoji).
    """
    weights_path = resolve_weights_path(config, models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        return YoloByteTrackTracker(config, weights_path)
    except Exception as exc:  # ultralytics/torch mogu baciti razne iznimke (mreza, format datoteke, ...)
        raise ModelLoadError(
            "Model se nije mogao ucitati niti preuzeti "
            f"('{config.model_name}'). Provjeri mrezni pristup ili postavi "
            "lokalnu putanju do vec preuzetih tezina (weights_path). "
            f"Izvorna greska: {exc}"
        ) from exc
