"""YOLO detekcija osoba i ByteTrack praćenje za jednu obradu.

Svaki poziv `load_model()` stvara NOVU instancu Ultralytics modela, dakle
i novo, prazno stanje trackera. Time se stanje trackera nikad ne dijeli
između dviju obrada ili dviju korisničkih sesija: Ultralytics tracker pamti
tragove unutar instance modela, pa bi dijeljeni model prenio ID-ove i
Kalmanova stanja iz jedne snimke u drugu. Ne koristi
`st.cache_resource` niti bilo koji drugi globalni cache za ovu funkciju.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import PERSON_CLASS_ID, PROJECT_ROOT, ProcessingConfig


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
    """Omotac oko Ultralytics YOLO.track() s eksplicitno postavljenim trackerom.

    Ime je povijesno (zadani tracker je ByteTrack); `config.tracker_config`
    moze biti i `botsort.yaml` ili lokalna YAML datoteka projekta (vidi
    `resolve_tracker_config`). Nakon svakog kadra biljezi dijagnostiku
    stvarnog trackera (broj koraka, je li ReID stvarno dobio znacajke) da se
    ne oslanjamo samo na ono sto pise u YAML-u.
    """

    def __init__(self, config: ProcessingConfig, weights_path: Path):
        # Uvoz unutar funkcije: ultralytics/torch su teski importi i ne
        # trebaju biti potrebni za dijelove aplikacije koji ne rade detekciju
        # (npr. samo pregled metapodataka videa ili unit testovi).
        from ultralytics import YOLO

        self._config = config
        self._weights_path = weights_path
        self._tracker_yaml = resolve_tracker_config(config.tracker_config)
        self._model = YOLO(str(weights_path))
        self._frames = 0
        self._frames_with_reid_features = 0
        self._tracks_with_reid_features = 0

    @property
    def weights_path(self) -> Path:
        return self._weights_path

    @property
    def tracker_yaml(self) -> Path:
        return self._tracker_yaml

    def track(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker=str(self._tracker_yaml),
            classes=[self._config.person_class_id],
            conf=self._config.confidence_threshold,
            imgsz=self._config.imgsz,
            device=self._config.device,
            verbose=False,
        )
        self._frames += 1
        self._observe_reid()
        return _results_to_detections(results[0])

    def _active_tracker(self):
        predictor = getattr(self._model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        return trackers[0] if trackers else None

    def _observe_reid(self) -> None:
        tracker = self._active_tracker()
        if tracker is None:
            return
        with_feats = [t for t in getattr(tracker, "tracked_stracks", []) if getattr(t, "smooth_feat", None) is not None]
        if with_feats:
            self._frames_with_reid_features += 1
            self._tracks_with_reid_features = max(self._tracks_with_reid_features, len(with_feats))

    def diagnostics(self) -> dict:
        """Sto je tracker STVARNO radio (ne samo sto pise u konfiguraciji)."""
        tracker = self._active_tracker()
        args = getattr(tracker, "args", None)
        return {
            "tracker_class": type(tracker).__name__ if tracker is not None else None,
            "tracker_yaml": str(self._tracker_yaml),
            "frames_passed_to_track": self._frames,
            # broj poziva tracker.update(); mora biti jednak broju kadrova (i praznih)
            "tracker_frame_id": int(getattr(tracker, "frame_id", -1)) if tracker is not None else None,
            "with_reid_runtime": bool(getattr(args, "with_reid", False)) if args is not None else None,
            "reid_model_runtime": str(getattr(args, "model", "")) if args is not None else None,
            "reid_encoder_present": getattr(tracker, "encoder", None) is not None if tracker is not None else False,
            "frames_with_reid_features": self._frames_with_reid_features,
            "max_tracks_with_reid_features": self._tracks_with_reid_features,
        }


def resolve_tracker_config(name_or_path: str) -> Path:
    """Pronadji YAML trackera: lokalna datoteka projekta ili ugradjena Ultralytics konfiguracija.

    Redoslijed: postojeca putanja (apsolutna ili relativna na korijen
    projekta), zatim ugradjena datoteka iz `ultralytics/cfg/trackers/`.
    """
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate.resolve()
    project_candidate = PROJECT_ROOT / name_or_path
    if project_candidate.is_file():
        return project_candidate.resolve()
    import ultralytics

    builtin = Path(ultralytics.__file__).parent / "cfg" / "trackers" / name_or_path
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(f"Tracker YAML nije pronadjen: {name_or_path}")


def load_tracker_settings(name_or_path: str) -> dict:
    """Efektivne postavke trackera kakve ce Ultralytics ucitati (za metadata/usporedbu)."""
    import yaml

    path = resolve_tracker_config(name_or_path)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return dict(data)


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
