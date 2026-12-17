"""Dijagnostika detekcije: usporedi YOLO predict() na pojedinacnim kadrovima
za razlicite imgsz vrijednosti, BEZ diranja stanja aktivnog trackera obrade.

Koristi se za potvrdu uzroka kad ID-ovi/detekcije nestaju u dijelu isjecka
(npr. rupa u tracks.csv) - je li problem u detekciji (nema sirovih boxeva),
tracking povezivanju, ili naknadnom filtriranju/izvozu. Poziva iskljucivo
`model.predict()`, nikad `model.track()` - dijagnosticki pozivi ne smiju
promijeniti stanje aktivnog trackera obrade cije rezultate provjeravamo.
Razlog: `model.track()` dijeli stanje trackera unutar instance modela, pa bi
dodatni pozivi umetnuli lazne kadrove u tijek pracenja i promijenili ID-ove.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from .config import MODELS_DIR, PERSON_CLASS_ID, RUNS_DIR
from .tracking import predict_detections
from .video_io import VideoOpenError


@dataclass(frozen=True)
class FrameDiagnostic:
    timestamp_s: float
    imgsz: int
    n_detections: int
    confidences: list[float]
    elapsed_s: float
    image_path: str


def _grab_frame(video_path: Path, at_s: float):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"Video se ne moze otvoriti: {video_path}")
        if at_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000.0)
        ok, frame = cap.read()
        if not ok:
            raise VideoOpenError(f"Kadar na {at_s:.2f}s se ne moze dekodirati: {video_path}")
        return frame
    finally:
        cap.release()


def find_run_for_video(video_path: Path, runs_dir: Path = RUNS_DIR) -> list[Path]:
    """Nadji mape obrada ciji `metadata.json` referencira upravo ovaj izvorni video.

    Vraca listu kandidata (moze biti prazna ili s vise od jedne obrade iste
    snimke) - pozivatelj (CLI/korisnik) mora eksplicitno odabrati run_id ako
    ih ima vise; ne pogadja koju obradu korisnik misli.
    """
    matches: list[Path] = []
    if not runs_dir.exists():
        return matches
    target = str(Path(video_path).resolve())
    for run_dir in sorted(runs_dir.iterdir()):
        meta_path = run_dir / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        source = meta.get("source_video_path")
        if source and str(Path(source).resolve()) == target:
            matches.append(run_dir)
    return matches


def sample_predict(
    video_path: str | Path,
    weights_path: str | Path,
    timestamps_s: list[float],
    imgsz_variants: list[int],
    conf: float = 0.25,
    person_class_id: int = PERSON_CLASS_ID,
    device: str = "cpu",
    output_dir: str | Path | None = None,
) -> list[FrameDiagnostic]:
    """Za svaku (timestamp, imgsz) kombinaciju: dohvati kadar, pokreni izoliran
    `model.predict()`, spremi anotiranu sliku, i vrati sazetak.

    `weights_path` ucitava SVOJU vlastitu `YOLO` instancu (ne dijeli je s
    aktivnim trackerom obrade) - vidi napomenu u tracking.predict_detections.
    """
    from ultralytics import YOLO  # uvoz unutar funkcije - vidi napomenu u tracking.py

    video_path = Path(video_path)
    out_dir = Path(output_dir) if output_dir else video_path.parent / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    results: list[FrameDiagnostic] = []

    for t in timestamps_s:
        frame = _grab_frame(video_path, t)
        for imgsz in imgsz_variants:
            t0 = time.perf_counter()
            detections = predict_detections(
                model, frame, imgsz=imgsz, conf=conf, person_class_id=person_class_id, device=device
            )
            elapsed = time.perf_counter() - t0

            annotated = frame.copy()
            for det in detections:
                x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated, f"{det.confidence:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
                )
            image_path = out_dir / f"t{t:05.1f}s_imgsz{imgsz}.jpg"
            cv2.imwrite(str(image_path), annotated)

            results.append(
                FrameDiagnostic(
                    timestamp_s=t,
                    imgsz=imgsz,
                    n_detections=len(detections),
                    confidences=[round(d.confidence, 3) for d in detections],
                    elapsed_s=round(elapsed, 4),
                    image_path=str(image_path),
                )
            )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="run_id mape u data/video_runs/ ciju snimku dijagnosticiramo")
    parser.add_argument("--times", default="8,15,25,35,45,55", help="sekunde odvojene zarezom")
    parser.add_argument("--imgsz", default="640,1280", help="imgsz vrijednosti odvojene zarezom")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--weights", default=str(MODELS_DIR / "yolo11n.pt"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_dir = RUNS_DIR / args.run_id
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        raise SystemExit(f"metadata.json ne postoji za run_id={args.run_id}: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    video_path = Path(meta["source_video_path"])
    if not video_path.exists():
        raise SystemExit(f"Izvorni video vise ne postoji: {video_path}")

    timestamps = [float(x) for x in args.times.split(",")]
    imgsz_variants = [int(x) for x in args.imgsz.split(",")]
    out_dir = run_dir / "diagnostics"

    results = sample_predict(
        video_path, args.weights, timestamps, imgsz_variants, conf=args.conf, output_dir=out_dir
    )
    for r in results:
        print(f"t={r.timestamp_s}s imgsz={r.imgsz} n_det={r.n_detections} confs={r.confidences} time={r.elapsed_s}s")
    print(f"\nSazetak i slike spremljeni u: {out_dir}")


if __name__ == "__main__":
    main()
