"""Citanje videa, metapodaci i rezanje isjecka.

Sve funkcije rade kadar po kadar (bez ucitavanja cijelog videa u RAM) i
oslanjaju se na ono sto dekoder (OpenCV/FFmpeg backend) stvarno prijavi,
umjesto da presutno pretpostave konstantnu frekvenciju kadrova (CFR).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np


class VideoOpenError(RuntimeError):
    """Video se ne moze otvoriti ili dekodirati."""


class TranscodeError(RuntimeError):
    """Nije moguce napraviti H.264 kopiju izlaznog videa za pregled u pregledniku."""


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    fps_nominal: float
    frame_count_nominal: int
    duration_s_nominal: float


@dataclass(frozen=True)
class SourceFrame:
    """Jedan dekodirani kadar sa stvarnim polozajem u izvornom videu."""

    frame_index: int  # izvorni indeks kadra u source videu (0-based, prema dekoderu)
    timestamp_s: float  # vrijeme od pocetka izvornog videa, u sekundama
    frame_bgr: np.ndarray


def get_video_metadata(path: str | Path, _mtime: float | None = None) -> VideoMetadata:
    """Otvori video, procitaj metapodatke i zatvori ga.

    `_mtime` postoji samo da bi pozivatelj mogao razlikovati cache kljuceve
    kad se sadrzaj datoteke promijeni bez promjene imena; sama funkcija ga
    ne koristi.
    """
    path = Path(path)
    if not path.exists():
        raise VideoOpenError(f"Datoteka ne postoji: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoOpenError(
                f"Video se ne moze otvoriti (nepodrzan format ili osteceno pakiranje): {path}"
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise VideoOpenError(f"Video nema valjanu rezoluciju: {path}")

        # Provjeri da se barem prvi kadar stvarno moze dekodirati.
        ok, _ = cap.read()
        if not ok:
            raise VideoOpenError(f"Video se otvara, ali se ni prvi kadar ne moze dekodirati: {path}")

        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        return VideoMetadata(
            path=str(path),
            width=width,
            height=height,
            fps_nominal=fps,
            frame_count_nominal=frame_count,
            duration_s_nominal=duration,
        )
    finally:
        cap.release()


def get_preview_frame(path: str | Path, at_s: float = 0.0) -> np.ndarray:
    """Vrati jedan kadar (BGR) za pregled, npr. za prikaz prvog kadra isjecka."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"Video se ne moze otvoriti: {path}")
        if at_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000.0)
        ok, frame = cap.read()
        if not ok:
            raise VideoOpenError(f"Kadar na {at_s:.2f}s se ne moze dekodirati: {path}")
        return frame
    finally:
        cap.release()


def iter_segment_frames(
    path: str | Path,
    start_s: float,
    duration_s: float,
    on_open: Callable[[int, int, float], None] | None = None,
) -> Iterator[SourceFrame]:
    """Dekodiraj kadrove isjecka [start_s, start_s + duration_s>.

    `on_open` se pozove odmah nakon otvaranja s (width, height, fps_nominal)
    kako bi pozivatelj mogao pripremiti VideoWriter iste rezolucije.

    Ne pretpostavlja CFR: timestamp_s dolazi izravno od dekodera
    (CAP_PROP_POS_MSEC), sto pokriva i CFR i VFR izvore. Napomena za
    kasniju fazu: ova verzija ne provjerava eksplicitno je li
    CAP_PROP_POS_MSEC za dani kontejner/kodek pouzdan (poznati rubni
    slucaj kod pojedinih OpenCV/FFmpeg build-ova) - pipeline.py trenutno
    uvijek belezi timebase_mode="decoder_pos_msec" u metapodacima, bez
    fallback provjere na frame_index/fps.
    """
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"Video se ne moze otvoriti: {path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_nominal = float(cap.get(cv2.CAP_PROP_FPS))
        if on_open is not None:
            on_open(width, height, fps_nominal)

        if start_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

        end_s = start_s + duration_s
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            raw_index = cap.get(cv2.CAP_PROP_POS_FRAMES)
            frame_index = int(round(raw_index)) - 1
            if frame_index < 0:
                frame_index = 0

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp_s = timestamp_ms / 1000.0

            if timestamp_s + 1e-6 < start_s:
                # Seek je mozda pretocio na raniji keyframe; preskoci dok ne
                # stignemo do trazenog pocetka.
                continue
            if timestamp_s >= end_s:
                break

            yield SourceFrame(frame_index=frame_index, timestamp_s=timestamp_s, frame_bgr=frame)
    finally:
        cap.release()


def crop_to_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    """Izrezi ROI (x, y, w, h) iz kadra. Bez ROI-ja vraca frame nepromijenjen."""
    if roi is None:
        return frame
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]


def point_in_polygon_with_tolerance(
    point_xy: tuple[float, float],
    polygon: tuple[tuple[int, int], ...],
    tolerance_px: float = 0.0,
) -> bool:
    """Je li tocka unutar poligona, uz dopustenu udaljenost izvan ruba (tolerance_px).

    Koristi `cv2.pointPolygonTest` koji vraca predznaceno rastojanje do ruba
    poligona (pozitivno = unutra). Tolerancija dopusta da tocke tik uz liniju
    terena (npr. igraci na aut-liniji, golmani na golovoj liniji) ne budu
    pogresno izbaceni zbog piksela nesigurnosti bounding boxa.
    """
    if len(polygon) < 3:
        raise ValueError("Poligon treba barem 3 vrha.")
    contour = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    distance = cv2.pointPolygonTest(contour, (float(point_xy[0]), float(point_xy[1])), True)
    return distance >= -tolerance_px


def draw_polygon_preview(frame_bgr: np.ndarray, polygon: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Nacrtaj obris poligona preko kadra, za pregled prije pokretanja obrade."""
    annotated = frame_bgr.copy()
    if len(polygon) >= 2:
        points = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [points], isClosed=True, color=(0, 255, 255), thickness=3)
    for x, y in polygon:
        cv2.circle(annotated, (int(x), int(y)), 5, (0, 0, 255), -1)
    return annotated


def roi_to_source_bbox(bbox_xyxy: tuple[float, float, float, float], roi: tuple[int, int, int, int] | None) -> tuple[float, float, float, float]:
    """Vrati bbox (x1, y1, x2, y2) iz ROI/crop koordinata u izvorne koordinate kadra.

    Kad se detekcija radi na izrezanom (ROI) dijelu kadra, koordinate koje
    vrati model odnose se na taj izrezani prostor. Za CSV/izvoz moraju biti
    u izvornoj dekodiranoj rezoluciji, pa se ovdje dodaje ROI offset natrag.
    """
    if roi is None:
        return bbox_xyxy
    rx, ry, _, _ = roi
    x1, y1, x2, y2 = bbox_xyxy
    return (x1 + rx, y1 + ry, x2 + rx, y2 + ry)


class VideoWriterError(RuntimeError):
    """Izlazni video se ne moze zapisati."""


class SegmentVideoWriter:
    """Tanki omotac oko cv2.VideoWriter s jasnim greskama i sigurnim zatvaranjem."""

    # mp4v je siroko dostupan bez dodatnih sistemskih kodeka; ne daje
    # najmanju datoteku, ali radi "out of the box" na Windows/Linux/macOS
    # bez instalacije dodatnih codec paketa. Vidi docs/video_analysis.md.
    FOURCC = "mp4v"

    def __init__(self, output_path: str | Path, width: int, height: int, fps: float):
        self.output_path = Path(output_path)
        fourcc = cv2.VideoWriter_fourcc(*self.FOURCC)
        effective_fps = fps if fps and fps > 0 else 25.0
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, effective_fps, (width, height))
        if not self._writer.isOpened():
            raise VideoWriterError(f"Ne mogu otvoriti izlazni video za pisanje: {self.output_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        self._writer.write(frame_bgr)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()

    def __enter__(self) -> "SegmentVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def find_ffmpeg_exe() -> str | None:
    """Pronadji dostupan ffmpeg izvrsni program.

    Prvo pokusa sistemski PATH (npr. instaliran preko winget/apt/brew), a
    zatim staticki ffmpeg binarni program iz paketa `imageio-ffmpeg` ako je
    instaliran u aktivnom okruzenju - ne treba sistemsku instalaciju.
    """
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def transcode_to_browser_mp4(input_path: str | Path, output_path: str | Path) -> Path:
    """Napravi H.264/yuv420p/+faststart MP4 kopiju za pregled u HTML5 <video>.

    `SegmentVideoWriter` zapisuje `mp4v` (MPEG-4 Part 2, OpenCV/FFmpeg
    fourcc "FMP4") jer taj kodek radi bez dodatnih sistemskih paketa na
    svim platformama - ali ga vecina preglednika ne zna dekodirati u
    HTML5 <video> elementu (koji `st.video()` koristi), pa se datoteka
    "ne ucitava" iako je ispravno i potpuno zapisana. Ova funkcija pravi
    ZASEBNU kompatibilnu kopiju; izvorni `input_path` ostaje netaknut.

    Diže `TranscodeError` ako ffmpeg nije dostupan, ako proces zavrsi s
    negativnim statusom ili ako se izlazna datoteka ne moze potom
    dekodirati (samo prisutnost datoteke nije dovoljan dokaz uspjeha).
    """
    ffmpeg_exe = find_ffmpeg_exe()
    if ffmpeg_exe is None:
        raise TranscodeError(
            "FFmpeg nije pronadjen ni u sistemskom PATH-u ni kao paket "
            "imageio-ffmpeg. Instaliraj jedno od dvoje: "
            "`pip install imageio-ffmpeg` unutar aktivnog .venv (ne treba "
            "sistemska instalacija), ili sistemski `winget install "
            "--id Gyan.FFmpeg` (Windows) / `apt install ffmpeg` (Linux) / "
            "`brew install ffmpeg` (macOS), pa ponovno pokreni obradu."
        )

    input_path = Path(input_path)
    output_path = Path(output_path)
    if output_path.exists():
        output_path.unlink()

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise TranscodeError(
            f"FFmpeg pretvorba u H.264 nije uspjela (izlazni kod {proc.returncode}): "
            f"{proc.stderr[-2000:].strip()}"
        )
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise TranscodeError(
            f"FFmpeg je zavrsio bez greske, ali izlazna datoteka ne postoji ili je prazna: {output_path}"
        )

    cap = cv2.VideoCapture(str(output_path))
    try:
        if not cap.isOpened():
            raise TranscodeError(f"Pretvorena H.264 datoteka se ne moze otvoriti: {output_path}")
        ok, _ = cap.read()
        if not ok:
            raise TranscodeError(f"Pretvorena H.264 datoteka se ne moze dekodirati: {output_path}")
    finally:
        cap.release()

    return output_path
