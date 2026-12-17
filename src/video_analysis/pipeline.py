"""Redoslijed obrade jedne snimke: citanje, detekcija/tracking, iscrtavanje, izvoz."""

from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from . import export, tracking, video_io, visualization
from .config import CSV_SCHEMA_VERSION, MAX_SEGMENT_SECONDS, MODELS_DIR, ProcessingConfig, RUNS_DIR

SEGMENT_ID = "seg000"  # MVP podrzava tocno jedan neprekinuti isjecak po obradi

ProgressCallback = Callable[[int, int | None], None]
ModelLoader = Callable[[ProcessingConfig, Path], tracking.Tracker]


class InvalidSegmentError(ValueError):
    """Trazeni pocetak/trajanje isjecka nije valjan za ovaj video."""


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    status: str  # vidi export.RunMetadata.status
    error_message: str | None
    tracks_df: pd.DataFrame
    track_summary_df: pd.DataFrame
    video_path: Path | None
    video_web_path: Path | None  # H.264 kopija za pregled u pregledniku (st.video); None ako nedostupna
    csv_path: Path | None
    metadata_path: Path | None
    frames_processed: int
    segment_start_s: float
    segment_duration_s: float
    warnings: list[str]
    frames_csv_path: Path | None = None  # jedan redak po obradjenom kadru (i praznom) - za provjeru poravnanja
    timing: dict | None = None
    tracker_diagnostics: dict | None = None


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _resolve_segment(config: ProcessingConfig, meta: video_io.VideoMetadata) -> tuple[float, float, list[str]]:
    warnings: list[str] = []
    start_s = max(0.0, config.segment_start_s)
    duration_s = config.segment_duration_s

    if duration_s > MAX_SEGMENT_SECONDS:
        warnings.append(
            f"Trajanje isjecka skraceno na najvise {MAX_SEGMENT_SECONDS}s (prva verzija ne obraduje dulje isjecke)."
        )
        duration_s = MAX_SEGMENT_SECONDS

    if meta.duration_s_nominal > 0:
        if start_s >= meta.duration_s_nominal:
            raise InvalidSegmentError(
                f"Pocetak isjecka ({start_s:.1f}s) je izvan trajanja videa ({meta.duration_s_nominal:.1f}s)."
            )
        if start_s + duration_s > meta.duration_s_nominal:
            clamped = meta.duration_s_nominal - start_s
            warnings.append(
                f"Trajanje isjecka skraceno na {clamped:.1f}s jer video zavrsava ranije nego odabrani isjecak."
            )
            duration_s = clamped

    if duration_s <= 0:
        raise InvalidSegmentError("Trajanje isjecka nakon ogranicenja iznosi 0s - nema sto obraditi.")

    return start_s, duration_s, warnings


def _dependency_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for module_name in ("cv2", "numpy", "pandas", "ultralytics", "torch"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "?")
        except Exception:
            versions[module_name] = "nije ucitano"
    return versions


def process_video(
    source_path: str | Path,
    config: ProcessingConfig,
    model_loader: ModelLoader = tracking.load_model,
    models_dir: Path = MODELS_DIR,
    runs_dir: Path = RUNS_DIR,
    progress_callback: ProgressCallback | None = None,
    render_video: bool = True,
    run_id: str | None = None,
) -> RunResult:
    """Provedi jednu obradu: detekcija + tracking + iscrtavanje + izvoz.

    Svaki poziv koristi svjeze ucitan model (preko `model_loader`), pa se
    stanje trackera ne dijeli izmedu poziva. Sredstva (citac/pisac videa) se
    oslobadaju cak i kad obrada zavrsi s greskom.

    `render_video=False` preskace iscrtavanje i zapis oznacenog videa (npr.
    za usporedbu trackera, gdje treba samo CSV) - detekcija, tracking i
    izvoz CSV/JSON ostaju identicni. `run_id` omogucuje pozivatelju (npr.
    compare_tracking.py) citljiv, unaprijed zadan naziv mape obrade.
    """
    run_id = run_id or _new_run_id()
    empty_df = export.rows_to_dataframe([])
    warnings: list[str] = []

    try:
        video_meta = video_io.get_video_metadata(source_path)
    except video_io.VideoOpenError as exc:
        return RunResult(
            run_id=run_id, run_dir=runs_dir / run_id, status="invalid_video", error_message=str(exc),
            tracks_df=empty_df, track_summary_df=export.build_track_summary(empty_df),
            video_path=None, video_web_path=None, csv_path=None, metadata_path=None, frames_processed=0,
            segment_start_s=config.segment_start_s, segment_duration_s=config.segment_duration_s, warnings=warnings,
        )

    try:
        start_s, duration_s, seg_warnings = _resolve_segment(config, video_meta)
        warnings.extend(seg_warnings)
    except InvalidSegmentError as exc:
        return RunResult(
            run_id=run_id, run_dir=runs_dir / run_id, status="invalid_video", error_message=str(exc),
            tracks_df=empty_df, track_summary_df=export.build_track_summary(empty_df),
            video_path=None, video_web_path=None, csv_path=None, metadata_path=None, frames_processed=0,
            segment_start_s=config.segment_start_s, segment_duration_s=config.segment_duration_s, warnings=warnings,
        )

    resolved_config = replace(config, segment_start_s=start_s, segment_duration_s=duration_s)

    t_load = time.perf_counter()
    try:
        tracker = model_loader(resolved_config, models_dir)
    except tracking.ModelLoadError as exc:
        return RunResult(
            run_id=run_id, run_dir=runs_dir / run_id, status="model_unavailable", error_message=str(exc),
            tracks_df=empty_df, track_summary_df=export.build_track_summary(empty_df),
            video_path=None, video_web_path=None, csv_path=None, metadata_path=None, frames_processed=0,
            segment_start_s=start_s, segment_duration_s=duration_s, warnings=warnings,
        )
    except ImportError as exc:
        return RunResult(
            run_id=run_id, run_dir=runs_dir / run_id, status="missing_dependency", error_message=str(exc),
            tracks_df=empty_df, track_summary_df=export.build_track_summary(empty_df),
            video_path=None, video_web_path=None, csv_path=None, metadata_path=None, frames_processed=0,
            segment_start_s=start_s, segment_duration_s=duration_s, warnings=warnings,
        )

    model_load_s = time.perf_counter() - t_load
    run_dir = export.create_run_dir(run_id, runs_dir)
    video_path = export.output_video_path(run_dir)
    csv_path = export.output_csv_path(run_dir)
    frames_csv_path = export.output_frames_csv_path(run_dir)
    metadata_path = export.output_metadata_path(run_dir)

    rows: list[dict] = []
    frame_rows: list[dict] = []
    trails = visualization.TrailStore(max_len=resolved_config.trail_length)
    writer: video_io.SegmentVideoWriter | None = None
    frames_processed = 0
    frames_with_detections = 0
    status = "success"
    error_message: str | None = None

    estimated_total = None
    if video_meta.fps_nominal > 0:
        estimated_total = int(duration_s * video_meta.fps_nominal)

    t_loop = time.perf_counter()
    try:
        def on_open(width: int, height: int, fps_nominal: float) -> None:
            nonlocal writer
            if render_video:
                writer = video_io.SegmentVideoWriter(video_path, width, height, fps_nominal)

        for source_frame in video_io.iter_segment_frames(source_path, start_s, duration_s, on_open=on_open):
            detect_input = video_io.crop_to_roi(source_frame.frame_bgr, resolved_config.roi)
            # Tracker se poziva za SVAKI kadar, i kad nema detekcija - inace bi
            # izgubljeni tragovi "stajali" u vremenu (vidi tracker_diagnostics).
            raw_detections = tracker.track(detect_input)

            source_space_detections = [
                _to_source_space(det, resolved_config.roi) for det in raw_detections
            ]

            roi_excluded_flags = [
                _is_roi_excluded(det, resolved_config.roi_polygon, resolved_config.roi_tolerance_px)
                for det in source_space_detections
            ]
            dets_for_drawing = [
                det for det, excluded in zip(source_space_detections, roi_excluded_flags) if not excluded
            ]
            if render_video:
                annotated = visualization.draw_detections(source_frame.frame_bgr, dets_for_drawing, trails)
                assert writer is not None
                writer.write(annotated)

            if source_space_detections:
                frames_with_detections += 1
            frame_rows.append({
                "frame_index": source_frame.frame_index,
                "timestamp_s": round(source_frame.timestamp_s, 6),
                "n_detections": len(source_space_detections),
                "n_with_track_id": sum(1 for d in source_space_detections if d.track_id is not None),
            })
            for det, roi_excluded in zip(source_space_detections, roi_excluded_flags):
                if det.track_id is None:
                    continue
                foot_x, foot_y = visualization.foot_point(det.bbox_xyxy)
                x1, y1, x2, y2 = det.bbox_xyxy
                rows.append({
                    "run_id": run_id,
                    "segment_id": SEGMENT_ID,
                    "frame_index": source_frame.frame_index,
                    "timestamp_s": round(source_frame.timestamp_s, 6),
                    "track_id": det.track_id,
                    "class_name": det.class_name,
                    "confidence": round(det.confidence, 4),
                    "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2),
                    "foot_x_px": round(foot_x, 2),
                    "foot_y_px": round(foot_y, 2),
                    "observed": True,
                    "roi_excluded": roi_excluded,
                })

            frames_processed += 1
            if progress_callback is not None:
                progress_callback(frames_processed, estimated_total)

        if frames_processed == 0:
            status = "invalid_video"
            error_message = "Nijedan kadar isjecka nije se mogao dekodirati (provjeri pocetak/trajanje isjecka)."
        elif frames_with_detections == 0:
            status = "no_detections"

    except Exception as exc:  # obrada je stigla do djelomicnog rezultata - ne prikazuj ga kao uspjeh
        status = "partial"
        error_message = f"Obrada je prekinuta greskom nakon {frames_processed} kadrova: {exc}"
    finally:
        if writer is not None:
            writer.release()
    loop_s = time.perf_counter() - t_loop

    tracks_df = export.write_csv(rows, csv_path) if frames_processed > 0 else empty_df
    if frames_processed > 0:
        export.write_frames_csv(frame_rows, frames_csv_path)
    if frames_processed == 0 and video_path.exists():
        video_path.unlink(missing_ok=True)

    tracker_diagnostics = tracker.diagnostics() if hasattr(tracker, "diagnostics") else None
    try:
        tracker_settings = tracking.load_tracker_settings(resolved_config.tracker_config)
    except Exception as exc:  # npr. stub tracker u testovima s nepostojecim YAML-om
        tracker_settings = {"error": str(exc)}

    video_web_path: Path | None = None
    video_web_error: str | None = None
    t_transcode = time.perf_counter()
    if render_video and frames_processed > 0 and video_path.exists():
        candidate_web_path = export.output_video_web_path(run_dir)
        try:
            video_web_path = video_io.transcode_to_browser_mp4(video_path, candidate_web_path)
        except video_io.TranscodeError as exc:
            video_web_error = str(exc)
            warnings.append(
                "Pregled u pregledniku nije dostupan (izvorni video je ispravno spremljen, "
                f"preuzmi ga i otvori lokalnim playerom): {video_web_error}"
            )
    timing = {
        "model_load_s": round(model_load_s, 3),
        # dekodiranje + YOLO + tracker + izrada redaka (+ iscrtavanje/zapis videa ako render_video)
        "frame_loop_s": round(loop_s, 3),
        "frame_loop_includes_rendering": bool(render_video),
        "transcode_s": round(time.perf_counter() - t_transcode, 3),
    }
    video_written = render_video and frames_processed > 0 and video_path.exists()

    metadata = export.RunMetadata(
        schema_version=export.METADATA_SCHEMA_VERSION,
        run_id=run_id,
        source_video_path=str(source_path),
        source_width=video_meta.width,
        source_height=video_meta.height,
        fps_nominal=video_meta.fps_nominal,
        timebase_mode="decoder_pos_msec",
        segment_start_s=start_s,
        segment_duration_s=duration_s,
        roi=list(resolved_config.roi) if resolved_config.roi else None,
        roi_polygon=[list(pt) for pt in resolved_config.roi_polygon] if resolved_config.roi_polygon else None,
        roi_tolerance_px=resolved_config.roi_tolerance_px,
        model_name=resolved_config.model_name,
        weights_path=str(getattr(tracker, "weights_path", resolved_config.weights_path or resolved_config.model_name)),
        tracker_config=resolved_config.tracker_config,
        confidence_threshold=resolved_config.confidence_threshold,
        imgsz=resolved_config.imgsz,
        device=resolved_config.device,
        dependency_versions=_dependency_versions(),
        frames_processed=frames_processed,
        frames_with_detections=frames_with_detections,
        status=status,
        error_message=error_message,
        output_video_path=str(video_path) if video_written else None,
        output_csv_path=str(csv_path) if frames_processed > 0 else None,
        output_video_web_path=str(video_web_path) if video_web_path is not None else None,
        video_web_error=video_web_error,
        output_frames_csv_path=str(frames_csv_path) if frames_processed > 0 else None,
        first_frame_index=frame_rows[0]["frame_index"] if frame_rows else None,
        last_frame_index=frame_rows[-1]["frame_index"] if frame_rows else None,
        render_video=bool(render_video),
        tracker_settings=tracker_settings,
        tracker_diagnostics=tracker_diagnostics,
        timing=timing,
    )
    export.write_metadata_json(metadata, metadata_path)

    return RunResult(
        run_id=run_id,
        run_dir=run_dir,
        status=status,
        error_message=error_message,
        tracks_df=tracks_df,
        track_summary_df=export.build_track_summary(tracks_df),
        video_path=video_path if video_written else None,
        video_web_path=video_web_path,
        csv_path=csv_path if frames_processed > 0 else None,
        metadata_path=metadata_path,
        frames_processed=frames_processed,
        segment_start_s=start_s,
        segment_duration_s=duration_s,
        warnings=warnings,
        frames_csv_path=frames_csv_path if frames_processed > 0 else None,
        timing=timing,
        tracker_diagnostics=tracker_diagnostics,
    )


def _to_source_space(det: tracking.Detection, roi) -> tracking.Detection:
    if roi is None:
        return det
    mapped_bbox = video_io.roi_to_source_bbox(det.bbox_xyxy, roi)
    return replace(det, bbox_xyxy=mapped_bbox)


def _is_roi_excluded(
    det: tracking.Detection,
    roi_polygon: tuple[tuple[int, int], ...] | None,
    roi_tolerance_px: float,
) -> bool:
    """Je li detekcija izvan poligonalnog ROI-ja (npr. izvan granice terena).

    Bez postavljenog poligona nista se ne filtrira. Test koristi tocku
    stopala (donja sredina bbox-a), ne centar boxa - ta je najbliza
    stvarnom kontaktu s tlom.
    """
    if roi_polygon is None:
        return False
    foot_xy = visualization.foot_point(det.bbox_xyxy)
    return not video_io.point_in_polygon_with_tolerance(foot_xy, roi_polygon, roi_tolerance_px)
