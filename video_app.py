"""Football Vision - Streamlit sucelje za analizu kretanja iz videa.

Tanka UI integracija: sva poslovna logika (citanje videa, detekcija,
tracking, izvoz) zivi u `src/video_analysis`, neovisno o sucelju.

Pokretanje (Windows PowerShell, iz korijena repozitorija):
    .\\.venv\\Scripts\\Activate.ps1
    streamlit run video_app.py

Vise detalja u docs/video_analysis.md.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analysis import pipeline, video_io, visualization  # noqa: E402
from video_analysis.config import (  # noqa: E402
    DEFAULT_SEGMENT_SECONDS,
    MAX_SEGMENT_SECONDS,
    MAX_UPLOAD_MB,
    VIDEOS_DIR,
    ProcessingConfig,
    ensure_data_dirs,
)

st.set_page_config(page_title="Football Vision - Video analiza", layout="wide")

STATUS_LABELS = {
    "success": ("success", "Obrada uspjesno zavrsena."),
    "no_detections": ("warning", "Obrada zavrsena, ali nijedna osoba nije detektirana u isjecku."),
    "partial": ("warning", "Obrada je prekinuta greskom - rezultat je nepotpun."),
    "invalid_video": ("error", "Video ili odabrani isjecak nije valjan."),
    "model_unavailable": ("error", "Model se nije mogao preuzeti niti ucitati."),
    "missing_dependency": ("error", "Nedostaje potrebna ovisnost (paket)."),
    "write_error": ("error", "Izlazne datoteke nije bilo moguce zapisati."),
}


def _detect_device() -> tuple[str, bool]:
    try:
        import torch

        gpu_available = torch.cuda.is_available()
        return ("cpu", gpu_available)
    except Exception:
        return ("cpu", False)


@st.cache_data(show_spinner=False)
def _cached_metadata(path_str: str, mtime: float):
    return video_io.get_video_metadata(path_str, _mtime=mtime)


def _format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def main() -> None:
    ensure_data_dirs()
    st.title("Football Vision - Video analiza")
    st.caption(
        "Prva verzija: detekcija osoba i privremeno pracenje (ByteTrack) na kratkom "
        "isjecku iz nepomicne kamere. Track ID nije ime igraca ni broj dresa."
    )

    if "run_result" not in st.session_state:
        st.session_state["run_result"] = None
    if "selected_video_path" not in st.session_state:
        st.session_state["selected_video_path"] = None

    # --- 1. Odabir izvora videa -------------------------------------------------
    st.header("1. Ucitaj snimku")
    source_mode = st.radio(
        "Izvor videa",
        ["Upload datoteke", "Lokalna putanja"],
        horizontal=True,
        help=f"Upload je ogranicen na {MAX_UPLOAD_MB} MB. Za vece snimke koristi lokalnu putanju.",
    )

    video_path: Path | None = None

    if source_mode == "Upload datoteke":
        uploaded = st.file_uploader(
            "MP4 datoteka", type=["mp4"], accept_multiple_files=False,
        )
        if uploaded is not None:
            size_mb = uploaded.size / (1024 * 1024)
            if size_mb > MAX_UPLOAD_MB:
                st.error(
                    f"Datoteka ima {size_mb:.1f} MB, a ograničenje uploada je {MAX_UPLOAD_MB} MB. "
                    "Koristi opciju 'Lokalna putanja' za vece snimke."
                )
            else:
                dest = VIDEOS_DIR / uploaded.name
                with open(dest, "wb") as f:
                    f.write(uploaded.getbuffer())
                video_path = dest
                st.success(f"Spremljeno lokalno: {dest}")
    else:
        default_hint = str(VIDEOS_DIR / "primjer.mp4")
        path_str = st.text_input(
            "Puna lokalna putanja do MP4 datoteke",
            placeholder=default_hint,
        )
        if path_str:
            candidate = Path(path_str)
            if candidate.exists():
                video_path = candidate
            else:
                st.error(f"Datoteka ne postoji: {candidate}")

    if video_path is None:
        st.info(
            f"Nema odabrane snimke. Stavi vlastiti kratki MP4 (30-180s, povisena nepomicna "
            f"kamera) u '{VIDEOS_DIR}' ili ga uploadaj gore."
        )
        return

    st.session_state["selected_video_path"] = str(video_path)

    # --- 2. Metapodaci i pregled kadra ------------------------------------------
    try:
        mtime = video_path.stat().st_mtime
        meta = _cached_metadata(str(video_path), mtime)
    except video_io.VideoOpenError as exc:
        st.error(f"Video se ne moze otvoriti/dekodirati: {exc}")
        return

    st.header("2. Pregled snimke")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rezolucija", f"{meta.width}x{meta.height}")
    c2.metric("FPS (nominalni)", f"{meta.fps_nominal:.2f}")
    c3.metric("Trajanje (procjena)", _format_duration(meta.duration_s_nominal))
    c4.metric("Kadrova (procjena)", f"{meta.frame_count_nominal}")

    try:
        preview = video_io.get_preview_frame(video_path, at_s=0.0)
        st.image(preview[:, :, ::-1], caption="Prvi kadar (pregled)", width=480)
    except video_io.VideoOpenError as exc:
        st.warning(f"Pregled kadra nije uspio: {exc}")

    # --- 3. Odabir isjecka i postavki --------------------------------------------
    st.header("3. Isjecak i postavke obrade")
    max_start = max(0.0, meta.duration_s_nominal - 1.0) if meta.duration_s_nominal > 0 else 3600.0

    col_a, col_b = st.columns(2)
    with col_a:
        start_s = st.number_input(
            "Pocetak isjecka (s)", min_value=0.0, max_value=float(max_start) if max_start else None,
            value=0.0, step=1.0,
        )
    with col_b:
        duration_s = st.number_input(
            "Trajanje isjecka (s)", min_value=1.0, max_value=float(MAX_SEGMENT_SECONDS),
            value=float(min(DEFAULT_SEGMENT_SECONDS, meta.duration_s_nominal or DEFAULT_SEGMENT_SECONDS)),
            step=1.0,
            help=f"Prva verzija obraduje najvise {MAX_SEGMENT_SECONDS}s po pokretanju.",
        )

    use_roi = st.checkbox(
        "Ogranici podrucje analize (ROI)",
        value=False,
        help="Bez ovoga detektiraju se sve osobe u kadru, ukljucujuci suce, trenere i osobe uz teren.",
    )
    roi = None
    if use_roi:
        st.caption("Podrucje interesa u pikselima izvorne rezolucije (x, y, sirina, visina).")
        r1, r2, r3, r4 = st.columns(4)
        roi_x = r1.number_input("x", min_value=0, max_value=max(0, meta.width - 1), value=0)
        roi_y = r2.number_input("y", min_value=0, max_value=max(0, meta.height - 1), value=0)
        roi_w = r3.number_input("sirina", min_value=1, max_value=meta.width, value=meta.width)
        roi_h = r4.number_input("visina", min_value=1, max_value=meta.height, value=meta.height)
        roi = (int(roi_x), int(roi_y), int(roi_w), int(roi_h))
    else:
        st.caption("ROI nije ukljucen - detektiraju se sve osobe u kadru, ukljucujuci suce i osobe uz teren.")

    device, gpu_available = _detect_device()
    st.caption(f"Uredaj za obradu: CPU" + (" (GPU je dostupan, ali ova verzija koristi CPU po zadanom)" if gpu_available else " (GPU nije pronaden)"))

    confidence = st.slider("Prag pouzdanosti detekcije", min_value=0.1, max_value=0.9, value=0.25, step=0.05)

    config = ProcessingConfig(
        segment_start_s=float(start_s),
        segment_duration_s=float(duration_s),
        roi=roi,
        device=device,
        confidence_threshold=float(confidence),
    )

    # --- 4. Pokretanje obrade ----------------------------------------------------
    st.header("4. Obrada")
    run_clicked = st.button("Pokreni obradu", type="primary")

    if run_clicked:
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def on_progress(done: int, estimated_total: int | None) -> None:
            if estimated_total and estimated_total > 0:
                progress_bar.progress(min(1.0, done / estimated_total))
            status_text.text(f"Obradeno kadrova: {done}" + (f" / ~{estimated_total}" if estimated_total else ""))

        with st.spinner("Ucitavanje modela i obrada isjecka..."):
            result = pipeline.process_video(video_path, config, progress_callback=on_progress)

        st.session_state["run_result"] = result
        progress_bar.progress(1.0)
        status_text.text(f"Zavrseno. Obradeno kadrova: {result.frames_processed}")

    # --- 5. Rezultati (citaju se iz session_state, ne pokrecu ponovnu obradu) ---
    result = st.session_state.get("run_result")
    if result is None:
        st.info("Rezultati ce se prikazati ovdje nakon obrade.")
        return

    if str(video_path) != st.session_state.get("selected_video_path"):
        # zadrzi prikaz rezultata i kad korisnik u medjuvremenu promijeni odabir videa
        pass

    st.header("5. Rezultati")
    kind, label = STATUS_LABELS.get(result.status, ("info", result.status))
    getattr(st, kind)(label)
    if result.error_message:
        st.caption(f"Detalj: {result.error_message}")
    for warning in result.warnings:
        st.warning(warning)

    st.caption(f"run_id: {result.run_id}  |  mapa: {result.run_dir}")

    if result.video_path and result.video_path.exists():
        col_v, col_c, col_j = st.columns(3)
        with col_v:
            with open(result.video_path, "rb") as f:
                st.download_button("Preuzmi oznaceni video (MP4)", f, file_name=result.video_path.name, mime="video/mp4")
        with col_c:
            if result.csv_path and result.csv_path.exists():
                with open(result.csv_path, "rb") as f:
                    st.download_button("Preuzmi CSV putanja", f, file_name=result.csv_path.name, mime="text/csv")
        with col_j:
            if result.metadata_path and result.metadata_path.exists():
                with open(result.metadata_path, "rb") as f:
                    st.download_button("Preuzmi JSON metapodatke", f, file_name=result.metadata_path.name, mime="application/json")

        if result.video_web_path and result.video_web_path.exists():
            st.video(str(result.video_web_path))
            st.caption(
                "Pregled koristi H.264 kopiju napravljenu za preglednik. Gumb za preuzimanje "
                "gore nudi izvorni zapis obrade (mp4v) - obje datoteke sadrze isti oznaceni video."
            )
        else:
            st.warning(
                "Pregled u pregledniku nije dostupan: izvorni video je zapisan mp4v kodekom "
                "koji vecina preglednika ne zna reproducirati u HTML5 <video>, a H.264 kopija "
                "za pregled nije napravljena (vidi upozorenje iznad za razlog). Datoteka je "
                "ispravna i potpuna - preuzmi je gumbom iznad i otvori lokalnim playerom (VLC)."
            )

    if not result.track_summary_df.empty:
        st.subheader("Privremeni track ID-ovi")
        st.caption(
            "Broj redaka NIJE broj stvarnih igraca - moze ukljucivati suce, trenere, "
            "osobe uz teren i fragmentirane ID-ove nakon prekida praćenja."
        )
        st.dataframe(result.track_summary_df, width="stretch")

        track_ids = result.track_summary_df["track_id"].tolist()
        selected_track = st.selectbox("Odaberi track ID za prikaz putanje", track_ids)
        if selected_track is not None:
            fig = visualization.plot_trajectory(result.tracks_df, int(selected_track))
            st.pyplot(fig)
    elif result.status == "success":
        st.info("Nema zabiljezenih track ID-ova u ovom isjecku.")


if __name__ == "__main__":
    main()
