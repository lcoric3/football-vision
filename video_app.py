"""Football Vision - Streamlit sucelje za analizu kretanja iz videa.

Tanka UI integracija: sva poslovna logika (citanje videa, detekcija,
tracking, izvoz) zivi u `src/video_analysis`, neovisno o sucelju.

Pokretanje (Windows PowerShell, IZ KORIJENA repozitorija - tamo je
.streamlit/config.toml s limitom uploada od 1024 MB):
    .\\.venv\\Scripts\\Activate.ps1
    streamlit run video_app.py
Nakon promjene .streamlit/config.toml server treba ponovno pokrenuti (Ctrl+C).

Vise detalja u docs/video_analysis.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analysis import app_state, corrections, pipeline, rerender, video_io, visualization  # noqa: E402
from video_analysis.config import (  # noqa: E402
    DEFAULT_IMGSZ,
    DEFAULT_SEGMENT_SECONDS,
    MAX_SEGMENT_SECONDS,
    MAX_UPLOAD_MB,
    PROJECT_ROOT,
    UPLOADS_DIR,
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
    if "run_video_fingerprint" not in st.session_state:
        st.session_state["run_video_fingerprint"] = None
    if "saved_uploads" not in st.session_state:
        st.session_state["saved_uploads"] = {}  # file_id -> spremljena putanja (upload se zapisuje samo jednom)

    # --- 1. Odabir izvora videa -------------------------------------------------
    st.header("1. Ucitaj snimku")
    source_mode = st.radio(
        "Izvor videa",
        ["Upload datoteke", "Lokalna putanja"],
        index=1,
        horizontal=True,
        help=(
            f"Upload je ogranicen na {MAX_UPLOAD_MB} MB. Za snimku koja je vec na ovom racunalu "
            "brza je 'Lokalna putanja' (nema kopiranja kroz preglednik)."
        ),
    )

    video_path: Path | None = None

    if source_mode == "Upload datoteke":
        uploaded = st.file_uploader(
            f"MP4 datoteka (do {MAX_UPLOAD_MB} MB)", type=["mp4"], accept_multiple_files=False,
            max_upload_size=MAX_UPLOAD_MB,
        )
        if uploaded is not None:
            size_mb = uploaded.size / (1024 * 1024)
            if size_mb > MAX_UPLOAD_MB:
                st.error(
                    f"Datoteka ima {size_mb:.1f} MB, a ograničenje uploada je {MAX_UPLOAD_MB} MB. "
                    "Koristi opciju 'Lokalna putanja' za vece snimke."
                )
            else:
                saved = st.session_state["saved_uploads"].get(uploaded.file_id)
                if saved is None or not Path(saved).exists():
                    # Ime sadrzi sha256 prefiks sadrzaja: drugi upload istog imena NE prepisuje
                    # prethodni (ni originalnu snimku u data/videos/).
                    with st.spinner("Spremanje uploada lokalno..."):
                        saved = str(app_state.save_upload(UPLOADS_DIR, uploaded.name, uploaded.getbuffer()))
                    st.session_state["saved_uploads"][uploaded.file_id] = saved
                video_path = Path(saved)
                st.success(f"Spremljeno lokalno: {video_path}")
    else:
        default_hint = str(VIDEOS_DIR / "primjer.mp4")
        path_str = st.text_input(
            "Puna lokalna putanja do MP4 datoteke",
            placeholder=default_hint,
            help="Mozes zalijepiti putanju s navodnicima (Windows 'Copy as path'). Relativna putanja "
                 "racuna se od korijena projekta, npr. data/videos/snimka.mp4.",
        )
        if path_str and path_str.strip():
            try:
                candidate = app_state.normalize_local_path(path_str, base_dir=PROJECT_ROOT)
            except ValueError as exc:
                st.error(str(exc))
                candidate = None
            if candidate is not None and candidate.is_file():
                video_path = candidate
            elif candidate is not None:
                st.error(f"Datoteka ne postoji: {candidate}")

    if video_path is None:
        st.info(
            f"Nema odabrane snimke. Stavi vlastiti kratki MP4 (30-180s, povisena nepomicna "
            f"kamera) u '{VIDEOS_DIR}' ili ga uploadaj gore."
        )
        return

    st.session_state["selected_video_path"] = str(video_path)
    current_fingerprint = app_state.VideoFingerprint.of(video_path)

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

    roi_mode = st.radio(
        "ROI oblik",
        ["Bez ROI-ja", "Pravokutnik", "Poligon (granica terena)"],
        horizontal=True,
        help=(
            "Pravokutnik izrezuje kadar PRIJE detekcije (najjednostavnije). Poligon prati "
            "vidljivu granicu terena i filtrira NAKON detekcije po tocki stopala - korisno da "
            "iskljucis osobe uz teren (npr. pomocnog suca), ali ne razlikuje glavnog suca "
            "unutar terena od igraca. Poligon vrijedi samo za ovaj isjecak - ako se kamera "
            "pomakne/zumira unutar isjecka, oznaci ponovno."
        ),
    )
    roi = None
    roi_polygon = None
    roi_tolerance_px = 0.0
    if roi_mode == "Pravokutnik":
        st.caption("Podrucje interesa u pikselima izvorne rezolucije (x, y, sirina, visina).")
        r1, r2, r3, r4 = st.columns(4)
        roi_x = r1.number_input("x", min_value=0, max_value=max(0, meta.width - 1), value=0)
        roi_y = r2.number_input("y", min_value=0, max_value=max(0, meta.height - 1), value=0)
        roi_w = r3.number_input("sirina", min_value=1, max_value=meta.width, value=meta.width)
        roi_h = r4.number_input("visina", min_value=1, max_value=meta.height, value=meta.height)
        roi = (int(roi_x), int(roi_y), int(roi_w), int(roi_h))
    elif roi_mode == "Poligon (granica terena)":
        st.caption(
            "Vrhovi poligona u pikselima izvorne rezolucije, jedan par 'x,y' po retku, "
            "redoslijedom uz obod terena (najmanje 3 tocke)."
        )
        polygon_text = st.text_area(
            "Vrhovi poligona", value="", height=120, placeholder="0,300\n1920,300\n1920,1080\n0,1080",
        )
        roi_tolerance_px = float(st.number_input(
            "Tolerancija uz liniju (px)", min_value=0.0, max_value=200.0, value=15.0, step=5.0,
            help="Koliko piksela izvan poligona tocka stopala smije biti, a da se i dalje racuna kao 'na terenu' (aut-linija, golman).",
        ))
        parsed_points: list[tuple[int, int]] = []
        parse_error: str | None = None
        for line in polygon_text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                x_str, y_str = line.split(",")
                parsed_points.append((int(float(x_str)), int(float(y_str))))
            except ValueError:
                parse_error = f"Redak '{line}' nije oblika 'x,y'."
                break
        if parse_error:
            st.error(parse_error)
        elif len(parsed_points) >= 3:
            roi_polygon = tuple(parsed_points)
            try:
                preview_frame = video_io.get_preview_frame(video_path, at_s=float(start_s))
                overlay = video_io.draw_polygon_preview(preview_frame, roi_polygon)
                st.image(overlay[:, :, ::-1], caption="Pregled poligona na stvarnom kadru", width=480)
            except video_io.VideoOpenError as exc:
                st.warning(f"Pregled poligona nije uspio: {exc}")
        elif parsed_points:
            st.warning("Poligon treba barem 3 tocke.")
    else:
        st.caption("ROI nije ukljucen - detektiraju se sve osobe u kadru, ukljucujuci suce i osobe uz teren.")

    device, gpu_available = _detect_device()
    st.caption(f"Uredaj za obradu: CPU" + (" (GPU je dostupan, ali ova verzija koristi CPU po zadanom)" if gpu_available else " (GPU nije pronaden)"))

    confidence = st.slider("Prag pouzdanosti detekcije", min_value=0.1, max_value=0.9, value=0.25, step=0.05)

    imgsz = st.selectbox(
        "Ulazna rezolucija za YOLO (imgsz)",
        options=[640, 960, 1280],
        index=[640, 960, 1280].index(DEFAULT_IMGSZ),
        help=(
            "Zadano YOLO smanjuje kadar na 640px prije detekcije - za siroke/panoramske snimke "
            "(npr. 3840px) to udaljene igrace svede na nekoliko piksela i detekcija ih promasi. "
            "Veca vrijednost zadrzava vise detalja, ali obraduje sporije. Izmjereno na ovom "
            "projektu: vidi docs/video_analysis.md, odjeljak o imgsz."
        ),
    )

    config = ProcessingConfig(
        segment_start_s=float(start_s),
        segment_duration_s=float(duration_s),
        roi=roi,
        roi_polygon=roi_polygon,
        roi_tolerance_px=roi_tolerance_px,
        imgsz=int(imgsz),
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
        st.session_state["run_video_fingerprint"] = current_fingerprint
        progress_bar.progress(1.0)
        status_text.text(f"Zavrseno. Obradeno kadrova: {result.frames_processed}")

    # --- 5. Rezultati (citaju se iz session_state, ne pokrecu ponovnu obradu) ---
    result = st.session_state.get("run_result")
    if result is None:
        st.info("Rezultati ce se prikazati ovdje nakon obrade.")
        return

    if not app_state.result_belongs_to(st.session_state.get("run_video_fingerprint"), current_fingerprint):
        # Rezultati pripadaju drugoj snimci (ili istoj putanji s promijenjenim sadrzajem) -
        # ne prikazuj ih uz ovu snimku da se ne pomijesaju.
        st.info(
            "Spremljeni rezultati odnose se na drugu snimku (ili je datoteka u medjuvremenu "
            "promijenjena). Pokreni obradu za odabranu snimku."
        )
        return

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

    if not result.tracks_df.empty:
        corrections_df = corrections.load_corrections(result.run_dir)
        effective_df = corrections.apply_corrections(result.tracks_df, corrections_df)
        if "roi_excluded" in effective_df.columns:
            roi_mask = effective_df["roi_excluded"].fillna(False).astype(bool)
            effective_df.loc[roi_mask, "excluded"] = True
            effective_df.loc[roi_mask & effective_df["exclusion_reason"].isna(), "exclusion_reason"] = "roi"

        full_summary = (
            effective_df.groupby("track_id")
            .agg(
                first_seen_s=("timestamp_s", "min"),
                last_seen_s=("timestamp_s", "max"),
                frame_count=("frame_index", "count"),
                iskljuceno_kadrova=("excluded", "sum"),
            )
            .reset_index()
        )
        full_summary["prikazano_u_videu_kadrova"] = full_summary["frame_count"] - full_summary["iskljuceno_kadrova"]
        reasons = effective_df.groupby("track_id")["exclusion_reason"].apply(
            lambda s: ", ".join(sorted(set(s.dropna()))) or "-"
        )
        full_summary = full_summary.merge(reasons.rename("razlog_iskljucenja"), on="track_id")

        st.subheader("Privremeni track ID-ovi")
        st.caption(
            "Broj redaka NIJE broj stvarnih igraca - moze ukljucivati suce, trenere, "
            "osobe uz teren i fragmentirane ID-ove nakon prekida praćenja. "
            "'iskljuceno_kadrova'/'razlog_iskljucenja' pokazuju sto je filtrirano i zasto "
            "('roi' = poligonalni ROI, 'sudac'/'iskljuceno' = rucna korekcija) - redak ostaje "
            "u sirovom CSV-u, samo je izostavljen iz zadanog prikaza/videa."
        )
        st.dataframe(full_summary, width="stretch")

        track_ids = full_summary["track_id"].tolist()
        selected_track = st.selectbox("Odaberi track ID za prikaz putanje", track_ids)
        if selected_track is not None:
            visible_rows = effective_df[~effective_df["excluded"].astype(bool)]
            fig = visualization.plot_trajectory(visible_rows, int(selected_track))
            st.pyplot(fig)
            st.caption(
                "Graf koristi isti filtrirani pogled kao tablica (bez ROI/rucno iskljucenih redaka); "
                "linija se prekida gdje ID nije opazen."
            )

        # --- Rucne korekcije (npr. oznaci pomocnog suca) ---------------------
        st.subheader("Oznaci trag (npr. sudac) — vrijedi samo za ovu obradu")
        st.caption(
            "Korekcija se veze uz run_id + track_id, ne uz sam broj ID-a - track ID-ovi nisu "
            "stabilni izmedu obrada. Izvorni tracks.csv ostaje netaknut; korekcija ide u "
            "zaseban corrections.csv u istoj mapi obrade."
        )
        cc1, cc2, cc3 = st.columns(3)
        corr_track = cc1.selectbox("track_id za oznaciti", track_ids, key="corr_track_select")
        corr_label_choice = cc2.selectbox(
            "Oznaka", ["sudac", "iskljuceno", "igrac (ponisti oznaku)"], key="corr_label_select"
        )
        corr_use_range = cc3.checkbox("Ogranici na vremenski raspon", value=False, key="corr_use_range")
        corr_start_s = None
        corr_end_s = None
        if corr_use_range:
            cr1, cr2 = st.columns(2)
            corr_start_s = float(cr1.number_input("Od (s)", min_value=0.0, value=0.0, key="corr_start_s"))
            corr_end_s = float(cr2.number_input("Do (s)", min_value=0.0, value=float(result.segment_duration_s), key="corr_end_s"))

        if st.button("Spremi korekciju"):
            label_value = "igrac" if corr_label_choice.startswith("igrac") else corr_label_choice
            try:
                correction = corrections.TrackCorrection(
                    run_id=result.run_id,
                    segment_id=pipeline.SEGMENT_ID,
                    track_id=int(corr_track),
                    label=label_value,
                    start_s=corr_start_s,
                    end_s=corr_end_s,
                )
                corrections.append_correction(result.run_dir, correction)
                st.success(f"Korekcija spremljena za track_id={corr_track} ({label_value}).")
                st.rerun()
            except ValueError as exc:
                st.error(f"Korekcija nije valjana: {exc}")

        if not corrections_df.empty:
            st.caption("Postojece korekcije za ovu obradu:")
            st.dataframe(corrections_df, width="stretch")

        # --- Ponovno iscrtavanje videa s korekcijama (bez ponovnog inferencea) ---
        st.subheader("Video s korekcijama")
        excluded_now = bool(effective_df["excluded"].any())
        if not excluded_now:
            st.caption("Nema aktivnih iskljucenja - annotated.mp4 vec prikazuje sve tragove.")
        else:
            st.caption(
                "annotated.mp4 (izvorni zapis obrade) OSTAJE NEPROMIJENJEN. Ovaj gumb cita "
                "izvorne kadrove i vec spremljene detekcije iz tracks.csv (bez ponovnog "
                "pokretanja YOLO/ByteTrack) i pise ZASEBNU datoteku annotated_corrected.mp4 "
                "koja izostavlja oznacene tragove."
            )
            if st.button("Ponovno iscrtaj video s korekcijama"):
                run_meta = {}
                if result.metadata_path and result.metadata_path.exists():
                    run_meta = json.loads(result.metadata_path.read_text(encoding="utf-8"))
                source_for_rerender = Path(run_meta.get("source_video_path", str(video_path)))
                visible_df = effective_df[~effective_df["excluded"]]
                corrected_path = result.run_dir / "annotated_corrected.mp4"
                try:
                    with st.spinner("Ponovno iscrtavanje (bez ponovnog inferencea)..."):
                        rerender.rerender_annotated_video(
                            source_for_rerender, visible_df, result.segment_start_s,
                            result.segment_duration_s, corrected_path,
                        )
                    st.success(f"Korigirani video spremljen: {corrected_path}")
                    corrected_web_path = result.run_dir / "annotated_corrected_web.mp4"
                    try:
                        video_io.transcode_to_browser_mp4(corrected_path, corrected_web_path)
                        st.video(str(corrected_web_path))
                        st.caption("Pregled korigiranog videa (H.264 kopija) - annotated.mp4 iznad je i dalje izvorni, neizmijenjeni prikaz.")
                    except video_io.TranscodeError as exc:
                        st.warning(f"H.264 pregled korigiranog videa nije uspio: {exc}")
                except rerender.RerenderError as exc:
                    st.error(str(exc))
    elif result.status == "success":
        st.info("Nema zabiljezenih track ID-ova u ovom isjecku.")


if __name__ == "__main__":
    main()
