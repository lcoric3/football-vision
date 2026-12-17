"""Rucne korekcije (npr. "ovo je sudac, ne igrac") po track ID-u, odvojene od tracks.csv.

Korekcija se veze uz run_id + segment_id + track_id (uz opcionalni vremenski
raspon), NIKAD globalno uz sam broj ID-a - track ID-ovi nisu stabilni izmedju
obrada (vidi docs/video_analysis.md, odjeljak 7). Sprema se u zaseban
`corrections.csv` unutar run mape; `tracks.csv` (izvorni zapis obrade) se
nikad ne mijenja.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CORRECTIONS_FILENAME = "corrections.csv"

# "sudac" / "iskljuceno" iskljucuju trag iz zadanog prikaza (tablica, graf,
# re-renderirani video). "igrac" ponistava prethodnu oznaku za taj track_id
# (npr. ako je korisnik pogresno kliknuo) - ne izbacuje nista.
VALID_LABELS = ("sudac", "iskljuceno", "igrac")

CORRECTIONS_COLUMNS = [
    "run_id",
    "segment_id",
    "track_id",
    "label",
    "start_s",
    "end_s",
    "created_at",
    "note",
]


@dataclass(frozen=True)
class TrackCorrection:
    run_id: str
    segment_id: str
    track_id: int
    label: str  # jedna od VALID_LABELS
    start_s: float | None = None  # None = vrijedi za citavu obradu tog track_id-a
    end_s: float | None = None
    created_at: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.label not in VALID_LABELS:
            raise ValueError(f"Nepoznata oznaka korekcije: {self.label!r} (ocekivano jedno od {VALID_LABELS})")
        if self.start_s is not None and self.end_s is not None and self.start_s > self.end_s:
            raise ValueError(f"start_s ({self.start_s}) je nakon end_s ({self.end_s}).")


def corrections_path(run_dir: Path) -> Path:
    return run_dir / CORRECTIONS_FILENAME


def load_corrections(run_dir: Path) -> pd.DataFrame:
    """Ucitaj sve korekcije za ovu obradu. Prazan DataFrame ako datoteka ne postoji."""
    path = corrections_path(run_dir)
    if not path.exists():
        return pd.DataFrame(columns=CORRECTIONS_COLUMNS)
    return pd.read_csv(path)


def append_correction(run_dir: Path, correction: TrackCorrection) -> pd.DataFrame:
    """Dodaj jednu korekciju (append, ne prepisivanje) i vrati azurirani DataFrame.

    Ne validira duplikate - noviji redak za isti track_id/raspon jednostavno
    ima prednost pri primjeni (`apply_corrections` uzima zadnji upis).
    """
    existing = load_corrections(run_dir)
    row = asdict(correction)
    if not row["created_at"]:
        row["created_at"] = datetime.now(timezone.utc).isoformat()
    updated = pd.concat([existing, pd.DataFrame([row], columns=CORRECTIONS_COLUMNS)], ignore_index=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    updated.to_csv(corrections_path(run_dir), index=False)
    return updated


def apply_corrections(tracks_df: pd.DataFrame, corrections_df: pd.DataFrame) -> pd.DataFrame:
    """Vrati POGLED na `tracks_df` s dodanim `excluded`/`exclusion_reason` stupcima.

    Korekcija se primjenjuje samo na retke istog `run_id`/`segment_id` (ako
    `tracks_df` ima te stupce), nikad samo po broju ID-a.
    Ne mijenja `tracks_df` na mjestu (vraca kopiju). Za svaki track_id se
    korekcije primjenjuju redom upisa (kasniji upis nadjacava raniji za
    isti track_id/vremenski raspon) - zadnja oznaka "igrac" ponistava
    prethodno "sudac"/"iskljuceno" za taj isti raspon.
    """
    result = tracks_df.copy()
    result["excluded"] = False
    result["exclusion_reason"] = None

    if corrections_df.empty:
        return result

    for _, corr in corrections_df.iterrows():
        track_mask = result["track_id"] == corr["track_id"]
        # Isti broj ID-a u drugoj obradi/segmentu je DRUGA osoba - korekcija
        # vrijedi samo za svoj run_id + segment_id.
        for key in ("run_id", "segment_id"):
            if key in result.columns and pd.notna(corr.get(key)):
                track_mask &= result[key].astype(str) == str(corr[key])
        if pd.notna(corr.get("start_s")):
            track_mask &= result["timestamp_s"] >= float(corr["start_s"])
        if pd.notna(corr.get("end_s")):
            track_mask &= result["timestamp_s"] <= float(corr["end_s"])

        if corr["label"] == "igrac":
            result.loc[track_mask, "excluded"] = False
            result.loc[track_mask, "exclusion_reason"] = None
        else:
            result.loc[track_mask, "excluded"] = True
            result.loc[track_mask, "exclusion_reason"] = corr["label"]

    return result
