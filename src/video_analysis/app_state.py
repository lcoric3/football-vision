"""Male, testabilne pomocne funkcije za stanje Streamlit sucelja.

Drzimo ih izvan `video_app.py` da se ponasanje (putanje, vezanje rezultata
uz tocno odredjenu snimku, spremanje uploada) moze provjeriti unit testovima
bez pokretanja Streamlita.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")


def normalize_local_path(raw: str | None, base_dir: Path | None = None) -> Path:
    """Pretvori korisnicki unos u putanju.

    Prihvaca razmake, okolne navodnike (Windows "Copy as path" dodaje
    dvostruke navodnike), `~` i relativne putanje (relativno na `base_dir`,
    npr. korijen projekta).
    """
    if raw is None:
        raise ValueError("Putanja nije zadana.")
    text = raw.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if not text:
        raise ValueError("Putanja je prazna.")
    path = Path(text).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path


@dataclass(frozen=True)
class VideoFingerprint:
    """Identitet snimke za koju je obrada pokrenuta (putanja + velicina + vrijeme izmjene)."""

    path: str
    size_bytes: int
    mtime_ns: int

    @classmethod
    def of(cls, path: str | Path) -> "VideoFingerprint":
        p = Path(path).resolve()
        st = p.stat()
        return cls(str(p), int(st.st_size), int(st.st_mtime_ns))


def result_belongs_to(result_fingerprint: VideoFingerprint | None, current: VideoFingerprint | None) -> bool:
    """Smiju li se spremljeni rezultati prikazati uz trenutno odabranu snimku."""
    return result_fingerprint is not None and current is not None and result_fingerprint == current


def content_digest(data: bytes | memoryview, length: int = 12) -> str:
    return hashlib.sha256(data).hexdigest()[:length]


def upload_destination(uploads_dir: Path, original_name: str, digest: str) -> Path:
    """Jedinstveno ime za upload: <ime>_<sha256 prefiks>.mp4.

    Dva razlicita uploada istog imena dobivaju razlicite datoteke (ne
    prepisuju jedan drugog ni postojecu snimku u data/videos/), a isti
    sadrzaj se ne zapisuje dvaput.
    """
    stem = _SAFE_STEM.sub("_", Path(original_name).stem).strip("._") or "upload"
    suffix = Path(original_name).suffix.lower() or ".mp4"
    return Path(uploads_dir) / f"{stem}_{digest}{suffix}"


def save_upload(uploads_dir: Path, original_name: str, data: bytes | memoryview) -> Path:
    """Spremi upload ako vec ne postoji isti sadrzaj; vrati putanju."""
    digest = content_digest(data)
    dest = upload_destination(uploads_dir, original_name, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != len(data):
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            f.write(data)
        tmp.replace(dest)
    return dest
