"""Download the Beijing multi-site air quality dataset.

Primary source : Kaggle mirror of the UCI PRSA dataset (12 stations, 2013-03..2017-02).
Fallback source: UCI archive (same data).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

from .config import DATA_RAW, KAGGLE_URL, UCI_URL


def existing_csvs() -> list[Path]:
    return sorted(DATA_RAW.glob("PRSA_Data_*.csv"))


def _extract_csvs(content: bytes) -> int:
    extracted = 0
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX") or not name.lower().endswith(".csv"):
                continue
            target = DATA_RAW / Path(name).name
            if not target.exists():
                target.write_bytes(zf.read(info))
                extracted += 1
    return extracted


def download(force: bool = False) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if not force and len(existing_csvs()) >= 12:
        print(f"[download] {len(existing_csvs())} csv files already present, skipping")
        return

    errors: list[str] = []
    for source, url in (("kaggle", KAGGLE_URL), ("uci", UCI_URL)):
        try:
            print(f"[download] {source}: {url}")
            resp = requests.get(url, timeout=180)
            resp.raise_for_status()
            n = _extract_csvs(resp.content)
            print(f"[download] extracted {n} new csv files from {source}")
            if len(existing_csvs()) >= 12:
                return
        except Exception as exc:  # noqa: BLE001 - report and try the fallback
            errors.append(f"{source}: {exc}")
            print(f"[download] {source} failed: {exc}")

    raise RuntimeError("could not download the dataset\n" + "\n".join(errors))


if __name__ == "__main__":
    download()
