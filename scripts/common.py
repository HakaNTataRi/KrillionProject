"""Helpers shared by the benchmark scripts: answer normalization and snapshot loading."""
import csv
import gzip
import hashlib
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TIERS = ["krillion", "deepcut", "rare", "schooler", "tooclever", "plankton"]  # dataset's tier codes, rarest first


def norm(s):
    """Matching key for an answer: case, accents, punctuation and a leading "the" are ignored."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s.replace("&", " and ")).strip()
    return re.sub(r"^the ", "", s)


assert norm("  The Steller's Sea-Eagle ") == norm("steller s sea eagle") == "steller s sea eagle"
assert norm("Pokémon") == "pokemon"


def newest_snapshot():
    return sorted(RAW.glob("krillion-answers_*.csv.gz"))[-1]


def verified(path):
    """Return the snapshot path after checking it against its .sha256 file."""
    expected = Path(str(path) + ".sha256").read_text().split()[0]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"{Path(path).name} does not match its .sha256; re-download it with update_snapshot.py")
    return Path(path)


def prompt_id(date, rnd):
    return f"{date}_r{rnd}"


def daily_rows(path):
    """Yield the daily-dive rows of a snapshot (pack and Unlimited prompts have no dates, so they are skipped)."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] == "daily":
                yield r
