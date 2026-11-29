"""Pull the newest Krillion answers dataset from GitHub and freeze it as a new snapshot in data/raw/.

Source: https://github.com/Microhx/krillion-answers (unofficial; the game content belongs to Krillion's
owner, see DATA-NOTICE.md). We only download from GitHub; we never touch krillion.io or fan sites.

Run:  python scripts/update_snapshot.py
Safe to run any number of times: it never modifies or overwrites an existing snapshot.
"""
import csv
import gzip
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO = "Microhx/krillion-answers"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HEADERS = {"User-Agent": "CS571-krillion-benchmark/0.1 (university course project; daily snapshot)"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return r.read()


def counts(path):
    """Number of accepted answers per prompt, keyed by (mode, game_id, round)."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return Counter((r["mode"], r["game_id"], r["round"]) for r in csv.DictReader(f))


def diff(old, new):
    """Prompts that are new, gone, or whose answer count changed between two snapshots."""
    added = sorted(k for k in new if k not in old)
    removed = sorted(k for k in old if k not in new)
    changed = sorted((k, old[k], new[k]) for k in new if k in old and old[k] != new[k])
    return added, removed, changed


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    commit = json.loads(get(f"https://api.github.com/repos/{REPO}/commits/main"))["sha"]
    base = f"https://raw.githubusercontent.com/{REPO}/{commit}/"  # every file from the same commit
    manifest = json.loads(get(base + "data/manifest.json"))
    expected = manifest["files"]["csv_gz"]["sha256"]

    snaps = sorted(RAW.glob("krillion-answers_*.csv.gz"))  # names start with a UTC timestamp, so this is oldest -> newest
    known = {Path(str(p) + ".sha256").read_text().split()[0] for p in snaps}
    if expected in known:
        print(f"already up to date (source commit {commit[:7]}, generated {manifest['generated_at']})")
        return

    data = get(base + "data/krillion-answers.csv.gz")
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        sys.exit(f"downloaded file hash {got} does not match manifest {expected}; nothing saved")

    stamp = manifest["generated_at"][:19].replace("-", "").replace(":", "")  # e.g. 20261119T052602
    out = RAW / f"krillion-answers_{stamp}Z_{commit[:7]}.csv.gz"
    if out.exists():
        sys.exit(f"{out.name} already exists; refusing to overwrite")
    # Write the hash first and the data via a temp file, so a crash never leaves a snapshot without its hash.
    Path(str(out) + ".sha256").write_text(f"{got}  {out.name}\n", newline="\n")  # LF so `sha256sum -c` can read it
    tmp = Path(str(out) + ".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    Path(str(out).replace(".csv.gz", ".manifest.json")).write_text(json.dumps(manifest | {"source_commit": commit}, indent=2))
    (RAW / "DATA-NOTICE.md").write_bytes(get(base + "DATA-NOTICE.md"))  # the notice must travel with the data
    print(f"new snapshot: {out.name} ({manifest['totals']['prompts']} prompts, {manifest['totals']['answers']:,} answers)")

    if not snaps:
        return
    added, removed, changed = diff(counts(snaps[-1]), counts(out))
    print(f"compared with {snaps[-1].name}:")
    for mode, game, rnd in added:
        print(f"  added    {mode} {game} round {rnd}")
    for mode, game, rnd in removed:
        print(f"  REMOVED  {mode} {game} round {rnd}")
    for (mode, game, rnd), a, b in changed:
        print(f"  changed  {mode} {game} round {rnd}: {a} -> {b} answers")
    if not (added or removed or changed):
        print("  no prompt-level changes (answer text may still differ)")


if __name__ == "__main__":
    # Self-check of the comparison logic before touching the network.
    assert diff(Counter({"a": 1, "b": 2}), Counter({"b": 3, "c": 1})) == (["c"], ["a"], [("b", 2, 3)])
    main()
