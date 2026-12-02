#!/usr/bin/env python3
"""Download the exact official GGUF used by the independent CPU experiment."""
from pathlib import Path
import hashlib
from urllib.request import urlopen

REVISION = "7c41481f57cb95916b40956ab2f0b139b296d974"
FILENAME = "Qwen3-8B-Q4_K_M.gguf"
SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
URL = f"https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/{REVISION}/{FILENAME}"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    target = Path(__file__).resolve().parents[1] / "models" / FILENAME
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        if checksum(target) != SHA256:
            raise SystemExit("Existing model has a different hash. Preserve/inspect it before downloading again.")
        print("Existing model hash verified:", target)
        return
    partial = target.with_suffix(".partial")
    print("Downloading the pinned 5.03 GB official model file. No API key is needed.", flush=True)
    total = 0
    next_report = 500_000_000
    with urlopen(URL, timeout=90) as response, partial.open("wb") as out:
        for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
            out.write(block)
            total += len(block)
            if total >= next_report:
                print(f"Downloaded {total / 1e9:.2f} GB", flush=True)
                next_report += 500_000_000
    if checksum(partial) != SHA256:
        raise SystemExit("Downloaded model hash mismatch. Partial file retained for inspection; model not activated.")
    partial.replace(target)
    print("Model SHA-256 verified:", target)


if __name__ == "__main__":
    main()
