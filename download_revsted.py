"""Download and checksum the public ReV-StED dataset from Zenodo."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

RECORD_ID = "15270060"
API = f"https://zenodo.org/api/records/{RECORD_ID}"
DEFAULT_DIR = Path(__file__).resolve().parent / "data" / "raw"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--force", action="store_true", help="redownload files even when their checksums match")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(API, headers={"User-Agent": "f1-data-projects/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.load(response)
    files = [item for item in record["files"]
             if item["key"].endswith(".csv") or item["key"].endswith(".xlsx")]
    expected = {f"Recording_{index}_ReVSTED.csv" for index in range(1, 8)}
    returned_csvs = {item["key"] for item in files if item["key"].endswith(".csv")}
    if returned_csvs != expected:
        raise RuntimeError(f"Zenodo file list mismatch: expected {sorted(expected)}, received {sorted(returned_csvs)}")

    for item in files:
        path = args.output_dir / item["key"]
        expected_size = int(item["size"])
        expected_md5 = item["checksum"].split(":", 1)[-1]
        if path.exists() and not args.force:
            if path.stat().st_size == expected_size and md5(path) == expected_md5:
                print(f"Verified existing {path.name}")
                continue
            raise RuntimeError(f"Existing file failed Zenodo size/MD5 check: {path}; rerun with --force")
        url = item["links"]["self"]
        request = urllib.request.Request(url, headers={"User-Agent": "f1-data-projects/1.0"})
        temporary = path.with_suffix(path.suffix + ".part")
        digest = hashlib.md5()
        count = 0
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
            if count != expected_size or digest.hexdigest() != expected_md5:
                raise RuntimeError(f"Checksum mismatch for {item['key']}: size={count}, md5={digest.hexdigest()}")
            temporary.replace(path)
            print(f"Downloaded and verified {path.name} ({count:,} bytes)")
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    main()
