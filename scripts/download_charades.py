"""Download official AllenAI Charades annotations and stream sample/full videos from Charades_v1_480.zip.

Supports two modes:
1. Default (disk-safe HTTP Range streaming): reads only the remote ZIP central directory
   of Charades_v1_480.zip and extracts a curated subset of real 480p videos (~15-30 MB).
2. --full: downloads the complete 16.3 GB Charades_v1_480.zip archive when enough disk
   space is available.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple


CHARADES_VIDEO_ZIP_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
CHARADES_META_ZIP_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARADES_META_DIR = PROJECT_ROOT / "data" / "charades_meta"
CHARADES_VIDEO_DIR = PROJECT_ROOT / "data" / "charades_v1_480"


def _http_range_get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _http_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


class RemoteZipReader:
    """Read individual entries from a remote ZIP over HTTP Range without downloading the archive."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.total_size = _http_content_length(url)
        self.entries: Dict[str, Tuple[int, int, int, int]] = {}  # name -> (method, comp_size, uncomp_size, local_hdr_offset)
        self._load_central_directory()

    def _load_central_directory(self) -> None:
        tail_size = min(65536 + 128, self.total_size)
        tail = _http_range_get(self.url, self.total_size - tail_size, self.total_size - 1)

        # Check for ZIP64 End of Central Directory (required for >4 GB archives)
        z64_idx = tail.rfind(b"PK\x06\x06")
        if z64_idx != -1 and z64_idx + 56 <= len(tail):
            z64 = struct.unpack("<IQHHIIQQQQ", tail[z64_idx : z64_idx + 56])
            cd_size = z64[8]
            cd_offset = z64[9]
        else:
            eocd_idx = tail.rfind(b"PK\x05\x06")
            if eocd_idx == -1:
                raise RuntimeError("Could not locate ZIP End of Central Directory.")
            eocd = tail[eocd_idx : eocd_idx + 22]
            _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", eocd)

        cd_bytes = _http_range_get(self.url, cd_offset, cd_offset + cd_size - 1)
        pos = 0
        while pos + 46 <= len(cd_bytes):
            if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
                break
            hdr = struct.unpack("<IHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])
            method = hdr[4]
            comp_size = hdr[8]
            uncomp_size = hdr[9]
            name_len = hdr[10]
            extra_len = hdr[11]
            comment_len = hdr[12]
            local_offset = hdr[16]
            name_start = pos + 46
            name = cd_bytes[name_start : name_start + name_len].decode("utf-8", errors="replace")

            # Parse ZIP64 extra field (0x0001) when 32-bit fields are 0xFFFFFFFF
            extra = cd_bytes[name_start + name_len : name_start + name_len + extra_len]
            ep = 0
            while ep + 4 <= len(extra):
                eid, esize = struct.unpack("<HH", extra[ep : ep + 4])
                ep += 4
                if eid == 0x0001:
                    edata = extra[ep : ep + esize]
                    eo = 0
                    if uncomp_size == 0xFFFFFFFF and eo + 8 <= len(edata):
                        uncomp_size = struct.unpack("<Q", edata[eo : eo + 8])[0]
                        eo += 8
                    if comp_size == 0xFFFFFFFF and eo + 8 <= len(edata):
                        comp_size = struct.unpack("<Q", edata[eo : eo + 8])[0]
                        eo += 8
                    if local_offset == 0xFFFFFFFF and eo + 8 <= len(edata):
                        local_offset = struct.unpack("<Q", edata[eo : eo + 8])[0]
                    break
                ep += esize

            self.entries[name] = (method, comp_size, uncomp_size, local_offset)
            pos += 46 + name_len + extra_len + comment_len

    def extract_file(self, entry_name: str, dest_path: Path) -> Path:
        method, comp_size, _, local_offset = self.entries[entry_name]
        # Fetch local header + compressed payload (+ small extra-field margin)
        raw = _http_range_get(self.url, local_offset, local_offset + 512 + comp_size)
        if raw[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Invalid local file header for {entry_name}")
        _, _, _, _, _, _, _, _, _, fname_len, extra_len = struct.unpack("<IHHHHHIIIHH", raw[:30])
        data_start = 30 + fname_len + extra_len
        payload = raw[data_start : data_start + comp_size]

        if method == 0:
            data = payload
        elif method == 8:
            data = zlib.decompress(payload, -zlib.MAX_WBITS)
        else:
            raise RuntimeError(f"Unsupported ZIP compression method: {method}")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return dest_path


def download_annotations(meta_dir: Path = CHARADES_META_DIR) -> List[Dict[str, str]]:
    """Download official Charades.zip (3.5 MB) and parse test/train video metadata."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    zip_path = meta_dir / "Charades.zip"
    if not zip_path.exists():
        print(f"Downloading annotations: {CHARADES_META_ZIP_URL}")
        with urllib.request.urlopen(CHARADES_META_ZIP_URL, timeout=60) as resp, zip_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(meta_dir)

    records: List[Dict[str, str]] = []
    for csv_name in ("Charades/Charades_v1_test.csv", "Charades/Charades_v1_train.csv"):
        csv_path = meta_dir / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(row)
    return records


def select_charades_videos(records: List[Dict[str, str]], limit: int = 8) -> List[Dict[str, str]]:
    """Pick a balanced mix of bag/carrying videos and distractor videos."""
    bag_hits: List[Dict[str, str]] = []
    other_hits: List[Dict[str, str]] = []

    for r in records:
        desc = (r.get("descriptions") or "").lower()
        vid = (r.get("id") or "").strip()
        if not vid:
            continue
        if any(k in desc for k in ("bag", "backpack", "purse", "suitcase", "jacket", "coat")):
            bag_hits.append(r)
        elif any(k in desc for k in ("walk", "stand", "person", "door")):
            other_hits.append(r)

    n_bag = max(1, (limit * 2) // 3)
    selected = bag_hits[:n_bag] + other_hits[: max(0, limit - n_bag)]
    return selected[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="AllenAI Charades_v1_480.zip dataset helper")
    parser.add_argument("--limit", type=int, default=8, help="Number of 480p videos to stream via HTTP Range")
    parser.add_argument("--full", action="store_true", help="Download full 16.3 GB Charades_v1_480.zip")
    args = parser.parse_args()

    records = download_annotations(CHARADES_META_DIR)
    print(f"Loaded {len(records)} official Charades metadata records.")

    CHARADES_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    if args.full:
        free_gb = shutil.disk_usage(CHARADES_VIDEO_DIR).free / (1024 ** 3)
        if free_gb < 20.0:
            raise SystemExit(
                f"Insufficient disk space ({free_gb:.2f} GB free). Need >= 20 GB for full Charades_v1_480.zip."
            )
        full_zip = CHARADES_VIDEO_DIR / "Charades_v1_480.zip"
        print(f"Downloading full archive to {full_zip}...")
        with urllib.request.urlopen(CHARADES_VIDEO_ZIP_URL, timeout=120) as resp, full_zip.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(full_zip, "r") as zf:
            zf.extractall(CHARADES_VIDEO_DIR)
        print("Full extraction complete.")
        return

    selected = select_charades_videos(records, limit=args.limit)
    print(f"Reading remote ZIP index of {CHARADES_VIDEO_ZIP_URL}...")
    rz = RemoteZipReader(CHARADES_VIDEO_ZIP_URL)
    print(f"Remote archive contains {len(rz.entries)} entries.")

    manifest = []
    for row in selected:
        vid = row["id"].strip()
        entry_candidates = [f"Charades_v1_480/{vid}.mp4", f"{vid}.mp4"]
        matched_entry = next((c for c in entry_candidates if c in rz.entries), None)
        if not matched_entry:
            continue
        dest = CHARADES_VIDEO_DIR / f"{vid}.mp4"
        if not dest.exists():
            print(f"Streaming {matched_entry} -> {dest.name}")
            rz.extract_file(matched_entry, dest)
        manifest.append(
            {
                "id": vid,
                "file": str(dest),
                "descriptions": row.get("descriptions", ""),
                "length": row.get("length", ""),
                "scene": row.get("scene", ""),
            }
        )

    manifest_path = CHARADES_VIDEO_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(manifest)} Charades 480p videos and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
