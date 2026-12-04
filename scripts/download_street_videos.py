"""Download 11 open-source real street, pedestrian, and crowd surveillance videos."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STREET_DIR = PROJECT_ROOT / "data" / "street_cameras"

STREET_SOURCES: Dict[str, str] = {
    "Street_01_TownCentre_CCTV.avi": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi",
    "Street_02_Pedestrian_Corridor.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4",
    "Street_03_Outdoor_Traffic_Pedestrians.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4",
    "Street_04_Walking_Pedestrians.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/face-demographics-walking.mp4",
    "Street_05_Walking_Pause.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/face-demographics-walking-and-pause.mp4",
    "Street_06_Pedestrian_Single.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/one-by-one-person-detection.mp4",
    "Street_07_Store_Aisle_Crowd.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/store-aisle-detection.mp4",
    "Street_08_Classroom_Crowd.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/classroom.mp4",
    "Street_09_Worker_Zone.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/worker-zone-detection.mp4",
    "Street_10_Crowd_Analytics.mp4": "https://raw.githubusercontent.com/fadil013/crowd-analytics-cv/main/outputs/output2.mp4",
    "Street_11_Head_Pose_Pedestrians.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/head-pose-face-detection-female-and-male.mp4",
}


def download_street_samples(dest_dir: Path = STREET_DIR) -> List[Path]:
    """Download 11 real street and crowd surveillance videos (~111 MB total)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Path] = []
    for filename, url in STREET_SOURCES.items():
        target = dest_dir / filename
        if not target.exists() or target.stat().st_size == 0:
            print(f"Downloading {filename} ...")
            with urllib.request.urlopen(url, timeout=120) as resp, target.open("wb") as out:
                shutil.copyfileobj(resp, out)
        downloaded.append(target)
    return downloaded


if __name__ == "__main__":
    files = download_street_samples()
    print(f"Total street/crowd videos ready: {len(files)}")
    for f in files:
        mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name} ({mb:.2f} MB)")
