"""
Fetch the ONNX recognition + gender/age models into ./models (no `insightface`
package needed - it requires a C++ compiler on Windows; we only need its weights).

  python tools/download_models.py            # buffalo_l: ResNet-50 ArcFace (best accuracy, GPU)
  python tools/download_models.py --pack s   # buffalo_s: MobileFaceNet (~10x faster on CPU)

Note: InsightFace's pretrained models are released for non-commercial research use.
For a commercial product, train or license a recognizer (see docs/INTERVIEW_GUIDE.md).
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_{}.zip"
WANTED = {"l": ["w600k_r50.onnx", "genderage.onnx"], "s": ["w600k_mbf.onnx", "genderage.onnx"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", choices=["l", "s"], default="l")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = WANTED[args.pack]
    if all((out / w).exists() for w in wanted):
        print("Models already present:", ", ".join(wanted))
        return 0
    url = URL.format(args.pack)
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as r:
        total = int(r.headers.get("Content-Length", 0))
        buf, done = io.BytesIO(), 0
        while chunk := r.read(1 << 20):
            buf.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%}", end="", flush=True)
    print()
    with zipfile.ZipFile(buf) as z:
        for name in z.namelist():
            base = Path(name).name
            if base in wanted:
                (out / base).write_bytes(z.read(name))
                print("  saved", out / base)
    if not (out / "yolov8n-face.pt").exists():
        print("WARNING: models/yolov8n-face.pt is missing (it ships with the repo).", file=sys.stderr)
    if args.pack == "s":
        print("Set recognition.model: models/w600k_mbf.onnx in configs/default.yaml to use it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
