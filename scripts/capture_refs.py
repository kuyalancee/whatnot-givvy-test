"""Interactive calibration helper to capture 1:1 native ADB templates into refs/native/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adb_client import AdbClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture 1:1 native ADB reference crops into refs/native/")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--name",
        choices=["gift_glyph", "check_glyph", "full_screen"],
        required=True,
        help="Template name to capture",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bs = cfg["bluestacks"]
    adb = AdbClient(bs["adb_path"], bs["adb_serial"])
    adb.ensure_connected()
    size = adb.get_screen_size()
    frame = adb.screencap()

    out_dir = Path(cfg["vision"].get("native_refs_dir", "refs/native"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.txt").write_text(f"viewport_width={size.width}\nviewport_height={size.height}\n", encoding="utf-8")

    if args.name == "full_screen":
        out_path = out_dir / "native_full_screen.png"
        cv2.imwrite(str(out_path), frame)
        print(f"Saved full native frame ({size.width}x{size.height}) to {out_path}")
        return

    print(f"Select ONLY the {args.name} icon glyph (tight crop) and press ENTER/SPACE. Press C to cancel.")
    win = f"Crop {args.name}"
    x, y, w, h = cv2.selectROI(win, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(win)
    if w <= 0 or h <= 0:
        print("Selection cancelled.")
        return

    crop = frame[y : y + h, x : x + w]
    out_path = out_dir / f"{args.name}.png"
    cv2.imwrite(str(out_path), crop)
    print(f"Saved {args.name} ({w}x{h}) to {out_path}")


if __name__ == "__main__":
    main()
