"""Download and extract the official OPIXray dataset from Google Drive."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OPIXRAY_GDRIVE_ID, RAW_DATA_DIR


def download_from_gdrive(output_dir: Path, file_id: str, max_attempts: int = 20) -> Path:
    import time
    import gdown

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "OPIXray.zip"

    if archive_path.exists() and archive_path.stat().st_size > 2_000_000_000:
        print(f"[INFO] Existing complete archive found ({archive_path.stat().st_size / 1e9:.2f} GB): {archive_path}")
        return archive_path

    for attempt in range(1, max_attempts + 1):
        print(f"[INFO] Downloading OPIXray dataset from Google Drive (id={file_id}, attempt {attempt}/{max_attempts})...")
        try:
            downloaded = gdown.download(id=file_id, output=str(archive_path), quiet=False, resume=True)
            if downloaded and Path(downloaded).exists():
                return Path(downloaded)
        except Exception as exc:
            print(f"[WARN] Download interrupted on attempt {attempt}: {exc}")
            if attempt < max_attempts:
                print("[INFO] Resuming in 5 seconds...")
                time.sleep(5)

    raise RuntimeError(
        "Google Drive download failed after retries. "
        "You can manually download OPIXray.zip from:\n"
        f"  https://drive.google.com/file/d/{file_id}/view?usp=sharing\n"
        f"and place it at: {archive_path}"
    )


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    print(f"[INFO] Extracting {archive_path.name} into {extract_dir} ...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.namelist()
        print(f"[INFO] Archive contains {len(members)} entries.")
        zf.extractall(extract_dir)
    print("[INFO] Extraction complete.")


def inspect_directory(root: Path, max_depth: int = 3) -> None:
    print(f"\n[INFO] Directory structure under {root} (max_depth={max_depth}):")
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if len(rel.parts) > max_depth:
            continue
        if path.is_dir():
            file_count = sum(1 for _ in path.iterdir())
            print(f"  {'  ' * (len(rel.parts) - 1)}[DIR] {rel.name}/ ({file_count} items)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract OPIXray dataset.")
    parser.add_argument("--archive", type=Path, default=None, help="Path to already-downloaded OPIXray zip.")
    parser.add_argument("--skip-extract", action="store_true", help="Only download without extracting.")
    args = parser.parse_args()

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    extract_dir = RAW_DATA_DIR / "extracted"

    archive_path = args.archive if args.archive else download_from_gdrive(RAW_DATA_DIR, OPIXRAY_GDRIVE_ID)

    if not args.skip_extract:
        extract_dir.mkdir(parents=True, exist_ok=True)
        extract_archive(archive_path, extract_dir)
        inspect_directory(extract_dir)


if __name__ == "__main__":
    main()
