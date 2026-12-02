"""Build the deterministic ProjectDL training code archive for Kaggle."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path


def build_training_code_archive(
    repo_root: Path,
    output_path: Path | None = None,
) -> tuple[Path, str]:
    """Package ``src/speech_restore`` and ``configs`` into a deterministic ZIP archive."""
    if output_path is None:
        output_path = repo_root / "artifacts" / "projectdl_training_code_latest.zip"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    src_root = repo_root / "src" / "speech_restore"
    cfg_root = repo_root / "configs"
    if not src_root.is_dir() or not cfg_root.is_dir():
        raise FileNotFoundError(f"Expected {src_root} and {cfg_root} to exist")

    entries: list[tuple[Path, str]] = []
    for file_path in sorted(src_root.rglob("*.py")):
        if "__pycache__" in file_path.parts:
            continue
        arcname = file_path.relative_to(repo_root / "src").as_posix()
        entries.append((file_path, arcname))
    for file_path in sorted(cfg_root.rglob("*.json")):
        arcname = file_path.relative_to(repo_root).as_posix()
        entries.append((file_path, arcname))

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path, arcname in entries:
            info = zipfile.ZipInfo(arcname, date_time=(2026, 10, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, file_path.read_bytes())

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return output_path, sha256


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    archive_path, digest = build_training_code_archive(root)
    print(f"Created {archive_path} (SHA-256: {digest})")
