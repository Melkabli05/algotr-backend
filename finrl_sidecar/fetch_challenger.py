"""Opt-in downloads at reviewed revisions, never part of API startup."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

# Exact revisions and registry-compatible hashes verified on 2026-12-25.
PINNED = {
    "chronos-3-tiny": (
        "amazon/chronos-3-tiny",
        "54f1ce6f9b179e4d276c025ba91ccb17c93df235",
        "28266b177b50f117cfb1db951aee64b5ddf5cee59d2833e6e5d175b84ec18424",
    ),
    "chronos-3-mini": (
        "amazon/chronos-3-mini",
        "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f",
        "8f105ac6bfaff83758ac504aedf3d95ea2acb43dea6e2658985c4512bed5c95c",
    ),
    "chronos-3-small": (
        "amazon/chronos-3-small",
        "970fce788f2d59b637d65c748afc6e6ee580a14c",
        "afd6bceaeaee9a9fb40c145d151a0965f7df979c2d4fbe9376f96a38fd0ea8d0",
    ),
    "timesfm-2.5": (
        "google/timesfm-2.5-200m-transformers",
        "5a9806b9b291fad9233b5249d88263f1846304d3",
        "999399543181d710f65e94b3d43c4524e9e9ad430a3dcfa1e46806fb27e2fdda",
    ),
    "modernbert-events": (
        "answerdotai/ModernBERT-base",
        "8949b909ec900327062f0ebf497f51aef5e6f0c8",
        "681af998bfd48cfdc6d1bed776e8dc102bc90dcf2a1e4f521f72bb1ca2ab62fc",
    ),
}


def artifact_hash(folder: Path) -> str:
    """Same digest format as host registry, streaming individual files."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and not any(part.startswith(".") for part in relative.parts):
            digest.update(str(relative).encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def fetch(model: str, folder: Path) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    repo, revision, expected = PINNED[model]
    folder = folder.resolve()
    if folder.exists():
        if not folder.is_dir() or artifact_hash(folder) != expected:
            raise ValueError("Existing artifact differs from pinned digest; use a fresh directory")
    else:
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staging = Path(tmp) / "model"
            snapshot_download(
                repo,
                revision=revision,
                local_dir=staging,
                allow_patterns=["*.json", "*.safetensors"],
            )
            if artifact_hash(staging) != expected:
                raise ValueError("Downloaded model digest does not match pinned artifact")
            staging.rename(folder)
    return {
        "model": model,
        "model_path": str(folder),
        "artifact_revision": revision,
        "artifact_sha256": expected,
        "artifact_cutoff": "2026-12-25",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(PINNED))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(fetch(args.model, args.folder), indent=2) + "\n")
