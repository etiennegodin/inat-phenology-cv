from __future__ import annotations

import re
import time
from pathlib import Path

_PHOTO_FILE = re.compile(r"([0-9]+)\.(jpg|jpeg|png)")
_PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")


class PhotoCache:
    """A reusable image cache with age- and size-based eviction."""

    def __init__(
        self,
        directory: str | Path,
        max_bytes: int,
        max_age_seconds: int,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("Photo cache max_bytes must be positive.")
        if max_age_seconds <= 0:
            raise ValueError("Photo cache max_age_seconds must be positive.")

        self.directory = Path(directory)
        self.max_bytes = max_bytes
        self.max_age_seconds = max_age_seconds
        self.directory.mkdir(parents=True, exist_ok=True)

    def find_photo(self, photo_id: int) -> Path | None:
        for extension in _PHOTO_EXTENSIONS:
            path = self.directory / f"{photo_id}{extension}"
            if path.is_file() and not path.is_symlink():
                return path
        return None

    def prune(
        self,
        now: float | None = None,
        protected_photo_ids: set[int] | None = None,
    ) -> list[int]:
        """Remove expired photos, then evict oldest files until within the cap."""
        current_time = time.time() if now is None else now
        protected_photo_ids = protected_photo_ids or set()
        files = self._photo_files()
        removed_ids: list[int] = []
        remaining: list[tuple[Path, int, float]] = []

        for path in files:
            stat = path.stat()
            photo_id = int(_PHOTO_FILE.fullmatch(path.name).group(1))
            if (
                photo_id not in protected_photo_ids
                and current_time - stat.st_mtime > self.max_age_seconds
            ):
                path.unlink()
                removed_ids.append(photo_id)
            else:
                remaining.append((path, stat.st_size, stat.st_mtime))

        total_bytes = sum(size for _, size, _ in remaining)
        eviction_candidates = sorted(
            (
                item
                for item in remaining
                if int(_PHOTO_FILE.fullmatch(item[0].name).group(1))
                not in protected_photo_ids
            ),
            key=lambda item: item[2],
        )
        for path, size, _ in eviction_candidates:
            if total_bytes <= self.max_bytes:
                break
            path.unlink()
            total_bytes -= size
            removed_ids.append(int(_PHOTO_FILE.fullmatch(path.name).group(1)))

        return removed_ids

    def _photo_files(self) -> list[Path]:
        return [
            path
            for path in self.directory.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and _PHOTO_FILE.fullmatch(path.name) is not None
        ]
