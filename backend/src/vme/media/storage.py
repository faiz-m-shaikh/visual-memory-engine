"""Files the application derives or owns, addressed by database id."""

import shutil
from pathlib import Path

from vme.config import DataPaths
from vme.db.models import Media
from vme.errors import InvalidMediaError


class MediaStorage:
    def __init__(self, paths: DataPaths) -> None:
        self._paths = paths

    def original(self, content_hash: str, extension: str) -> Path:
        return self._paths.originals / content_hash[:2] / f"{content_hash}{extension}"

    def thumbnail(self, frame_id: int) -> Path:
        return self._sharded(self._paths.thumbnails, frame_id, ".webp")

    def video_frame(self, frame_id: int) -> Path:
        return self._sharded(self._paths.frames, frame_id, ".jpg")

    def preview(self, frame_id: int) -> Path:
        return self._sharded(self._paths.previews, frame_id, ".jpg")

    def adopt_original(self, incoming: Path, content_hash: str, extension: str) -> Path:
        target = self.original(content_hash, extension)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(incoming, target)
        return target

    def discard_frames(self, frame_ids: list[int]) -> None:
        for frame_id in frame_ids:
            self.thumbnail(frame_id).unlink(missing_ok=True)
            self.video_frame(frame_id).unlink(missing_ok=True)
            self.preview(frame_id).unlink(missing_ok=True)

    def usage(self) -> dict[str, int]:
        """Bytes on disk per category."""
        database = self._paths.database
        return {
            "originals": _tree_size(self._paths.originals),
            "frames": _tree_size(self._paths.frames),
            "thumbnails": _tree_size(self._paths.thumbnails) + _tree_size(self._paths.previews),
            "indexes": _tree_size(self._paths.indexes),
            "models": _tree_size(self._paths.models),
            "database": sum(
                f.stat().st_size for f in database.parent.glob(f"{database.name}*") if f.is_file()
            ),
        }

    @staticmethod
    def _sharded(root: Path, frame_id: int, suffix: str) -> Path:
        return root / f"{frame_id // 1000:04d}" / f"{frame_id}{suffix}"


def available_path(media: Media) -> Path:
    """The first of the media's known files that still exists."""
    for source in media.sources:
        path = Path(source.path)
        if path.is_file():
            return path
    raise InvalidMediaError("The original file has been moved or deleted")


def _tree_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
