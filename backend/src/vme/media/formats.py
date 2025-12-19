"""File type identification by content. Extensions are only a hint for folder scans."""

from dataclasses import dataclass
from pathlib import Path

from vme.db.models import MediaKind
from vme.errors import InvalidMediaError

_HEADER_BYTES = 32


@dataclass(frozen=True, slots=True)
class MediaFormat:
    kind: MediaKind
    mime_type: str
    extension: str
    browser_native: bool = True


JPEG = MediaFormat(MediaKind.IMAGE, "image/jpeg", ".jpg")
PNG = MediaFormat(MediaKind.IMAGE, "image/png", ".png")
GIF = MediaFormat(MediaKind.IMAGE, "image/gif", ".gif")
WEBP = MediaFormat(MediaKind.IMAGE, "image/webp", ".webp")
AVIF = MediaFormat(MediaKind.IMAGE, "image/avif", ".avif")
BMP = MediaFormat(MediaKind.IMAGE, "image/bmp", ".bmp")
TIFF = MediaFormat(MediaKind.IMAGE, "image/tiff", ".tiff", browser_native=False)
HEIC = MediaFormat(MediaKind.IMAGE, "image/heic", ".heic", browser_native=False)
MP4 = MediaFormat(MediaKind.VIDEO, "video/mp4", ".mp4")
MOV = MediaFormat(MediaKind.VIDEO, "video/quicktime", ".mov")
WEBM = MediaFormat(MediaKind.VIDEO, "video/webm", ".webm")
MKV = MediaFormat(MediaKind.VIDEO, "video/x-matroska", ".mkv", browser_native=False)
AVI = MediaFormat(MediaKind.VIDEO, "video/x-msvideo", ".avi", browser_native=False)

_BY_MIME = {
    f.mime_type: f for f in (JPEG, PNG, GIF, WEBP, AVIF, BMP, TIFF, HEIC, MP4, MOV, WEBM, MKV, AVI)
}

SCANNED_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
    | {".heic", ".heif", ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi"}
)

_HEIC_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"}


def identify(path: Path) -> MediaFormat:
    with path.open("rb") as handle:
        header = handle.read(_HEADER_BYTES)
        media_format = _from_header(header)
        if media_format is MKV:
            # Matroska and WebM share a signature; the doctype string tells them apart.
            handle.seek(0)
            media_format = WEBM if b"webm" in handle.read(4096) else MKV
    if media_format is None:
        raise InvalidMediaError("Unsupported file type")
    return media_format


def format_for_mime(mime_type: str) -> MediaFormat:
    return _BY_MIME[mime_type]


def _from_header(header: bytes) -> MediaFormat | None:
    if header.startswith(b"\xff\xd8\xff"):
        return JPEG
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return PNG
    if header.startswith((b"GIF87a", b"GIF89a")):
        return GIF
    if header.startswith(b"BM"):
        return BMP
    if header.startswith((b"II*\x00", b"MM\x00*")):
        return TIFF
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return MKV
    if header.startswith(b"RIFF"):
        return {b"WEBP": WEBP, b"AVI ": AVI}.get(header[8:12])
    box = header[4:8]
    if box == b"ftyp":
        brand = header[8:12]
        if brand in _HEIC_BRANDS:
            return HEIC
        if brand in (b"avif", b"avis"):
            return AVIF
        return MOV if brand == b"qt  " else MP4
    if box in (b"moov", b"mdat", b"wide", b"free"):
        return MOV  # Pre-ftyp QuickTime files.
    return None
