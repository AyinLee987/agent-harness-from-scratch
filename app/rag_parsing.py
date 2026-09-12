"""Route bounded local files through explicit parsers before corpus publication."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from agent.rag.parsing.assets import AssetStore
from agent.rag.parsing.base import ParserRegistry
from agent.rag.parsing.local import LocalTextParser, PypdfParser
from agent.rag.parsing.models import ParsedDocument

from .parsing_config import ParsingConfig


def build_parser_registry(config: ParsingConfig, *, transport=None) -> ParserRegistry:
    text_parser = LocalTextParser(limits=config.limits)
    parsers = {"text/plain": text_parser, "text/markdown": text_parser}
    if config.pdf_parser == "pypdf":
        parsers["application/pdf"] = PypdfParser(limits=config.limits)
    for family, settings, types in (
        ("image", config.image, ("image/png", "image/jpeg", "image/webp")),
        ("audio", config.audio, ("audio/wav", "audio/mpeg", "audio/mp4", "audio/flac", "audio/ogg")),
    ):
        if settings.provider == "disabled":
            continue
        limits = config.image_limits if family == "image" else config.limits
        if settings.provider == "paddleocr":
            from agent.rag.parsing.paddle import PaddleOCRParser
            parser = PaddleOCRParser(
                settings.base_url, settings.api_key, model=settings.model,
                allow_remote=config.allow_remote, limits=limits, transport=transport,
                options=settings.options,
            )
            parsers.update({media_type: parser for media_type in types})
            continue
        from agent.rag.parsing.remote import HTTPDocumentParser

        parser = HTTPDocumentParser(
            settings.base_url, settings.api_key, media_type_family=family,
            endpoint=settings.endpoint, allow_remote=config.allow_remote,
            model=settings.model, limits=limits, transport=transport,
        )
        parsers.update({media_type: parser for media_type in types})
    return ParserRegistry(parsers)


def detect_media_type(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        data.decode("utf-8-sig")
        if b"\x00" in data:
            raise ValueError("Text input contains binary NUL bytes.")
        return "text/markdown" if suffix == ".md" else "text/plain"
    tests = {
        ".pdf": ("application/pdf", b"%PDF-" in data[:1024]),
        ".png": ("image/png", data.startswith(b"\x89PNG\r\n\x1a\n")),
        ".jpg": ("image/jpeg", data.startswith(b"\xff\xd8\xff")),
        ".jpeg": ("image/jpeg", data.startswith(b"\xff\xd8\xff")),
        ".webp": ("image/webp", data[:4] == b"RIFF" and data[8:12] == b"WEBP"),
        ".wav": ("audio/wav", data[:4] == b"RIFF" and data[8:12] == b"WAVE"),
        ".mp3": ("audio/mpeg", data.startswith(b"ID3") or (len(data) > 1 and data[0] == 255 and data[1] & 224 == 224)),
        ".m4a": ("audio/mp4", data[4:8] == b"ftyp"),
        ".flac": ("audio/flac", data.startswith(b"fLaC")),
        ".ogg": ("audio/ogg", data.startswith(b"OggS")),
    }
    if suffix not in tests:
        raise ValueError("Unsupported file extension; use PDF, TXT/MD, PNG/JPEG/WebP, or supported audio.")
    media_type, matches = tests[suffix]
    if not matches:
        raise ValueError("File signature does not match its extension.")
    return media_type


def parse_file(
    path: Path, *, config: ParsingConfig, store: AssetStore,
    registry: Optional[ParserRegistry] = None,
) -> Tuple[ParsedDocument, str]:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Input must be a regular local file.")
    if source.stat().st_size > config.limits.max_file_bytes:
        raise ValueError("Input exceeds max_file_bytes.")
    with source.open("rb") as handle:
        data = handle.read(config.limits.max_file_bytes + 1)
    if len(data) > config.limits.max_file_bytes:
        raise ValueError("Input exceeds max_file_bytes.")
    media_type = detect_media_type(source.name, data)
    selected = registry or build_parser_registry(config)
    if media_type not in selected.parsers:
        raise ValueError("No parser is enabled for this media type; configure it explicitly.")
    asset = store.put(source.name, media_type, data)
    parsed = selected.parse(data, asset)
    parsed.validate(config.limits)
    return parsed, store.save_parsed(parsed)
