"""Keep document-parser endpoints separate from chat and embedding credentials."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

from agent.rag.parsing.models import ParseLimits


@dataclass(frozen=True)
class RemoteParserConfig:
    provider: str = "disabled"
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    endpoint: str = "/parse"
    model: str = ""

    def __post_init__(self) -> None:
        if self.provider not in {"disabled", "http_json"}:
            raise ValueError("Parser provider must be disabled or http_json.")


@dataclass(frozen=True)
class ParsingConfig:
    pdf_parser: str = "pypdf"
    allow_remote: bool = False
    asset_dir: Path = Path("data/rag_assets")
    limits: ParseLimits = field(default_factory=ParseLimits)
    image: RemoteParserConfig = field(default_factory=RemoteParserConfig)
    audio: RemoteParserConfig = field(default_factory=RemoteParserConfig)

    def __post_init__(self) -> None:
        if self.pdf_parser not in {"pypdf", "disabled"}:
            raise ValueError("RAG_PDF_PARSER must be pypdf or disabled.")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ParsingConfig":
        values = os.environ if env is None else env

        def service(family: str) -> RemoteParserConfig:
            prefix = "RAG_" + family + "_PARSER_"
            return RemoteParserConfig(
                provider=values.get(prefix + "PROVIDER", "disabled").strip(),
                base_url=values.get(prefix + "BASE_URL", "").strip(),
                api_key=values.get(prefix + "API_KEY", "").strip(),
                endpoint=values.get(prefix + "ENDPOINT", "/parse").strip(),
                model=values.get(prefix + "MODEL", "").strip(),
            )

        remote = values.get("RAG_ALLOW_REMOTE_PARSING", "0").strip().lower()
        if remote not in {"0", "1", "false", "true"}:
            raise ValueError("RAG_ALLOW_REMOTE_PARSING must be 0 or 1.")
        return cls(
            pdf_parser=values.get("RAG_PDF_PARSER", "pypdf").strip(),
            allow_remote=remote in {"1", "true"},
            asset_dir=Path(values.get("RAG_PARSING_ASSET_DIR", "data/rag_assets")),
            limits=ParseLimits(
                max_file_bytes=int(values.get("RAG_PARSE_MAX_FILE_BYTES", str(20 * 1024 * 1024))),
                max_pages=int(values.get("RAG_PARSE_MAX_PAGES", "200")),
                max_output_chars=int(values.get("RAG_PARSE_MAX_OUTPUT_CHARS", "1000000")),
                max_blocks=int(values.get("RAG_PARSE_MAX_BLOCKS", "2000")),
                timeout_seconds=float(values.get("RAG_PARSE_TIMEOUT_SECONDS", "60")),
                max_response_bytes=int(values.get("RAG_PARSE_MAX_RESPONSE_BYTES", str(4 * 1024 * 1024))),
            ),
            image=service("IMAGE"),
            audio=service("AUDIO"),
        )
