"""Preview extracted files first; publish only an explicitly reviewed result."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Sequence

from dotenv import load_dotenv

from agent.rag.parsing.assets import LocalAssetStore
from agent.rag.parsing.models import ParsedDocument

from .parsing_config import ParsingConfig
from .rag_parsing import parse_file


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Parse a file locally or with an explicitly configured service.")
    result.add_argument("path", type=Path, help="Source file, or saved parsed JSON with --from-parsed")
    result.add_argument("--from-parsed", action="store_true", help="Reuse reviewed JSON without repeating OCR/ASR")
    result.add_argument("--publish", action="store_true", help="Index and publish; may call the embedding service")
    result.add_argument("--reviewed", action="store_true", help="Confirm that you reviewed text, units, tables, and omissions")
    result.add_argument("--logical-id", help="Stable corpus identity; required for publication")
    result.add_argument("--title")
    result.add_argument("--publisher", default="unknown")
    result.add_argument("--source-url", default="")
    result.add_argument("--language", default="und")
    result.add_argument("--jurisdiction", default="")
    result.add_argument("--document-type", default="reference")
    result.add_argument("--version", default="1")
    result.add_argument("--db", type=Path, help="Overrides RAG_DB_PATH only for explicit publication")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv()
    args = parser().parse_args(argv)
    if args.publish and (not args.reviewed or not args.logical_id):
        raise SystemExit("Publication requires both --reviewed and a stable --logical-id.")
    if args.reviewed and not args.publish:
        raise SystemExit("--reviewed is a publication acknowledgement; also specify --publish.")
    publishing = False
    try:
        config = ParsingConfig.from_env()
        store = LocalAssetStore(config.asset_dir, config.limits)
        if args.from_parsed:
            with args.path.open("rb") as handle:
                body = handle.read(config.limits.max_response_bytes + 1)
            if len(body) > config.limits.max_response_bytes:
                raise ValueError("Parsed JSON exceeds max_response_bytes.")
            parsed = ParsedDocument.from_dict(json.loads(body), config.limits)
            store.read(parsed.asset)
            parsed_key = store.save_parsed(parsed)
        else:
            parsed, parsed_key = parse_file(args.path, config=config, store=store)
        summary = {
            "action": "parsed", "asset_id": parsed.asset.asset_id,
            "source_filename": parsed.asset.filename,
            "parser": parsed.parser_name, "parser_version": parsed.parser_version,
            "block_count": len(parsed.blocks), "requires_review": parsed.requires_review,
            "warnings": parsed.warnings, "parsed_json": str(store.path_for(parsed_key)),
        }
        if args.publish:
            if not any(block.text.strip() for block in parsed.blocks):
                raise ValueError("No extracted text to publish; scanned PDFs require OCR first.")
            publishing = True
            # Imports and embedding construction occur only after explicit opt-in.
            from agent.rag import DenseRetriever, MedicalParentChildChunker, RAGIngestionService, SQLiteRAGRepository
            from .rag_backends import build_bm25, build_dense_store
            from .rag_ingest import build_rag_embeddings

            db = args.db or Path(os.getenv("RAG_DB_PATH", "data/rag.sqlite"))
            db.parent.mkdir(parents=True, exist_ok=True)
            embeddings = None
            repository = SQLiteRAGRepository(db)
            try:
                embeddings = build_rag_embeddings()
                bm25 = build_bm25(repository)
                bm25.rebuild()
                ingestion = RAGIngestionService(repository, MedicalParentChildChunker(), [
                    bm25, DenseRetriever(repository, embeddings, build_dense_store(), max_input_tokens=int(os.getenv("RAG_EMBEDDING_MAX_INPUT_TOKENS", "8192"))),
                ])
                result = ingestion.ingest_parsed(
                    parsed, logical_id=args.logical_id, title=args.title or Path(parsed.asset.filename).stem,
                    reviewed=True, parse_limits=config.limits,
                    publisher=args.publisher, source_url=args.source_url,
                    language=args.language, jurisdiction=args.jurisdiction,
                    document_type=args.document_type, version=args.version,
                )
                summary.update(
                    action="skipped" if result.skipped else "published",
                    document_id=result.document.id, chunk_count=len(result.chunks),
                    warnings=list(dict.fromkeys(parsed.warnings + result.warnings)),
                    online_index_notice="CLI publication does not refresh other running processes; restart the RAG server to load this version.",
                )
            finally:
                try:
                    if embeddings is not None:
                        embeddings.close()
                finally:
                    repository.close()
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        if publishing:
            # Existing embedding adapters can include raw provider details in an
            # exception. Cleanup can fail after publication, so do not promise rollback.
            raise SystemExit("Corpus publication did not complete cleanly; check document status before retrying. Provider details are omitted.") from None
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    raise SystemExit(main())
