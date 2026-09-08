"""Preserve immutable source bytes independently of SQLite's text documents."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Protocol

from .models import ParsedDocument, ParseLimits, SourceAsset, validate_asset


class AssetStore(Protocol):
    def put(self, filename: str, media_type: str, data: bytes) -> SourceAsset: ...
    def read(self, asset: SourceAsset) -> bytes: ...
    def save_parsed(self, parsed: ParsedDocument) -> str: ...


def _asset(filename: str, media_type: str, data: bytes, limits: ParseLimits) -> SourceAsset:
    checksum = hashlib.sha256(data).hexdigest()
    asset = SourceAsset(
        filename=filename, media_type=media_type, sha256=checksum,
        size_bytes=len(data), asset_id=checksum[:12], storage_key=checksum + "/source.bin",
    )
    validate_asset(asset, limits)
    return asset


def _parsed_record(parsed: ParsedDocument, limits: ParseLimits) -> tuple[str, bytes]:
    parsed.validate(limits)
    body = json.dumps(parsed.to_dict(), ensure_ascii=True, allow_nan=False, sort_keys=True).encode("ascii")
    fingerprint = hashlib.sha256(body).hexdigest()
    return parsed.asset.sha256 + "/parsed-" + fingerprint + ".json", body


class InMemoryAssetStore:
    def __init__(self, limits: ParseLimits = ParseLimits()) -> None:
        self.limits = limits
        self.records: Dict[str, bytes] = {}

    def put(self, filename: str, media_type: str, data: bytes) -> SourceAsset:
        asset = _asset(filename, media_type, data, self.limits)
        self.records[asset.storage_key] = bytes(data)
        return copy.deepcopy(asset)

    def read(self, asset: SourceAsset) -> bytes:
        validate_asset(asset, self.limits)
        data = self.records[asset.storage_key]
        if len(data) != asset.size_bytes or hashlib.sha256(data).hexdigest() != asset.sha256:
            raise ValueError("Stored source checksum does not match the asset.")
        return bytes(data)

    def save_parsed(self, parsed: ParsedDocument) -> str:
        self.read(parsed.asset)
        key, body = _parsed_record(parsed, self.limits)
        self.records[key] = body
        return key


class LocalAssetStore:
    def __init__(self, root: Path, limits: ParseLimits = ParseLimits()) -> None:
        self.root = Path(root).resolve()
        self.limits = limits

    def path_for(self, key: str) -> Path:
        parts = key.replace("\\", "/").split("/")
        if any(part in {"", ".", ".."} for part in parts) or ":" in key or "\x00" in key:
            raise ValueError("Asset key must be relative and cannot traverse directories.")
        path = self.root.joinpath(*parts).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("Asset key escapes the configured storage directory.")
        return path

    def put(self, filename: str, media_type: str, data: bytes) -> SourceAsset:
        asset = _asset(filename, media_type, data, self.limits)
        self._write_immutable(asset.storage_key, data)
        return asset

    def read(self, asset: SourceAsset) -> bytes:
        validate_asset(asset, self.limits)
        if asset.storage_key is None:
            raise ValueError("Source asset has not been stored.")
        with self.path_for(asset.storage_key).open("rb") as handle:
            data = handle.read(self.limits.max_file_bytes + 1)
        if len(data) != asset.size_bytes or hashlib.sha256(data).hexdigest() != asset.sha256:
            raise ValueError("Stored source checksum does not match the asset.")
        return data

    def save_parsed(self, parsed: ParsedDocument) -> str:
        self.read(parsed.asset)
        key, body = _parsed_record(parsed, self.limits)
        self._write_immutable(key, body)
        return key

    def _write_immutable(self, key: str, body: bytes) -> None:
        target = self.path_for(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target = self.path_for(key)
        if target.exists():
            with target.open("rb") as handle:
                if handle.read(len(body) + 1) != body:
                    raise ValueError("Stored asset is corrupt; refusing to overwrite it.")
            return
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".asset-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            # Content-addressed names mean concurrent writers have the same bytes.
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
