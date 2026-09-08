from __future__ import annotations

from pathlib import Path

import pytest

from agent.rag.parsing.assets import InMemoryAssetStore, LocalAssetStore
from agent.rag.parsing.models import ContentBlock, ParsedDocument, ParseLimits


@pytest.mark.parametrize("backend", ["memory", "local"])
def test_asset_store_roundtrip_and_content_identity(tmp_path, backend):
    store = InMemoryAssetStore() if backend == "memory" else LocalAssetStore(tmp_path)
    first = store.put("first.pdf", "application/pdf", b"fixture bytes")
    second = store.put("second.pdf", "application/pdf", b"fixture bytes")
    assert first.asset_id == second.asset_id
    assert first.storage_key == second.storage_key
    assert store.read(first) == b"fixture bytes"
    parsed = ParsedDocument(first, "fake", "1", [ContentBlock("extracted fixture")])
    key = store.save_parsed(parsed)
    assert key == store.save_parsed(parsed)
    assert key.endswith(".json")


def test_corrupt_asset_is_not_silently_overwritten(tmp_path):
    store = LocalAssetStore(tmp_path)
    asset = store.put("fixture.txt", "text/plain", b"hello")
    store.path_for(asset.storage_key).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        store.read(asset)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        store.put("fixture.txt", "text/plain", b"hello")


@pytest.mark.parametrize("key", ["../outside", "/absolute", "C:/outside", "a/../../b", "a//b"])
def test_asset_storage_rejects_path_traversal(tmp_path, key):
    with pytest.raises(ValueError):
        LocalAssetStore(tmp_path).path_for(key)


def test_asset_and_parsed_limits(tmp_path):
    store = LocalAssetStore(tmp_path, ParseLimits(max_file_bytes=4))
    with pytest.raises(ValueError):
        store.put("x.txt", "text/plain", b"too much")
    with pytest.raises(ValueError):
        store.put("../x.txt", "text/plain", b"ok")


def test_asset_symlink_escape_is_rejected(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    target = tmp_path / "outside"
    target.mkdir()
    try:
        (root / "link").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks are unavailable on this host.")
    with pytest.raises(ValueError):
        LocalAssetStore(root).path_for("link/file")
