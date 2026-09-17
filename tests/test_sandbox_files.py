"""Persistent workspace selection must preserve ownership across VM replacement."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess

import pytest

from agent.sandbox.files import SandboxFiles


@pytest.mark.parametrize("platform", ["", "LOCAL", " local", "remote", None])
def test_unknown_platform_fails_at_setup(platform: str) -> None:
    with pytest.raises(ValueError, match="SANDBOX_FILE_PLATFORM"):
        SandboxFiles(platform)


def test_sandbox_mode_and_signature_never_create_host_files(tmp_path: Path) -> None:
    root = tmp_path / "unused"
    files = SandboxFiles("sandbox", str(root))
    assert files.signature("alice") == files.signature("alice")
    assert files.signature("alice") != files.signature("bob")
    with pytest.raises(ValueError, match="no application host directory"):
        files.prepare("alice")
    assert not root.exists()


@pytest.mark.parametrize("owner", ["", "../alice", "a/b", "a\\b", ".", "..", "a:b",
                                    "alice ", "a\x00b", "用户", "a" * 129, None])
def test_user_directory_rejects_untrusted_owner_paths(tmp_path: Path, owner: str) -> None:
    files = SandboxFiles("local", str(tmp_path / "files"))
    with pytest.raises(ValueError, match="user ID"):
        files.prepare(owner)
    assert not (tmp_path / "files").exists()


@pytest.mark.parametrize("root", ["", " "])
def test_empty_local_root_is_rejected(root: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        SandboxFiles("local", root)


def test_broad_local_roots_are_rejected() -> None:
    for root in (Path.cwd().anchor, str(Path.home()), str(Path.cwd())):
        with pytest.raises(ValueError, match="dedicated directory"):
            SandboxFiles("local", root)


@pytest.mark.parametrize("root", ["", "/", "relative", "/a/../b", "C:\\files",
                                   "//server/files", "/a\\b", "/a\x00b"])
def test_cube_node_root_requires_an_unambiguous_absolute_path(tmp_path: Path, root: str) -> None:
    with pytest.raises(ValueError, match="absolute POSIX"):
        SandboxFiles("local", str(tmp_path / "files"), root)


def test_local_workspaces_are_isolated_and_keep_markers_across_instances(tmp_path: Path) -> None:
    root = tmp_path / "files"
    files = SandboxFiles("local", str(root), "/data/harness")
    key = files.signature("alice")
    assert not root.exists()
    alice = files.prepare("alice")
    bob = files.prepare("bob")
    assert alice["key"] == key
    assert alice["host_path"] == "/data/harness/alice/default"
    assert bob["host_path"] == "/data/harness/bob/default"
    assert alice["marker"] != bob["marker"]
    assert re.fullmatch(r"[a-f0-9]{32}", alice["marker"])
    assert (files.local_path("alice") / ".harness-workspace").read_text() == alice["marker"]
    assert SandboxFiles("local", str(root), "/data/harness").prepare("alice") == alice
    assert SandboxFiles("local", str(root), "/data/other").signature("alice") != key


def test_default_cube_node_root_matches_the_application_host_path(tmp_path: Path) -> None:
    files = SandboxFiles("local", str(tmp_path / "files"))
    result = files.prepare("alice")
    local = files.local_path("alice")
    expected = ("/mnt/" + local.drive[0].lower() + "/" + "/".join(local.parts[1:])
                if os.name == "nt" else local.as_posix())
    assert result["host_path"] == expected


def test_concurrent_preparation_publishes_one_complete_marker(tmp_path: Path) -> None:
    root = str(tmp_path / "files")
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: SandboxFiles("local", root).prepare("alice"), range(64)))
    assert all(result == results[0] for result in results)
    assert {item.name for item in (tmp_path / "files" / "alice" / "default").iterdir()} == {"output", "workspace", "upload", ".harness-workspace"}


def test_invalid_marker_is_rejected_without_overwriting_it(tmp_path: Path) -> None:
    files = SandboxFiles("local", str(tmp_path / "files"))
    owner = files.local_path("alice")
    owner.mkdir(parents=True)
    marker = owner / ".harness-workspace"
    marker.write_text("invalid")
    with pytest.raises(ValueError, match="marker is invalid"):
        files.prepare("alice")
    assert marker.read_text() == "invalid"


@pytest.mark.parametrize("position", ["root", "owner", "marker"])
def test_existing_symbolic_links_are_rejected(tmp_path: Path, position: str) -> None:
    root = tmp_path / "files"
    outside = tmp_path / "outside"
    outside.mkdir()
    files = SandboxFiles("local", str(root))
    root.mkdir()
    owner = root / "alice"
    target = outside
    if position == "root":
        root.rmdir()
        link = root
    elif position == "owner":
        link = owner
    else:
        owner = owner / "default"
        owner.mkdir(parents=True)
        target = outside / "secret"
        target.write_text("0" * 32)
        link = owner / ".harness-workspace"
    try:
        link.symlink_to(target, target_is_directory=position != "marker")
    except OSError as exc:
        pytest.skip("This host does not permit symbolic link creation: " + str(exc))
    with pytest.raises(ValueError, match="symbolic links or junctions"):
        files.prepare("alice")
    if position == "root":
        with pytest.raises(ValueError, match="symbolic links or junctions"):
            SandboxFiles("local", str(root))


@pytest.mark.skipif(os.name != "nt", reason="Windows junction behavior")
def test_windows_junction_owner_directory_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "files"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    link = root / "alice"
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    try:
        with pytest.raises(ValueError, match="symbolic links or junctions"):
            SandboxFiles("local", str(root)).prepare("alice")
    finally:
        link.rmdir()


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive directory behavior")
def test_windows_owner_names_cannot_alias_another_users_directory(tmp_path: Path) -> None:
    files = SandboxFiles("local", str(tmp_path / "files"))
    files.prepare("Alice")
    with pytest.raises(ValueError, match="aliases another owner"):
        files.prepare("alice")


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path behavior")
def test_windows_extended_resolution_prefix_preserves_owner_identity(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = SandboxFiles("local", str(tmp_path / "files"))
    original = Path.resolve

    def resolve_with_prefix(path: Path, *args, **kwargs) -> Path:
        resolved = original(path, *args, **kwargs)
        if path.name in {"alice", "default"}:
            return Path("\\\\?\\" + str(resolved))
        return resolved

    monkeypatch.setattr(Path, "resolve", resolve_with_prefix)
    assert files.prepare("alice")["marker"]