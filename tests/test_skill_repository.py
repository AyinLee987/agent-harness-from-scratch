"""Skill packages stay bounded, versioned, and read-only at the tool boundary."""

from __future__ import annotations

import dataclasses
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.errors import RecoverableToolError
from agent.skills.models import Skill
from agent.skills.repository import FileSkillRepository, InMemorySkillRepository
from agent.skills import repository as skill_repository


def _package(root: Path, name: str = "medical-search", **resources: str) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Search authoritative evidence.\n---\n"
        "# Evidence workflow\nRead the reference before searching.\n",
        encoding="utf-8",
    )
    for path, content in resources.items():
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return directory


def _skill(**changes) -> Skill:
    values = dict(name="medical-search", description="Find evidence", body="Use sources.", version="v1")
    values.update(changes)
    return Skill(**values)


def test_file_repository_loads_direct_packages_and_text_manifest(tmp_path: Path):
    _package(tmp_path, **{"references/guide.md": "Medical evidence", "scripts/check.py": "raise RuntimeError('never execute')"})
    nested = tmp_path / "not-a-skill"
    _package(nested, "nested-skill")
    repository = FileSkillRepository(tmp_path)
    assert [skill.name for skill in repository.list_skills()] == ["medical-search"]
    skill = repository.get("medical-search")
    assert skill.description == "Search authoritative evidence."
    assert skill.body.startswith("# Evidence workflow")
    assert len(skill.version) == 64
    assert skill.resources == ("references/guide.md", "scripts/check.py")
    assert repository.read_resource(skill.name, "references/guide.md", expected_version=skill.version) == "Medical evidence"
    assert repository.read_resource(skill.name, "scripts/check.py").startswith("raise RuntimeError")
    assert repository.get("missing") is None


def test_file_catalog_is_an_immutable_startup_snapshot(tmp_path: Path):
    directory = _package(tmp_path)
    repository = FileSkillRepository(tmp_path)
    skill = repository.get("medical-search")
    with pytest.raises(dataclasses.FrozenInstanceError):
        skill.body = "changed"
    repository.list_skills().clear()
    assert len(repository.list_skills()) == 1
    (directory / "SKILL.md").write_text("broken later", encoding="utf-8")
    assert repository.get(skill.name) == skill


@pytest.mark.parametrize("target", ["SKILL.md", "references/guide.md", "references/other.md"])
def test_resource_reads_reject_any_changed_package_text(tmp_path: Path, target: str):
    directory = _package(tmp_path, **{"references/guide.md": "first", "references/other.md": "other"})
    repository = FileSkillRepository(tmp_path)
    path = directory / target
    path.write_text(path.read_text(encoding="utf-8") + " changed", encoding="utf-8")
    with pytest.raises(RecoverableToolError, match="restart"):
        repository.read_resource("medical-search", "references/guide.md")


@pytest.mark.parametrize("change", ["add", "delete", "rename"])
def test_resource_reads_reject_manifest_changes(tmp_path: Path, change: str):
    directory = _package(tmp_path, **{"references/guide.md": "first", "references/other.md": "other"})
    repository = FileSkillRepository(tmp_path)
    other = directory / "references/other.md"
    if change == "add":
        (directory / "references/new.md").write_text("new", encoding="utf-8")
    elif change == "delete":
        other.unlink()
    else:
        other.rename(directory / "references/renamed.md")
    with pytest.raises(RecoverableToolError, match="restart"):
        repository.read_resource("medical-search", "references/guide.md")


def test_version_covers_resource_paths_and_bytes_but_not_mtime(tmp_path: Path):
    directory = _package(tmp_path, **{"references/guide.md": "same"})
    first = FileSkillRepository(tmp_path).get("medical-search").version
    path = directory / "references/guide.md"
    path.touch()
    assert FileSkillRepository(tmp_path).get("medical-search").version == first
    path.rename(directory / "references/new.md")
    second = FileSkillRepository(tmp_path).get("medical-search").version
    assert second != first
    (directory / "references/new.md").write_text("different", encoding="utf-8")
    assert FileSkillRepository(tmp_path).get("medical-search").version != second


@pytest.mark.parametrize("path", [
    "../SKILL.md", "references/../SKILL.md", "/etc/passwd", "C:/secret.txt",
    "C:secret.txt", "\\\\server\\share\\secret.txt", "references\\guide.md",
    "references/guide.md:hidden", "references//guide.md", "references/./guide.md",
    "references/guide.md/", "references/guide.md ", "references/guide.md.",
    "references/secret.exe", "SKILL.md", "private/guide.md", "references/\x00.md", "",
])
def test_file_and_memory_resource_reads_reject_unsafe_paths(tmp_path: Path, path: str):
    _package(tmp_path, **{"references/guide.md": "safe"})
    repositories = [
        FileSkillRepository(tmp_path),
        InMemorySkillRepository([_skill()], {("medical-search", "references/guide.md"): "safe"}),
    ]
    for repository in repositories:
        with pytest.raises(RecoverableToolError):
            repository.read_resource("medical-search", path)


def test_unknown_resources_skills_and_versions_are_recoverable(tmp_path: Path):
    _package(tmp_path, **{"references/guide.md": "safe"})
    for repository in [FileSkillRepository(tmp_path), InMemorySkillRepository([_skill()], {("medical-search", "references/guide.md"): "safe"})]:
        with pytest.raises(RecoverableToolError, match="Unknown"):
            repository.read_resource("missing", "references/guide.md")
        with pytest.raises(RecoverableToolError, match="manifest"):
            repository.read_resource("medical-search", "references/missing.md")
        with pytest.raises(RecoverableToolError, match="version"):
            repository.read_resource("medical-search", "references/guide.md", expected_version="old")


@pytest.mark.parametrize("frontmatter,body", [
    ("name: Medical-Search\ndescription: Example", "body"),
    ("name: another-name\ndescription: Example", "body"),
    ("name: medical-search\ndescription: ''", "body"),
    ("name: medical-search\ndescription: [wrong]", "body"),
    ("name: false\ndescription: Example", "body"),
    ("name: medical-search\ndescription: " + "x" * 513, "body"),
    ("name: medical-search\ndescription: Example", "  \n"),
    ("[not: a mapping]", "body"),
    ("name: [broken", "body"),
    ("name: medical-search\nname: medical-search\ndescription: Example", "body"),
    ("!!python/object/apply:os.system ['not permitted']", "body"),
])
def test_invalid_metadata_fails_at_startup(tmp_path: Path, frontmatter: str, body: str):
    directory = _package(tmp_path)
    (directory / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n{body}", encoding="utf-8")
    with pytest.raises(ValueError):
        FileSkillRepository(tmp_path)


@pytest.mark.parametrize("text", ["No frontmatter", "---\nname: medical-search", "---\n---\nBody"])
def test_missing_frontmatter_fails_at_startup(tmp_path: Path, text: str):
    directory = _package(tmp_path)
    (directory / "SKILL.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        FileSkillRepository(tmp_path)


def test_absent_root_and_invalid_limits_fail_at_startup(tmp_path: Path):
    with pytest.raises(ValueError, match="exist"):
        FileSkillRepository(tmp_path / "missing")
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integers"):
            FileSkillRepository(tmp_path, max_skills=value)


def test_skill_resource_and_total_byte_limits_are_enforced(tmp_path: Path):
    _package(tmp_path, **{"references/one.md": "a" * 20, "references/two.md": "b" * 20})
    skill_bytes = (tmp_path / "medical-search/SKILL.md").stat().st_size
    for limits in [dict(max_skill_bytes=10), dict(max_resource_bytes=10), dict(max_package_bytes=skill_bytes + 30)]:
        with pytest.raises(ValueError, match="byte limit"):
            FileSkillRepository(tmp_path, **limits)
    _package(tmp_path, "second-skill")
    with pytest.raises(ValueError, match="max_skills"):
        FileSkillRepository(tmp_path, max_skills=1)


def test_zero_byte_entries_and_tree_depth_have_separate_bounds(tmp_path: Path, monkeypatch):
    directory = _package(tmp_path, **{"references/one.md": "", "references/two.md": ""})
    monkeypatch.setattr(skill_repository, "_MAX_ENTRIES", 1)
    with pytest.raises(ValueError, match="too many"):
        FileSkillRepository(tmp_path)
    monkeypatch.setattr(skill_repository, "_MAX_ENTRIES", 20)
    monkeypatch.setattr(skill_repository, "_MAX_DEPTH", 1)
    (directory / "references/nested").mkdir()
    with pytest.raises(ValueError, match="depth"):
        FileSkillRepository(tmp_path)


def test_unsupported_assets_are_not_exposed_as_text(tmp_path: Path):
    directory = _package(tmp_path, **{"references/guide.md": "safe"})
    (directory / "assets").mkdir()
    (directory / "assets/image.png").write_bytes(b"\x89PNG\x00")
    repository = FileSkillRepository(tmp_path)
    assert repository.get("medical-search").resources == ("references/guide.md",)
    with pytest.raises(RecoverableToolError):
        repository.read_resource("medical-search", "assets/image.png")


@pytest.mark.parametrize("content", [b"\xff\xfe", b"binary\x00text"])
def test_non_utf8_or_binary_text_is_rejected(tmp_path: Path, content: bytes):
    directory = _package(tmp_path, **{"references/guide.md": "safe"})
    (directory / "references/guide.md").write_bytes(content)
    with pytest.raises(ValueError):
        FileSkillRepository(tmp_path)


def test_symlinks_are_rejected_during_discovery(tmp_path: Path):
    _package(tmp_path)
    link = tmp_path / "linked"
    try:
        link.symlink_to(tmp_path / "medical-search", target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is not permitted on this host.")
    with pytest.raises(ValueError, match="symlinks"):
        FileSkillRepository(tmp_path)


def test_windows_reparse_points_are_rejected_without_following_them(tmp_path: Path, monkeypatch):
    directory = _package(tmp_path)
    original = Path.lstat

    def reparse_stat(path, *args, **kwargs):
        if path == directory:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse_stat)
    with pytest.raises(ValueError, match="reparse"):
        FileSkillRepository(tmp_path)


def test_resource_changed_to_reparse_point_is_a_recoverable_error(tmp_path: Path, monkeypatch):
    directory = _package(tmp_path, **{"references/guide.md": "safe"})
    repository = FileSkillRepository(tmp_path)
    original = Path.lstat

    def reparse_stat(path, *args, **kwargs):
        if path == directory / "references/guide.md":
            return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse_stat)
    with pytest.raises(RecoverableToolError, match="reparse"):
        repository.read_resource("medical-search", "references/guide.md")


def test_memory_repository_copies_resources_and_preserves_explicit_versions():
    contents = {("medical-search", "references/guide.md"): "safe"}
    repository = InMemorySkillRepository([_skill()], contents)
    contents[("medical-search", "references/guide.md")] = "changed"
    assert repository.get("medical-search").version == "v1"
    assert repository.get("medical-search").resources == ("references/guide.md",)
    assert repository.read_resource("medical-search", "references/guide.md", expected_version="v1") == "safe"
    assert repository.get("unknown") is None
    assert InMemorySkillRepository().list_skills() == []


def test_memory_repository_rejects_duplicates_missing_resources_and_invalid_paths():
    with pytest.raises(ValueError, match="Duplicate"):
        InMemorySkillRepository([_skill(), _skill()])
    with pytest.raises(ValueError, match="missing"):
        InMemorySkillRepository([_skill(resources=("references/missing.md",))])
    with pytest.raises(ValueError, match="Unknown|unknown"):
        InMemorySkillRepository([], {("unknown", "references/guide.md"): "text"})
    with pytest.raises(ValueError):
        InMemorySkillRepository([_skill()], {("medical-search", "../secret.txt"): "text"})
    with pytest.raises(ValueError, match="Duplicate"):
        InMemorySkillRepository([_skill()], {("medical-search", "references/Guide.md"): "a", ("medical-search", "references/guide.md"): "b"})
    with pytest.raises(ValueError, match="Duplicate"):
        InMemorySkillRepository([_skill(resources=("references/guide.md", "references/guide.md"))])


def test_memory_repository_bounds_resource_reads_at_construction():
    with pytest.raises(ValueError, match="byte limit"):
        InMemorySkillRepository([_skill(body="x" * 32769)])
    with pytest.raises(ValueError, match="byte limit"):
        InMemorySkillRepository([_skill()], {("medical-search", "references/guide.md"): "x" * 65537})
