"""Load bounded, read-only Skill packages before a run can select them.

Packages are operator-managed local configuration, not a code sandbox. Path
checks reject links and Windows reparse points, but do not claim protection
against a same-user process racing filesystem operations or planting hard links.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Tuple, Union

import yaml

from ..errors import RecoverableToolError
from .models import Skill


_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_AREAS = frozenset(("references", "assets", "scripts"))
_TEXT_SUFFIXES = frozenset((".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".py"))
_MAX_ENTRIES = 4096
_MAX_DEPTH = 16
_DEFAULT_MAX_SKILLS = 64
_DEFAULT_MAX_SKILL_BYTES = 32768
_DEFAULT_MAX_RESOURCE_BYTES = 65536
_DEFAULT_MAX_PACKAGE_BYTES = 1048576


class SkillRepository(Protocol):
    def list_skills(self) -> List[Skill]:
        ...

    def get(self, name: str) -> Optional[Skill]:
        ...

    def read_resource(
        self, name: str, path: str, *, expected_version: Optional[str] = None,
    ) -> str:
        ...


def _validate_metadata(name: str, description: str, body: str) -> None:
    if not isinstance(name, str) or len(name) > 64 or not _NAME.fullmatch(name):
        raise ValueError("Skill name must be a lowercase, hyphen-separated slug of at most 64 characters.")
    if not isinstance(description, str) or not description.strip() or len(description) > 512:
        raise ValueError("Skill description must be nonempty text of at most 512 characters.")
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Skill body must be nonempty text.")
    if "\x00" in description or "\x00" in body:
        raise ValueError("Skill text cannot contain null bytes.")
    try:
        (description + body).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Skill metadata and body must be valid UTF-8 text.") from exc


def _resource_path(path: str) -> str:
    if not isinstance(path, str) or not path or len(path) > 512:
        raise ValueError("Skill resource path must be nonempty text of at most 512 characters.")
    if "\\" in path or ":" in path or PureWindowsPath(path).drive or path.startswith("/"):
        raise ValueError("Skill resource path must be a relative POSIX path without a drive or stream.")
    parts = path.split("/")
    if any(part in ("", ".", "..") or part.endswith((".", " ")) for part in parts):
        raise ValueError("Skill resource path cannot contain empty, dot, or traversal components.")
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        raise ValueError("Skill resource path cannot contain control characters.")
    if len(parts) < 2 or parts[0] not in _AREAS:
        raise ValueError("Skill resources must be under references/, assets/, or scripts/.")
    if len(parts) > _MAX_DEPTH + 1:
        raise ValueError("Skill resource path exceeds its depth limit.")
    if PurePosixPath(path).suffix.lower() not in _TEXT_SUFFIXES:
        raise ValueError("Skill resource must have an allowed text-file extension.")
    return path


def _plain_stat(path: Path) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("Skill paths cannot contain symlinks, junctions, or reparse points.")
    return info


def _check_ancestors(path: Path) -> None:
    for ancestor in reversed((path,) + tuple(path.parents)):
        _plain_stat(ancestor)


def _parse_skill(text: str, directory_name: str) -> Tuple[str, str, str]:
    lines = text.lstrip("\ufeff").splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must begin with YAML frontmatter.")
    closing = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if closing is None:
        raise ValueError("SKILL.md YAML frontmatter must have a closing delimiter.")
    try:
        frontmatter = "".join(lines[1:closing])
        metadata = yaml.safe_load(frontmatter)
        node = yaml.compose(frontmatter, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("SKILL.md contains invalid YAML frontmatter.") from exc
    if not isinstance(metadata, dict):
        raise ValueError("SKILL.md frontmatter must be a mapping.")
    keys = [key.value for key, _ in node.value]
    if any(not isinstance(key, str) for key in keys) or len(keys) != len(set(keys)):
        raise ValueError("SKILL.md frontmatter cannot contain duplicate or nonscalar keys.")
    name = metadata.get("name")
    description = metadata.get("description")
    body = "".join(lines[closing + 1:]).strip()
    _validate_metadata(name, description, body)
    if name != directory_name:
        raise ValueError("Skill directory name must match frontmatter name exactly.")
    return name, description.strip(), body


def _version(contents: Mapping[str, bytes]) -> str:
    digest = hashlib.sha256()
    for path, content in sorted(contents.items()):
        encoded = path.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class _Package:
    skill: Skill


class FileSkillRepository:
    def __init__(
        self, root: Union[str, Path], *, max_skills: int = _DEFAULT_MAX_SKILLS,
        max_skill_bytes: int = _DEFAULT_MAX_SKILL_BYTES,
        max_resource_bytes: int = _DEFAULT_MAX_RESOURCE_BYTES,
        max_package_bytes: int = _DEFAULT_MAX_PACKAGE_BYTES,
    ) -> None:
        limits = (max_skills, max_skill_bytes, max_resource_bytes, max_package_bytes)
        if any(type(value) is not int or value <= 0 for value in limits):
            raise ValueError("Skill repository limits must be positive integers.")
        self._max_skills = max_skills
        self._max_skill_bytes = max_skill_bytes
        self._max_resource_bytes = max_resource_bytes
        self._max_package_bytes = max_package_bytes
        self._root = Path(root).absolute()
        packages: Dict[str, _Package] = {}
        try:
            _check_ancestors(self._root)
            if not stat.S_ISDIR(_plain_stat(self._root).st_mode):
                raise ValueError("Skill root must be an existing directory.")
            self._root = self._root.resolve(strict=True)
            with os.scandir(self._root) as entries:
                for index, entry in enumerate(entries):
                    if index >= max(128, max_skills * 16):
                        raise ValueError("Skill root contains too many entries.")
                    directory = Path(entry.path)
                    info = _plain_stat(directory)
                    if not stat.S_ISDIR(info.st_mode):
                        continue
                    # An ordinary directory without SKILL.md is not a package.
                    try:
                        _plain_stat(directory / "SKILL.md")
                    except FileNotFoundError:
                        continue
                    if len(packages) >= max_skills:
                        raise ValueError("Skill repository exceeds max_skills.")
                    package, _ = self._scan_package(directory)
                    key = package.skill.name
                    if key.casefold() in {name.casefold() for name in packages}:
                        raise ValueError("Duplicate Skill name (including case variants).")
                    packages[key] = package
        except OSError as exc:
            raise ValueError("Skill root and package files must exist and be readable.") from exc
        self._packages: Mapping[str, _Package] = MappingProxyType(dict(sorted(packages.items())))

    def _read_text(self, path: Path, limit: int) -> bytes:
        _check_ancestors(path)
        try:
            path.resolve(strict=True).relative_to(self._root)
        except ValueError as exc:
            raise ValueError("Skill path escapes the configured root.") from exc
        info = _plain_stat(path)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Skill contents must be regular files.")
        if info.st_size > limit:
            raise ValueError("Skill file exceeds its byte limit.")
        with path.open("rb") as handle:
            content = handle.read(limit + 1)
        if len(content) > limit:
            raise ValueError("Skill file exceeds its byte limit.")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Skill files must be UTF-8 text.") from exc
        if "\x00" in text:
            raise ValueError("Skill text files cannot contain null bytes.")
        return content

    def _scan_package(self, directory: Path) -> Tuple[_Package, Dict[str, bytes]]:
        _check_ancestors(directory)
        contents = {"SKILL.md": self._read_text(directory / "SKILL.md", min(self._max_skill_bytes, self._max_package_bytes))}
        total = len(contents["SKILL.md"])
        entry_count = 0
        case_paths = set()
        pending = []
        for area in sorted(_AREAS):
            path = directory / area
            try:
                info = _plain_stat(path)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("Skill resource areas must be directories.")
            pending.append((path, 1))
        while pending:
            current, depth = pending.pop()
            _check_ancestors(current)
            if depth > _MAX_DEPTH:
                raise ValueError("Skill resource tree exceeds its depth limit.")
            with os.scandir(current) as entries:
                for entry in entries:
                    entry_count += 1
                    if entry_count > _MAX_ENTRIES:
                        raise ValueError("Skill package contains too many resource entries.")
                    path = Path(entry.path)
                    info = _plain_stat(path)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append((path, depth + 1))
                        continue
                    if path.suffix.lower() not in _TEXT_SUFFIXES:
                        continue
                    relative = _resource_path(path.relative_to(directory).as_posix())
                    if relative.casefold() in case_paths:
                        raise ValueError("Duplicate Skill resource path (including case variants).")
                    case_paths.add(relative.casefold())
                    data = self._read_text(path, min(self._max_resource_bytes, self._max_package_bytes - total))
                    contents[relative] = data
                    total += len(data)
        name, description, body = _parse_skill(contents["SKILL.md"].decode("utf-8"), directory.name)
        skill = Skill(name, description, body, _version(contents), tuple(sorted(path for path in contents if path != "SKILL.md")))
        return _Package(skill), contents

    def list_skills(self) -> List[Skill]:
        return [package.skill for package in self._packages.values()]

    def get(self, name: str) -> Optional[Skill]:
        package = self._packages.get(name)
        return package.skill if package is not None else None

    def read_resource(
        self, name: str, path: str, *, expected_version: Optional[str] = None,
    ) -> str:
        try:
            relative = _resource_path(path)
            package = self._packages.get(name)
            if package is None:
                raise ValueError("Unknown Skill name.")
            if expected_version is not None and expected_version != package.skill.version:
                raise ValueError("Skill version changed; restart the run with the current Skill catalog.")
            if relative not in package.skill.resources:
                raise ValueError("Resource is not in this Skill's approved text manifest.")
            current, contents = self._scan_package(self._root / name)
            if current.skill.version != package.skill.version:
                raise ValueError("Skill package changed; restart the service to load a new snapshot.")
            return contents[relative].decode("utf-8")
        except (OSError, ValueError) as exc:
            raise RecoverableToolError("Cannot read Skill resource; verify the request or restart after package changes. " + str(exc)) from exc


class InMemorySkillRepository:
    def __init__(
        self, skills: Iterable[Skill] = (),
        resources: Optional[Mapping[Tuple[str, str], str]] = None,
    ) -> None:
        records: Dict[str, Skill] = {}
        package_bytes: Dict[str, int] = {}
        resource_counts: Dict[str, int] = {}
        for skill in skills:
            if len(records) >= _DEFAULT_MAX_SKILLS:
                raise ValueError("Skill repository exceeds max_skills.")
            _validate_metadata(skill.name, skill.description, skill.body)
            if not isinstance(skill.version, str) or not skill.version:
                raise ValueError("Skill version must be nonempty text.")
            if skill.name in records:
                raise ValueError("Duplicate Skill name.")
            if len(skill.resources) > _MAX_ENTRIES:
                raise ValueError("Skill package contains too many resource entries.")
            manifest_paths = set()
            for path in skill.resources:
                _resource_path(path)
                if path.casefold() in manifest_paths:
                    raise ValueError("Duplicate Skill resource manifest path.")
                manifest_paths.add(path.casefold())
            size = len((skill.name + skill.description + skill.body).encode("utf-8"))
            if size > _DEFAULT_MAX_SKILL_BYTES:
                raise ValueError("Skill text exceeds its byte limit.")
            package_bytes[skill.name] = size
            resource_counts[skill.name] = 0
            records[skill.name] = skill
        values: Dict[Tuple[str, str], str] = {}
        case_paths = set()
        for (name, path), content in (resources or {}).items():
            relative = _resource_path(path)
            if name not in records:
                raise ValueError("Resource belongs to an unknown Skill.")
            key = (name, relative.casefold())
            if key in case_paths:
                raise ValueError("Duplicate Skill resource path (including case variants).")
            case_paths.add(key)
            resource_counts[name] += 1
            if resource_counts[name] > _MAX_ENTRIES:
                raise ValueError("Skill package contains too many resource entries.")
            if not isinstance(content, str) or "\x00" in content:
                raise ValueError("Skill resources must be text without null bytes.")
            try:
                size = len(content.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ValueError("Skill resources must be valid UTF-8 text.") from exc
            package_bytes[name] += size
            if size > _DEFAULT_MAX_RESOURCE_BYTES or package_bytes[name] > _DEFAULT_MAX_PACKAGE_BYTES:
                raise ValueError("Skill resource or package exceeds its byte limit.")
            values[(name, relative)] = content
        for name, skill in records.items():
            if any((name, path) not in values for path in skill.resources):
                raise ValueError("Skill resource manifest refers to missing text.")
            records[name] = replace(skill, resources=tuple(sorted(path for owner, path in values if owner == name)))
        self._skills: Mapping[str, Skill] = MappingProxyType(dict(sorted(records.items())))
        self._resources: Mapping[Tuple[str, str], str] = MappingProxyType(values)

    def list_skills(self) -> List[Skill]:
        return list(self._skills.values())

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def read_resource(
        self, name: str, path: str, *, expected_version: Optional[str] = None,
    ) -> str:
        try:
            relative = _resource_path(path)
            skill = self._skills.get(name)
            if skill is None:
                raise ValueError("Unknown Skill name.")
            if expected_version is not None and expected_version != skill.version:
                raise ValueError("Skill version changed; restart the run with the current Skill catalog.")
            if (name, relative) not in self._resources:
                raise ValueError("Resource is not in this Skill's approved text manifest.")
            return self._resources[(name, relative)]
        except ValueError as exc:
            raise RecoverableToolError(str(exc)) from exc
