"""Allow one persistent workspace root without broadening CubeSandbox host access.

Run this helper inside the WSL node hosting CubeSandbox. It edits configuration
only; the operator chooses when to restart CubeMaster after checking active work.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
from typing import Any, Dict


_DEFAULT_CONFIG = "/usr/local/services/cubetoolbox/CubeMaster/conf.yaml"
_DEFAULT_PREFIX = "/data/shared/"


def _workspace_root(value: str) -> str:
    if not value.startswith("/") or any(ord(char) < 32 for char in value):
        raise ValueError("host root must be an absolute Linux directory path")
    path = PurePosixPath(value)
    if ".." in path.parts:
        raise ValueError("host root must not contain parent-directory components")
    if len(path.parts) < 4:
        raise ValueError("host root must name a dedicated workspace directory")
    if path.parts[1] == "mnt" and len(path.parts) < 7:
        raise ValueError("a Windows mount root must name a dedicated project subdirectory")
    local = Path(str(path))
    resolved = local.resolve(strict=True)
    if not resolved.is_dir() or resolved != local:
        raise ValueError("host root must be an existing directory without symbolic-link parents")
    return str(path).rstrip("/") + "/"


def configure(host_root: str, config_path: Path) -> Dict[str, Any]:
    """Append a narrow allowlist entry and atomically preserve all other settings."""
    if os.name != "posix":
        raise ValueError("run this helper inside the Linux/WSL CubeSandbox node")
    import fcntl

    try:
        import yaml
    except ImportError:
        raise ValueError("PyYAML is required in the node's Python environment") from None

    class _UniqueLoader(yaml.SafeLoader):
        pass

    def _mapping(loader: Any, node: Any, deep: bool = False) -> Dict[Any, Any]:
        result: Dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError("configuration contains duplicate YAML keys")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    _UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)
    prefix = _workspace_root(host_root)
    config_path = config_path.absolute()
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("config must be an existing regular file, not a symbolic link")
    lock_path = config_path.with_name(config_path.name + ".host-mount.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another host-mount configuration update is running") from None
        original = config_path.read_bytes()
        attributes = config_path.stat()
        try:
            document = yaml.load(original.decode("utf-8-sig"), Loader=_UniqueLoader)
        except (yaml.YAMLError, UnicodeError, TypeError):
            raise ValueError("configuration must contain valid, unambiguous YAML") from None
        if not isinstance(document, dict):
            raise ValueError("configuration must contain a YAML mapping")
        updated = copy.deepcopy(document)
        extra = updated.setdefault("extra_conf", {})
        if extra is None:
            extra = {}
            updated["extra_conf"] = extra
        if not isinstance(extra, dict):
            raise ValueError("extra_conf must be a YAML mapping")
        prefixes = extra.get("allowed_host_mount_prefixes") or [_DEFAULT_PREFIX]
        if not isinstance(prefixes, list) or any(not isinstance(item, str) for item in prefixes):
            raise ValueError("allowed_host_mount_prefixes must be a list of directory paths")
        if any(str(PurePosixPath(item)) + "/" == prefix for item in prefixes):
            return {"changed": False, "config": str(config_path), "host_root": prefix}
        extra["allowed_host_mount_prefixes"] = [*prefixes, prefix]
        try:
            replacement = yaml.safe_dump(updated, sort_keys=False, allow_unicode=True).encode("utf-8")
            if yaml.safe_load(replacement) != updated:
                raise ValueError("configuration did not survive YAML serialization unchanged")
        except yaml.YAMLError:
            raise ValueError("configuration cannot be safely serialized") from None

        backup_fd, backup_name = tempfile.mkstemp(prefix=config_path.name + ".before-host-mount-", dir=config_path.parent)
        with os.fdopen(backup_fd, "wb") as backup:
            os.fchmod(backup.fileno(), 0o600)
            backup.write(original)
            backup.flush()
            os.fsync(backup.fileno())
        temporary_fd, temporary_name = tempfile.mkstemp(prefix=config_path.name + ".host-mount-", dir=config_path.parent)
        try:
            with os.fdopen(temporary_fd, "wb") as temporary:
                os.fchmod(temporary.fileno(), stat.S_IMODE(attributes.st_mode))
                os.fchown(temporary.fileno(), attributes.st_uid, attributes.st_gid)
                temporary.write(replacement)
                temporary.flush()
                os.fsync(temporary.fileno())
            if config_path.read_bytes() != original:
                raise ValueError("configuration changed concurrently; no update was applied")
            os.replace(temporary_name, config_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        return {"changed": True, "config": str(config_path), "host_root": prefix, "backup": backup_name}
    finally:
        os.close(lock_fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-root", required=True, help="Existing dedicated directory on the Cubelet host")
    parser.add_argument("--config", type=Path, default=Path(_DEFAULT_CONFIG))
    args = parser.parse_args()
    try:
        result = configure(args.host_root, args.config)
    except (OSError, ValueError) as exc:
        # Configuration parser errors must never echo a line containing a secret.
        message = str(exc) if isinstance(exc, ValueError) else "filesystem operation failed; verify paths and permissions"
        print(json.dumps({"error": message}), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
