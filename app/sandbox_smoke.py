"""Verify real Cube execution with disposable accounts, conversations, and binary uploads."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid

from agent.execution_control import DeadlineExceeded, ExecutionControl
from agent.sandbox import InMemorySandboxStore, SandboxManager
from app import server


def main() -> None:
    if not server._enabled("ENABLE_SANDBOX"):
        raise SystemExit("Set ENABLE_SANDBOX=1 and Cube deployment variables in .env first.")
    manager = SandboxManager(InMemorySandboxStore(), server._build_sandbox_provider(),
                             max_active=2, start_reaper=False)
    users = ["smoke-" + uuid.uuid4().hex[:12] for _ in range(2)]
    scopes = [(users[0], "first"), (users[1], "first"), (users[0], "second")]
    filename = uuid.uuid4().hex[:12] + ".png"
    binary = bytes(range(256)) * 1024
    files = manager.provider.files
    local = files.file_platform == "local"
    try:
        ids = []
        for user in users:
            result = manager.execute(user, "write_file", {"path": "marker.txt", "content": user}, session_id="first")
            assert result["error"] is None
            ids.append(result["sandbox_id"])
        assert ids[0] != ids[1]
        for user in users:
            result = manager.execute(user, "read_file", {"path": "workspace/marker.txt"}, session_id="first")
            assert result["error"] is None
            assert result["stdout"].strip() == user
        assert manager.delete(users[1], session_id="first")
        second = manager.execute(users[0], "write_file", {"path": "marker.txt", "content": "second"}, session_id="second")
        assert second["error"] is None and second["sandbox_id"] != ids[0]
        uploaded = manager.write_upload(users[0], "first", filename, binary)
        assert uploaded["path"] == "upload/" + filename
        generated = manager.execute(users[0], "python", {"code": (
            "from pathlib import Path; import hashlib; "
            f"data = Path('../upload/{filename}').read_bytes(); "
            "Path('../output/generated.bin').write_bytes(data); "
            "print(hashlib.sha256(data).hexdigest())"
        )}, session_id="first")
        assert generated["error"] is None
        assert generated["stdout"].strip() == hashlib.sha256(binary).hexdigest()
        isolated = manager.execute(users[0], "python", {"code": (
            "from pathlib import Path; "
            f"assert not Path('../upload/{filename}').exists(); "
            "assert not Path('../output/generated.bin').exists(); "
            "assert Path('marker.txt').read_text() == 'second'"
        )}, session_id="second")
        assert isolated["error"] is None
        if local:
            for user in users:
                assert (files.local_path(user, "first") / "workspace" / "marker.txt").read_text(encoding="utf-8") == user
            assert (files.local_path(users[0], "first") / "upload" / filename).read_bytes() == binary
            assert (files.local_path(users[0], "first") / "output" / "generated.bin").read_bytes() == binary
            assert manager.delete(users[0], session_id="first")
            restored = manager.execute(users[0], "read_file", {"path": "marker.txt"}, session_id="first")
            assert restored["error"] is None and restored["sandbox_id"] != ids[0]
            assert restored["stdout"].strip() == users[0]
            (files.local_path(users[0], "first") / "workspace" / "marker.txt").write_text("changed on host", encoding="utf-8")
            observed = manager.execute(users[0], "read_file", {"path": "marker.txt"}, session_id="first")
            assert observed["error"] is None and observed["stdout"].strip() == "changed on host"
        control = ExecutionControl(time.monotonic() + 2, threading.Event())
        try:
            manager.execute(users[0], "python", {"code": "while True: pass"}, control, session_id="first")
            raise AssertionError("An infinite computation unexpectedly completed.")
        except DeadlineExceeded:
            pass
        assert manager.delete(users[0], session_id="first"), "Remote deletion is still pending."
        checks = {"account_isolation": "passed", "session_isolation": "passed", "binary_upload": "passed",
                  "deadline_cleanup": "passed", "file_platform": files.file_platform}
        if local:
            assert (files.local_path(users[0], "first") / "output" / "generated.bin").read_bytes() == binary
            checks["host_file_persistence"] = "passed"
        print(json.dumps(checks))
    finally:
        cleaned = []
        for user, session in scopes:
            if manager.delete(user, session_id=session):
                cleaned.append((user, session))
            else:
                print("Cleanup remains pending for test owner " + user + "/" + session)
        manager.close()
        if local:
            for user, session in cleaned:
                directory = files.local_path(user, session)
                if directory.parent.parent != files.file_root or not directory.parent.name.startswith("smoke-"):
                    raise RuntimeError("Unexpected smoke workspace cleanup path.")
                if not directory.exists():
                    continue
                # Remove only this invocation's known fixtures after confirmed VM cleanup.
                for relative in ("workspace/marker.txt", "output/generated.bin", "upload/" + filename, ".harness-workspace"):
                    (directory / relative).unlink(missing_ok=True)
                for name in ("output", "workspace", "upload"):
                    (directory / name).rmdir()
                directory.rmdir()
            for user in users:
                directory = files.file_root / user
                if directory.exists() and not any(directory.iterdir()):
                    directory.rmdir()


if __name__ == "__main__":
    main()
