"""Verify a configured Cube cluster with disposable, separately owned workspaces."""

from __future__ import annotations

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
    # The smoke test owns its own reservations and never touches real accounts.
    manager = SandboxManager(InMemorySandboxStore(), server._build_sandbox_provider(), start_reaper=False)
    users = ["smoke-" + uuid.uuid4().hex[:12] for _ in range(2)]
    files = manager.provider.files
    local = files.file_platform == "local"
    try:
        ids = []
        for user in users:
            result = manager.execute(user, "write_file", {"path": "marker.txt", "content": user})
            ids.append(result["sandbox_id"])
        assert ids[0] != ids[1]
        for user in users:
            result = manager.execute(user, "read_file", {"path": "marker.txt"})
            assert result["stdout"].strip() == user
        if local:
            for user in users:
                assert (files.local_path(user) / "marker.txt").read_text(encoding="utf-8") == user
            generated = manager.execute(users[0], "python", {
                "code": "from pathlib import Path; Path('generated.bin').write_bytes(bytes(range(256)))",
            })
            assert generated["error"] is None
            assert (files.local_path(users[0]) / "generated.bin").read_bytes() == bytes(range(256))
            assert not (files.local_path(users[1]) / "generated.bin").exists()
            assert manager.delete(users[0])
            restored = manager.execute(users[0], "read_file", {"path": "marker.txt"})
            assert restored["sandbox_id"] != ids[0]
            assert restored["stdout"].strip() == users[0]
            (files.local_path(users[0]) / "marker.txt").write_text("changed on host", encoding="utf-8")
            observed = manager.execute(users[0], "read_file", {"path": "marker.txt"})
            assert observed["stdout"].strip() == "changed on host"
        control = ExecutionControl(time.monotonic() + 2, threading.Event())
        try:
            manager.execute(users[0], "python", {"code": "while True: pass"}, control)
            raise AssertionError("An infinite computation unexpectedly completed.")
        except DeadlineExceeded:
            pass
        assert manager.delete(users[0]), "Remote deletion is still pending."
        checks = {"account_isolation": "passed", "deadline_cleanup": "passed", "file_platform": files.file_platform}
        if local:
            assert (files.local_path(users[0]) / "generated.bin").read_bytes() == bytes(range(256))
            checks["host_file_persistence"] = "passed"
        print(json.dumps(checks))
    finally:
        cleaned = []
        for user in users:
            if manager.delete(user):
                cleaned.append(user)
            else:
                print("Cleanup remains pending for test owner " + user)
        manager.close()
        if local:
            for user in cleaned:
                # Delete only this invocation's known fixture files after confirmed VM cleanup.
                directory = files.local_path(user)
                if directory.parent != files.file_root or not directory.name.startswith("user-smoke-"):
                    raise RuntimeError("Unexpected smoke workspace cleanup path.")
                for name in ("marker.txt", "generated.bin", ".harness-workspace"):
                    (directory / name).unlink(missing_ok=True)
                if directory.exists():
                    directory.rmdir()


if __name__ == "__main__":
    main()
