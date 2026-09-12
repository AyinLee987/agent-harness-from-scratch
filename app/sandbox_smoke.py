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
    try:
        ids = []
        for user in users:
            result = manager.execute(user, "write_file", {"path": "marker.txt", "content": user})
            ids.append(result["sandbox_id"])
        assert ids[0] != ids[1]
        for user in users:
            result = manager.execute(user, "read_file", {"path": "marker.txt"})
            assert result["stdout"].strip() == user
        control = ExecutionControl(time.monotonic() + 2, threading.Event())
        try:
            manager.execute(users[0], "python", {"code": "while True: pass"}, control)
            raise AssertionError("An infinite computation unexpectedly completed.")
        except DeadlineExceeded:
            pass
        assert manager.delete(users[0]), "Remote deletion is still pending."
        print(json.dumps({"account_isolation": "passed", "deadline_cleanup": "passed"}))
    finally:
        for user in users:
            if not manager.delete(user):
                print("Cleanup remains pending for test owner " + user)
        manager.close()


if __name__ == "__main__":
    main()
