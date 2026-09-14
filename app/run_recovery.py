"""Keep unfinished request metadata discoverable without promising unsafe replay."""

from __future__ import annotations

import threading
import uuid
from dataclasses import replace
from typing import Any, Callable, Optional

from agent.state.checkpoints import CheckpointStore, RunCheckpoint, RunStatus


class RequestRun:
    """Own one durable record until completion, suspension, or known interruption."""

    def __init__(
        self, store: CheckpointStore, task: str, conversation_id: Optional[str],
        user_id: Optional[str], max_steps: Optional[int] = None,
        register_owner: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.store = store
        self.record = RunCheckpoint(
            run_id=uuid.uuid4().hex[:12], task=task, checkpoint={},
            conversation_id=conversation_id, user_id=user_id,
            status=RunStatus.RUNNING, max_steps=max_steps,
        )
        self.owner_id = uuid.uuid4().hex[:12]
        self._register_owner = register_owner
        self._lock = threading.RLock()
        self._started = False
        self._settled = False

    def begin(self) -> None:
        with self._lock:
            if self._register_owner is not None:
                self._register_owner(self.record.run_id)
            self.record = self.store.create_running(self.record, self.owner_id)
            self._started = True

    def suspend(self, result: Any) -> str:
        with self._lock:
            replacement = replace(
                self.record, status=RunStatus.SUSPENDED,
                checkpoint=result.checkpoint or {}, pending_job_ids=list(result.pending_job_ids),
            )
            self._release(replacement)
            return self.record.run_id

    def mark_user_message_recorded(self) -> None:
        """Remember the stream's persisted question when saving its checkpoint."""
        with self._lock:
            self.record.user_message_recorded = True

    def complete(self) -> None:
        with self._lock:
            if not self._started or self._settled:
                return
            if not self.store.complete_claim(self.record.run_id, self.owner_id, self.record.revision):
                raise RuntimeError("Lost ownership while completing the request record.")
            self._settled = True

    def interrupt(self) -> None:
        with self._lock:
            if not self._started or self._settled:
                return
            self._release(replace(
                self.record, status=RunStatus.INTERRUPTED, checkpoint={}, pending_job_ids=[],
            ))

    def preserve_claim(self) -> None:
        """Keep uncertain execution blocked until its actual outcome is reconciled."""
        with self._lock:
            self._settled = True

    def _release(self, replacement: RunCheckpoint) -> None:
        if self._settled:
            raise RuntimeError("The request record has already been finalized.")
        if not self.store.release_claim(
            self.record.run_id, self.owner_id, self.record.revision, checkpoint=replacement,
        ):
            raise RuntimeError("Lost ownership while preserving an unfinished request.")
        self._settled = True
