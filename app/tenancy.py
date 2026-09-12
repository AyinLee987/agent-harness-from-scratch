"""Bind existing storage keys and tool handles to server-authenticated identities."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence

from fastapi import HTTPException

from agent.auth import User, current_user
from agent.errors import RecoverableToolError
from agent.jobs.models import Job
from agent.jobs.runner import JobRunner
from agent.tools import BaseTool


def conversation_key(conversation_id: Optional[str]) -> Optional[str]:
    user = current_user.get()
    if user is None or conversation_id is None:
        return conversation_id
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", conversation_id):
        raise HTTPException(422, "Invalid conversation identifier.")
    digest = hashlib.sha256(conversation_id.encode()).hexdigest()
    return "user:" + user.user_id + ":" + digest


def memory_subject(legacy_subject: str) -> str:
    user = current_user.get()
    return "user:" + user.user_id if user else legacy_subject


class UserJobRunner:
    """A captured identity prevents tools from polling/cancelling another user's job."""

    def __init__(self, runner: JobRunner, user: User) -> None:
        self._runner = runner
        self._prefix = "user:" + user.user_id + ":"

    def submit(self, tool: BaseTool, arguments: Dict[str, Any], *, run_id: str = "") -> Job:
        return self._runner.submit(tool, arguments, run_id=self._prefix + run_id)

    def get(self, job_id: str) -> Optional[Job]:
        job = self._runner.get(job_id)
        return job if job and job.run_id.startswith(self._prefix) else None

    def cancel(self, job_id: str) -> Optional[Job]:
        return self._runner.cancel(job_id) if self.get(job_id) else None

    def await_jobs(self, job_ids: Sequence[str], timeout_seconds: float) -> List[Job]:
        if any(self.get(job_id) is None for job_id in job_ids):
            raise RecoverableToolError("Job not found.")
        return self._runner.await_jobs(job_ids, timeout_seconds)
