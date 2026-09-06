"""Keep derived context from replacing the user instructions it summarizes.

The cache digests detect damaged stored data; they are not authentication
against an attacker who controls the whole database. A separate, ephemeral
HMAC protects the prepared batch between the provider and the run boundary.
Neither mechanism decides whether a tool operation is authorized: that still
belongs to the application's explicit tool permissions.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Dict, List, Sequence


CONTEXT_INTEGRITY_KEY = "_context_integrity"
PROTECTED_CONTEXT_KEY = "_protected_context"


class ContextIntegrityError(ValueError):
    """Context cannot safely be used to begin a model or tool operation."""


def context_digest(value: Any) -> str:
    """Fingerprint JSON context without relying on dictionary insertion order."""

    return hashlib.sha256(_encode(value)).hexdigest()


def sign_context(
    messages: Sequence[Dict[str, Any]],
    *,
    conversation_id: str,
    task: str,
    source_digest: str,
    key: bytes,
) -> str:
    """Bind an entire prepared batch to its conversation and current task."""

    body = {
        "conversation_id": conversation_id,
        "task": task,
        "source_digest": source_digest,
        "messages": _unsigned_messages(messages),
    }
    return hmac.new(key, _encode(body), hashlib.sha256).hexdigest()


def _unsigned_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {name: value for name, value in message.items() if name != CONTEXT_INTEGRITY_KEY}
        for message in messages
    ]


def _encode(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
