"""Keep fact-key meaning in the same authority that commits user memories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Protocol, Set

from .models import MemoryKind


@dataclass(frozen=True)
class MemoryFactDefinition:
    namespace: str
    subject_id: str
    kind: MemoryKind
    fact_key: str
    description: str

    def __post_init__(self) -> None:
        validate_definition_identity(self.namespace, self.subject_id, self.kind, self.fact_key)
        if (not isinstance(self.description, str) or not self.description.strip()
                or len(self.description) > 300 or "\0" in self.description):
            raise ValueError("Fact definitions require a non-empty description of at most 300 characters.")


class MemoryDefinitionStore(Protocol):
    def get_fact_definition(
        self, *, namespace: str, subject_id: str, kind: MemoryKind, fact_key: str,
    ) -> Optional[MemoryFactDefinition]:
        ...

    def list_fact_definitions(
        self, *, namespace: str, subject_id: str,
        kinds: Optional[Set[MemoryKind]] = None,
    ) -> List[MemoryFactDefinition]:
        ...

    def ensure_fact_definition(self, definition: MemoryFactDefinition) -> MemoryFactDefinition:
        ...


def validate_definition_scope(
    namespace: str, subject_id: str, kinds: Optional[Set[MemoryKind]] = None,
) -> None:
    for name, value in (("namespace", namespace), ("subject_id", subject_id)):
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError(f"Fact definition {name} must be non-empty and contain no NUL.")
    if kinds is not None and any(
        not isinstance(kind, MemoryKind)
        or kind not in {MemoryKind.USER_FACT, MemoryKind.USER_PREFERENCE} for kind in kinds
    ):
        raise ValueError("Fact definitions support only user facts and preferences.")


def validate_definition_identity(
    namespace: str, subject_id: str, kind: MemoryKind, fact_key: str,
) -> None:
    validate_definition_scope(namespace, subject_id)
    if not isinstance(kind, MemoryKind) or kind not in {MemoryKind.USER_FACT, MemoryKind.USER_PREFERENCE}:
        raise ValueError("Fact definitions support only user facts and preferences.")
    # Existing stored keys may predate the extractor's stricter naming scheme.
    if (not isinstance(fact_key, str) or len(fact_key) > 120
            or re.fullmatch(r"[a-z][a-z0-9_.-]*", fact_key) is None):
        raise ValueError("Fact keys must match [a-z][a-z0-9_.-]* and be at most 120 characters.")
