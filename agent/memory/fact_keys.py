"""Keep newly named fact slots consistent without closing the vocabulary of domains."""

from __future__ import annotations

import re
from typing import Tuple

from .models import MemoryKind


_CANONICAL_FACT_KEY = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")

COMMON_FACT_DEFINITIONS: Tuple[Tuple[MemoryKind, str, str], ...] = (
    (
        MemoryKind.USER_FACT,
        "location.birth_city",
        "The city where the user was born, independent of their current residence or workplace.",
    ),
    (
        MemoryKind.USER_FACT,
        "location.current_city",
        "The user's current primary city of residence, distinct from their birthplace or office city.",
    ),
    (
        MemoryKind.USER_FACT,
        "work.office_city",
        "The city where the user's primary office is located, distinct from their home or birthplace.",
    ),
    (
        MemoryKind.USER_PREFERENCE,
        "preference.response_language",
        "The user's default preferred language for assistant responses.",
    ),
    (
        MemoryKind.USER_PREFERENCE,
        "preference.response_length",
        "The user's default preferred level of detail in assistant responses.",
    ),
    (
        MemoryKind.USER_FACT,
        "profile.timezone",
        "The time zone the user currently uses for calendar dates and times.",
    ),
)


def is_canonical_fact_key(value: object) -> bool:
    """Accept exactly two meaningful-name segments in the domain.attribute shape."""

    return (
        isinstance(value, str)
        and len(value) <= 120
        and _CANONICAL_FACT_KEY.fullmatch(value) is not None
    )


def validate_fact_key(value: str) -> None:
    """Reject newly introduced keys outside the shared naming convention."""

    if not is_canonical_fact_key(value):
        raise ValueError(
            "New fact keys must use exactly domain.attribute, with each segment matching "
            "[a-z][a-z0-9_]* and at most 120 characters in total."
        )
