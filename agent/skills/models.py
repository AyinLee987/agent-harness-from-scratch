"""Immutable Skill descriptions can be shared without leaking run state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    version: str
    resources: Tuple[str, ...] = ()
