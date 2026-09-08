"""Select recurring action skeletons using independently labeled draft chains.

Slots preserve equality between repeated identifiers. Constants are preserved
unless an argument name is explicitly declared task-specific; a boolean or
operation name must not turn into a wildcard merely because it is an argument.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


DEFAULT_SLOT_KEYS = frozenset({"customer_name", "customer_id", "line_id", "device_id", "plan_id", "addon_id", "code"})


def normalize_actions(
    actions: Sequence[Dict[str, Any]], slot_keys: Set[str] = DEFAULT_SLOT_KEYS,
) -> List[Dict[str, Any]]:
    slots: Dict[str, str] = {}

    def normalize(value: Any, key: str) -> Any:
        if isinstance(value, dict):
            return {k: normalize(v, k) for k, v in sorted(value.items())}
        if isinstance(value, list):
            return [normalize(v, key) for v in value]
        if key in slot_keys and value is not None:
            identity = json.dumps([key, type(value).__name__, value], sort_keys=True)
            if identity not in slots:
                slots[identity] = "$" + str(len(slots))
            return {"slot": slots[identity], "type": type(value).__name__}
        return value

    return [{"name": a["name"], "arguments": normalize(a["arguments"], "")}
            for a in actions]


def beta_lower_bound(correct: int, opportunities: int, delta: float = 0.1) -> float:
    """Invert Beta(k+1,n-k+1) via its integer-parameter binomial identity."""
    if not 0 <= correct <= opportunities or not 0 < delta < 1:
        raise ValueError("Invalid Beta posterior parameters")
    a, b = correct + 1, opportunities - correct + 1
    count = a + b - 1

    def cdf(x: float) -> float:
        return sum(math.comb(count, j) * x ** j * (1 - x) ** (count - j)
                   for j in range(a, count + 1))

    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        if cdf(mid) < delta:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@dataclass
class Macro:
    macro_id: str
    skeleton: List[Dict[str, Any]]
    support_tasks: List[str]
    opportunities: int
    correct: int
    lower_bound: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MacroLibrary:
    def __init__(self, macros: Optional[List[Macro]] = None) -> None:
        self.macros = list(macros or [])

    @classmethod
    def mine(
        cls, traces: Sequence[Dict[str, Any]], labels: Sequence[Dict[str, Any]], *,
        min_support: int = 3, threshold: float = 0.5, delta: float = 0.1,
        max_length: int = 4,
    ) -> "MacroLibrary":
        if min_support < 1 or max_length < 2 or not 0 <= threshold <= 1:
            raise ValueError("Invalid macro selection configuration")
        candidates: Dict[str, Set[str]] = {}
        for trace in traces:
            if not trace["success"]:
                continue
            actions = trace["actions"]
            for start in range(len(actions)):
                for length in range(2, min(max_length, len(actions) - start) + 1):
                    key = json.dumps(normalize_actions(actions[start:start + length]), sort_keys=True)
                    candidates.setdefault(key, set()).add(trace["task_id"])
        macros: List[Macro] = []
        for key, support in sorted(candidates.items()):
            if len(support) < min_support:
                continue
            skeleton = json.loads(key)
            length = len(skeleton)
            outcomes: Dict[Tuple[str, int], bool] = {}
            for label in labels:
                if label["task_id"] not in support:
                    continue
                expected = label["reference"][:length]
                if len(expected) != length or normalize_actions(expected) != skeleton:
                    continue
                predicted = label["predicted"][:length]
                outcomes[(label["task_id"], label["start"])] = (
                    len(predicted) == length and normalize_actions(predicted) == skeleton
                )
            n = len(outcomes)
            k = sum(outcomes.values())
            lower = beta_lower_bound(k, n, delta)
            if n >= min_support and lower >= threshold:
                macros.append(Macro("macro_" + str(len(macros) + 1), skeleton,
                                    sorted(support), n, k, lower))
        return cls(macros)

    def select(
        self, history: Sequence[Dict[str, Any]], draft: Sequence[Dict[str, Any]],
        min_skipped: int = 1,
    ) -> Tuple[int, Optional[str]]:
        """Match a history suffix plus draft prefix, requiring an actual skip."""
        if min_skipped < 1:
            raise ValueError("min_skipped must be positive")
        best, selected = 1, None
        for macro in self.macros:
            length = len(macro.skeleton)
            for past in range(min(len(history), length - 2) + 1):
                remaining = length - past
                if remaining > len(draft) or remaining - 1 < min_skipped or remaining <= best:
                    continue
                prefix = list(history[-past:]) if past else []
                if normalize_actions(prefix + list(draft[:remaining])) == macro.skeleton:
                    best, selected = remaining, macro.macro_id
        return best, selected
