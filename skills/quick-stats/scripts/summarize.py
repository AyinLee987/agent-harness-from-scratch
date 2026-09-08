"""Provide a deterministic, dependency-free result for a small Skill test."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Union


def summarize(numbers: List[int]) -> Dict[str, Union[int, float]]:
    if not 1 <= len(numbers) <= 100:
        raise ValueError("Provide between 1 and 100 integers.")
    if any(type(number) is not int or abs(number) > 1_000_000_000 for number in numbers):
        raise ValueError("Each value must be an integer between -1000000000 and 1000000000.")
    total = sum(numbers)
    return {
        "count": len(numbers),
        "sum": total,
        "min": min(numbers),
        "max": max(numbers),
        "mean": round(total / len(numbers), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize 1-100 integers as JSON.")
    parser.add_argument("numbers", nargs="+", type=int)
    args = parser.parse_args()
    try:
        result = summarize(args.numbers)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
