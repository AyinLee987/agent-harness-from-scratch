"""Validate tool inputs before a malformed model call can cause side effects."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict

from jsonschema import ValidationError
from jsonschema.validators import validator_for
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from .errors import RecoverableToolError


def _check_references(resource: Resource, resolver: Any) -> None:
    contents = resource.contents
    if isinstance(contents, dict):
        for keyword in ("$ref", "$dynamicRef"):
            if keyword not in contents:
                continue
            reference = contents[keyword]
            if not isinstance(reference, str) or not reference.startswith("#"):
                raise ValueError("Tool schemas must use local JSON references.")
            try:
                resolver.lookup(reference)
            except Unresolvable as exc:
                raise ValueError(f"Tool schema contains an unresolved local reference: {reference}") from exc
    # Traverse schema positions, not instance data inside defaults/enums or
    # arbitrary property names that happen to contain "$ref".
    for child in resource.subresources():
        _check_references(child, resolver.in_subresource(child))


@lru_cache(maxsize=256)
def _validator(encoded: str) -> Any:
    schema = json.loads(encoded)
    cls = validator_for(schema)
    cls.check_schema(schema)
    resource = Resource.from_contents(schema, default_specification=DRAFT202012)
    registry = Registry()
    _check_references(resource, registry.resolver_with_root(resource))
    # No implicit network I/O while validating a model's arguments.
    return cls(schema, registry=registry)


def check_tool_schema(schema: Dict[str, Any]) -> None:
    """Fail at registration for invalid or remotely resolved tool schemas."""
    _validator(json.dumps(schema, sort_keys=True, allow_nan=False))


def validate_tool_arguments(name: str, schema: Dict[str, Any], arguments: Dict[str, Any]) -> None:
    """Return only for JSON-compatible arguments satisfying the declared schema."""
    try:
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RecoverableToolError(f"Invalid arguments for '{name}': require finite JSON values.") from exc
    validator = _validator(json.dumps(schema, sort_keys=True, allow_nan=False))
    try:
        validator.validate(arguments)
    except ValidationError as exc:
        path = ".".join(str(part) for part in exc.absolute_path) or "<arguments>"
        raise RecoverableToolError(
            f"Invalid arguments for '{name}' at {path}: {exc.message[:300]}"
        ) from exc
