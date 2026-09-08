"""Make a delegated output checkable without trusting a Worker's self-rating."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from ..errors import RecoverableToolError
from ..tool_validation import check_tool_schema, validate_tool_arguments
from .models import SubagentResult


MAX_CONTRACT_BYTES = 32768
MAX_OUTPUT_BYTES = 65536
_SCHEMA_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "const", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minLength", "maxLength", "minItems", "maxItems",
    "minProperties", "maxProperties", "title", "description",
}
_STRING_LIST = {
    "type": "array", "maxItems": 32, "uniqueItems": True,
    "items": {"type": "string", "minLength": 1, "maxLength": 128},
}
CONTRACT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "expected_output": {"type": "string", "maxLength": 4096},
        "output_format": {"enum": ["text", "json"]},
        "output_schema": {"anyOf": [{"type": "object"}, {"type": "null"}]},
        "success_criteria": {
            "type": "array", "maxItems": 16,
            "items": {"type": "string", "minLength": 1, "maxLength": 512},
        },
        "required_capabilities": _STRING_LIST,
        "required_tools": _STRING_LIST,
        "allowed_tools": {"anyOf": [_STRING_LIST, {"type": "null"}]},
        "timeout_seconds": {
            "anyOf": [{"type": "number", "exclusiveMinimum": 0}, {"type": "null"}],
        },
        "max_tokens": {
            "anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}],
        },
    },
}


@dataclass(frozen=True)
class DelegationContract:
    """Requested restrictions; the runtime still owns every permission ceiling."""

    expected_output: str = ""
    output_format: str = "text"
    output_schema: Optional[Dict[str, Any]] = None
    success_criteria: List[str] = field(default_factory=list)
    required_capabilities: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    allowed_tools: Optional[List[str]] = None
    timeout_seconds: Optional[float] = None
    max_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self.__dict__, allow_nan=False))


def _bounded_json(value: Any, *, byte_limit: int, depth_limit: int, node_limit: int) -> str:
    """Check shape before serialization so deep model input cannot recurse freely."""

    pending = [(value, 0)]
    nodes = 0
    while pending:
        current, depth = pending.pop()
        nodes += 1
        if depth > depth_limit or nodes > node_limit:
            raise ValueError("JSON structure exceeds its depth or item limit.")
        if isinstance(current, dict):
            if nodes + len(current) > node_limit:
                raise ValueError("JSON structure exceeds its item limit.")
            if any(not isinstance(key, str) for key in current):
                raise ValueError("JSON object keys must be strings.")
            pending.extend((child, depth + 1) for child in current.values())
        elif isinstance(current, list):
            if nodes + len(current) > node_limit:
                raise ValueError("JSON structure exceeds its item limit.")
            pending.extend((child, depth + 1) for child in current)
        elif isinstance(current, str) and len(current) > byte_limit:
            raise ValueError(f"JSON exceeds its {byte_limit}-byte limit.")
        elif not isinstance(current, (str, int, float, bool, type(None))):
            raise ValueError("Require JSON-compatible values.")
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > byte_limit:
        raise ValueError(f"JSON exceeds its {byte_limit}-byte limit.")
    return encoded


def _check_output_schema(schema: Dict[str, Any]) -> None:
    _bounded_json(schema, byte_limit=16384, depth_limit=12, node_limit=256)
    pending = [schema]
    while pending:
        current = pending.pop()
        if isinstance(current, bool):
            continue
        if not isinstance(current, dict):
            raise ValueError("Output schema positions must be objects or booleans.")
        unsupported = set(current) - _SCHEMA_KEYWORDS
        if unsupported:
            raise ValueError(
                "Unsupported output schema keywords: " + ", ".join(sorted(unsupported))
                + ". Use structural fields, types, bounds, enum and const."
            )
        properties = current.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("Output schema properties must be an object.")
        pending.extend(properties.values())
        for keyword in ("items", "additionalProperties"):
            if keyword in current:
                pending.append(current[keyword])
    # Recursive refs, regular expressions and combinators are deliberately
    # excluded: validating a model-written schema must itself stay bounded.
    check_tool_schema(schema)


def parse_contract(value: Optional[Dict[str, Any]]) -> Optional[DelegationContract]:
    """Validate once at submission, before acquiring Worker execution resources."""

    if value is None:
        return None
    try:
        encoded = _bounded_json(value, byte_limit=MAX_CONTRACT_BYTES, depth_limit=16, node_limit=512)
        copied = json.loads(encoded)
        validate_tool_arguments("spawn_subagent.contract", CONTRACT_SCHEMA, copied)
        contract = DelegationContract(**copied)
        if contract.output_schema is not None:
            if contract.output_format != "json":
                raise ValueError("output_schema requires output_format='json'.")
            _check_output_schema(contract.output_schema)
        for values in (contract.required_capabilities, contract.required_tools, contract.allowed_tools):
            if values is not None and any(not value.strip() for value in values):
                raise ValueError("Capability and tool names must be non-empty.")
        if contract.allowed_tools is not None and not set(contract.required_tools) <= set(contract.allowed_tools):
            raise ValueError("required_tools must be included in allowed_tools.")
        return contract
    except RecoverableToolError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RecoverableToolError(f"Invalid delegation contract: {exc}") from exc
    except Exception as exc:
        # jsonschema's setup exceptions describe an invalid model argument,
        # rather than an internal Worker failure.
        raise RecoverableToolError(f"Invalid output schema: {exc}") from exc


def render_instruction(task: str, contract: Optional[DelegationContract]) -> str:
    """Keep restrictions alongside the task without asking a model to certify itself."""

    if contract is None:
        return task
    output = "Return plain text." if contract.output_format == "text" else (
        "Return exactly one JSON value, without Markdown fences or surrounding prose."
    )
    details = {
        "expected_output": contract.expected_output,
        "success_criteria": contract.success_criteria,
        "output_schema": contract.output_schema,
    }
    return (
        f"{task}\n\nDelegation output requirements:\n{output}\n"
        + json.dumps(details, ensure_ascii=False)
        + "\nThe runtime checks output structure. Do not claim that a self-rating verifies correctness."
    )


def _unique_object(pairs: List[Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def apply_result_contract(
    result: SubagentResult, contract: Optional[DelegationContract],
) -> SubagentResult:
    """Attach deterministic validation; never rerun a Worker to repair its output."""

    if contract is None:
        return result
    validation: Dict[str, Any] = {
        "status": "not_checked", "errors": [],
        "unverified_criteria": list(contract.success_criteria),
    }
    if not result.success:
        return replace(result, execution_success=False, validation=validation)
    data: Optional[Any] = None
    try:
        if not result.answer.strip():
            raise ValueError("Worker output must be non-empty.")
        if len(result.answer.encode("utf-8")) > MAX_OUTPUT_BYTES:
            raise ValueError(f"Worker output exceeds its {MAX_OUTPUT_BYTES}-byte limit.")
        if contract.output_format == "json":
            data = json.loads(result.answer, object_pairs_hook=_unique_object)
            _bounded_json(data, byte_limit=MAX_OUTPUT_BYTES, depth_limit=32, node_limit=4096)
            if contract.output_schema is not None:
                validate_tool_arguments("subagent.output", contract.output_schema, data)
        validation["status"] = "passed"
        return replace(result, data=data, validation=validation, execution_success=True)
    except (ValueError, TypeError, OverflowError, RecursionError, RecoverableToolError) as exc:
        validation["status"] = "failed"
        validation["errors"] = [str(exc)[:500]]
        return replace(
            result, success=False, data=None, validation=validation,
            execution_success=True, stop_reason="contract_validation_failed",
            error_type="contract_validation",
        )
