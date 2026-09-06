"""Count DeepSeek V4's actual chat framing before reserving a model request.

The reviewed encoder and tokenizer are bundled at a fixed upstream revision;
counting never downloads code or data. This is still an estimate of a remote
service: a small explicit margin covers observed template differences, not an
assertion that locally counted tokens equal the provider's bill.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple


REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"
TOKENIZER_SHA256 = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
ENCODER_SHA256 = "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0"
LICENSE_SHA256 = "f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040"
ASSET_DIRECTORY = Path(__file__).with_name("_vendor") / "deepseek_v4"
_V4_MODELS = frozenset({"deepseek-v4-flash", "deepseek-v4-pro"})


@dataclass(frozen=True)
class InputTokenEstimate:
    """Audit data for one estimate; ``raw_tokens`` uses the declared method."""

    tokens: int
    raw_tokens: int
    margin: int
    method: str
    fallback_reason: Optional[str]
    thinking_mode: str
    revision: str
    tokenizer_sha256: str
    encoder_sha256: str
    tokenizers_version: Optional[str]
    rendered_utf8_bytes: int

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_deepseek_v4_model(model: str) -> bool:
    """Only known API model names share this pinned V4 encoding contract."""
    return isinstance(model, str) and model.lower() in _V4_MODELS


def _make_tokenizer(data: bytes) -> Any:
    from tokenizers import Tokenizer
    return Tokenizer.from_str(data.decode("utf-8"))


def _verified_asset(name: str, expected_sha256: str) -> bytes:
    try:
        data = (ASSET_DIRECTORY / name).read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Bundled DeepSeek V4 asset '{name}' is unavailable.") from exc
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise RuntimeError(f"Bundled DeepSeek V4 asset '{name}' failed SHA256 verification.")
    return data


def _prepare_messages(
    messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], bool]:
    prepared = copy.deepcopy(messages)
    unsupported_arguments = False
    if tools:
        if not prepared or prepared[0].get("role") != "system":
            prepared.insert(0, {"role": "system", "content": ""})
        prepared[0]["tools"] = copy.deepcopy(tools)
    for message in prepared:
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if "arguments" not in function:
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, dict):
                # The public provider wire uses a JSON string. Some caller-side
                # adapters retain a dict; preserve every value during conversion.
                function["arguments"] = json.dumps(arguments, ensure_ascii=False)
            else:
                try:
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                except json.JSONDecodeError:
                    # The official encoder already preserves invalid JSON in
                    # its own arguments wrapper. Do not hide other encoder errors.
                    continue
                if not isinstance(parsed, dict):
                    unsupported_arguments = True
                    function["arguments"] = json.dumps({"arguments": arguments}, ensure_ascii=False)
    return prepared, unsupported_arguments


class DeepSeekV4TokenEstimator:
    """A reusable local encoder with no mutable per-run accounting state.

    Install ``requirements-tokenizers.txt`` to use the bundled BPE vocabulary.
    Without that optional package, the fallback charges one token per UTF-8
    byte of the fully rendered official prompt (including DSML/tool framing),
    then adds the same margin. It is deliberately conservative and reports its
    method explicitly. It must not be confused with exact server usage.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._encoder: Any = None
        self._tokenizer: Any = None
        self._fallback_reason: Optional[str] = None
        self._tokenizers_version: Optional[str] = None

    def _load(self) -> None:
        with self._lock:
            if self._encoder is not None:
                return
            tokenizer_data = _verified_asset("tokenizer.json", TOKENIZER_SHA256)
            _verified_asset("encoding_dsv4.py", ENCODER_SHA256)
            _verified_asset("LICENSE", LICENSE_SHA256)
            # Only the local, hash-verified copy is imported. The upstream
            # module uses typing/copy/json/re and performs no I/O at import.
            from ._vendor.deepseek_v4 import encoding_dsv4
            try:
                self._tokenizer = _make_tokenizer(tokenizer_data)
            except ImportError:
                self._fallback_reason = "optional_tokenizers_dependency_unavailable"
            else:
                try:
                    self._tokenizers_version = importlib.metadata.version("tokenizers")
                except importlib.metadata.PackageNotFoundError:
                    self._tokenizers_version = "unknown"
            self._encoder = encoding_dsv4

    def estimate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        thinking_mode: str = "chat",
    ) -> InputTokenEstimate:
        """Count a copied OpenAI transcript using the requested V4 chat mode."""
        if thinking_mode not in {"chat", "thinking"}:
            raise ValueError("thinking_mode must be 'chat' or 'thinking'.")
        self._load()
        prepared, unsupported_arguments = _prepare_messages(messages, tools)
        rendered = self._encoder.encode_messages(prepared, thinking_mode=thinking_mode)
        rendered_bytes = len(rendered.encode("utf-8"))
        fallback_reason = self._fallback_reason
        if unsupported_arguments:
            # Non-object JSON is legitimate failure history for tool recovery,
            # but upstream DSML assumes an object. Count a lossless wrapper by
            # UTF-8 bytes instead of claiming the surrogate is official framing.
            fallback_reason = "unsupported_tool_arguments"
        if self._tokenizer is None or unsupported_arguments:
            raw_tokens = rendered_bytes
            method = "deepseek_v4_utf8_fallback"
        else:
            # encode_messages already includes BOS and all conversation tokens.
            raw_tokens = len(self._tokenizer.encode(rendered, add_special_tokens=False).ids)
            method = "deepseek_v4_official"
        margin = max(16, math.ceil(raw_tokens * 0.01))
        return InputTokenEstimate(
            tokens=raw_tokens + margin, raw_tokens=raw_tokens, margin=margin,
            method=method, fallback_reason=fallback_reason,
            thinking_mode=thinking_mode, revision=REVISION,
            tokenizer_sha256=TOKENIZER_SHA256, encoder_sha256=ENCODER_SHA256,
            tokenizers_version=self._tokenizers_version, rendered_utf8_bytes=rendered_bytes,
        )
