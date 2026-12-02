"""Part 2 backend registry, including the team's Claude Messages adapter.

The original local/HF/OpenAI-compatible implementations remain reusable in
``krillion_part2``. Importing this module, loading configuration, describing a
backend, and preflighting credentials never send an API request.
"""
from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
from pathlib import Path
from typing import Any

from krillion_part2.backends import (
    GenerationError,
    build_backend as _build_existing_backend,
    validate_decoding,
)
from krillion_part2.core import unsupported_reason as _existing_unsupported_reason


ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"
TEAM_API_MODEL = "claude-opus-5-5"
TEAM_SYSTEM = (
    "You are playing a trivia game. Reply with exactly one answer to the prompt: just the answer itself, "
    "no explanation, no list, no extra words."
)


def _sdk_version() -> str | None:
    try:
        return importlib.metadata.version("anthropic")
    except importlib.metadata.PackageNotFoundError:
        return None


def _get(obj: Any, field: str, default: Any = None) -> Any:
    return obj.get(field, default) if isinstance(obj, dict) else getattr(obj, field, default)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _model_name(cfg: dict[str, Any]) -> str:
    model = cfg.get("model", TEAM_API_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise GenerationError("Set a nonempty Anthropic model ID in the configuration.")
    model = model.strip()
    if model.upper().startswith(("YOUR_", "REPLACE", "TODO", "SET_", "CHOOSE_")) or "<" in model or ">" in model:
        raise GenerationError("Replace the placeholder Anthropic model ID before running.")
    return model


def _validate_anthropic_config(cfg: dict[str, Any]) -> None:
    _model_name(cfg)
    if cfg.get("api_key_env", ANTHROPIC_KEY_ENV) != ANTHROPIC_KEY_ENV:
        raise GenerationError("The Anthropic adapter reads credentials only from ANTHROPIC_API_KEY.")
    for key in ("api_key", "token", "password", "authorization", "headers", "extra_body"):
        if key in {str(k).lower() for k in cfg}:
            raise GenerationError("Keep credentials and arbitrary request fields out of model JSON.")
    base_url = cfg.get("base_url", ANTHROPIC_BASE_URL)
    if not isinstance(base_url, str) or base_url.rstrip("/") != ANTHROPIC_BASE_URL:
        raise GenerationError("This Anthropic adapter uses the official https://api.anthropic.com endpoint.")
    effort = cfg.get("effort", "low")
    if not isinstance(effort, str) or effort not in {"low", "medium", "high"}:
        raise GenerationError("effort must be low, medium, or high for the team's API protocol.")
    timeout = cfg.get("timeout_seconds", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise GenerationError("timeout_seconds must be a finite positive number.")
    cap = cfg.get("max_new_tokens", 4000)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise GenerationError("max_new_tokens must be a positive integer.")
    for flag in ("supports_temperature", "supports_top_p", "supports_min_p", "supports_seed"):
        if cfg.get(flag, False) is not False:
            raise GenerationError(f"{flag} must be false: this adapter preserves the team's provider-default API protocol.")


def load_models(path, model_ids=None):
    """Load the existing model schema with Anthropic added to the registry."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, list) or not models:
        raise ValueError("No models configured")
    known_backends = {"mock", "hf", "mlx", "gguf", "openai_compatible", "anthropic"}
    seen = set()
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("Every model must be a configuration object")
        mid = model.get("id")
        if not isinstance(mid, str) or not mid.strip() or mid in seen:
            raise ValueError("Model IDs must be unique nonempty strings")
        seen.add(mid)
        if model.get("backend") not in known_backends:
            raise ValueError("Unknown model backend")
        if not isinstance(model.get("model"), str) or not model["model"].strip():
            raise ValueError("Every model needs a model identifier")
        if {str(k).lower() for k in model} & {"api_key", "token", "authorization", "password", "headers", "extra_body"}:
            raise ValueError("Do not store credentials/arbitrary request fields in model JSON; use api_key_env")
        if model["backend"] == "anthropic":
            try:
                _validate_anthropic_config(model)
            except GenerationError as exc:
                raise ValueError(str(exc)) from None
    if model_ids:
        unknown = set(model_ids) - seen
        if unknown:
            raise ValueError(f"Unknown model IDs: {sorted(unknown)}")
        models = [model for model in models if model["id"] in model_ids]
    return models


def unsupported_reason(model_cfg, decoding):
    """Do not disguise a provider-default API baseline as a decoding sweep."""
    if model_cfg.get("backend") != "anthropic":
        return _existing_unsupported_reason(model_cfg, decoding)
    if not isinstance(decoding, dict):
        return "Decoding configuration must be an object"
    if decoding.get("family", "api_default") != "api_default":
        return "Anthropic is an API-default baseline only; temperature/top-p/min-p sweeps are not exposed by this adapter"
    try:
        values = validate_decoding(decoding)
    except GenerationError as exc:
        return str(exc)
    if values["do_sample"] is not True:
        return "Anthropic does not expose guaranteed greedy decoding in this protocol"
    for key, neutral in [("temperature", 1.0), ("top_p", 1.0), ("min_p", 0.0), ("top_k", 0), ("repetition_penalty", 1.0)]:
        if values[key] != neutral:
            return f"Anthropic does not expose {key}; use the api_default configuration instead"
    return None


class AnthropicBackend:
    """Claude Messages with A's effort protocol and runner-owned retries."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = copy.deepcopy(cfg)
        _validate_anthropic_config(self.cfg)
        self.model = _model_name(self.cfg)
        self.effort = self.cfg.get("effort", "low")
        self.timeout = float(self.cfg.get("timeout_seconds", 60))
        self.sdk_version = _sdk_version()
        self._client = None
        self._sdk = None

    def describe(self) -> dict[str, Any]:
        """Stable configuration identity; no key values or paid availability probe."""
        return {
            "backend": "anthropic", "model": self.model,
            "revision": self.cfg.get("revision"), "resolved_revision": None,
            "endpoint": ANTHROPIC_BASE_URL + "/v1/messages", "is_mock": False,
            "effort": self.effort, "anthropic_version": self.sdk_version,
            "python_version": platform.python_version(), "timeout_seconds": self.timeout,
            "sdk_max_retries": 0,
            "supports_temperature": False, "supports_top_p": False,
            "supports_min_p": False, "supports_seed": False,
            "protocol": "team-api-default-effort-v1",
            "model_access_verified": False,
            "reproducibility_note": "No API seed is sent; model ID is a team setting and account access is confirmed only by an actual successful request.",
        }

    def preflight(self, require_credentials: bool = True) -> dict[str, Any]:
        """Check local installation/credential presence without API calls."""
        if require_credentials and not os.environ.get(ANTHROPIC_KEY_ENV, "").strip():
            raise GenerationError("Set ANTHROPIC_API_KEY in this terminal before running the Anthropic backend.")
        try:
            installed = importlib.util.find_spec("anthropic") is not None
        except (ImportError, ValueError):
            installed = False
        if not installed:
            raise GenerationError("Anthropic SDK is missing; install it with python -m pip install anthropic.")
        return {
            "backend": "anthropic", "sdk_installed": True,
            "credential_present": bool(os.environ.get(ANTHROPIC_KEY_ENV, "").strip()),
            "network_calls": 0, "model_access_verified": False,
        }

    def prepare_payload(self, messages, decoding, seed=None):
        reason = unsupported_reason({**self.cfg, "backend": "anthropic"}, decoding)
        if reason:
            raise GenerationError(reason)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
            raise GenerationError("seed must be a nonnegative 63-bit integer or null; it is recorded but not sent to Anthropic.")
        if not isinstance(messages, list) or not messages:
            raise GenerationError("messages must be a nonempty list of text messages.")
        system_parts = []
        conversation = []
        for item in messages:
            if not isinstance(item, dict) or not isinstance(item.get("content"), str):
                raise GenerationError("Every message must contain text content.")
            role = item.get("role")
            if role == "system":
                if conversation:
                    raise GenerationError("Put system messages before user/assistant messages for the team's protocol.")
                system_parts.append(item["content"])
            elif isinstance(role, str) and role in {"user", "assistant"}:
                conversation.append({"role": role, "content": item["content"]})
            else:
                raise GenerationError("Only system, user, and assistant text roles are supported.")
        if not conversation or conversation[0]["role"] != "user":
            raise GenerationError("Anthropic input must contain a conversation beginning with a user message.")
        if conversation[-1]["role"] != "user":
            raise GenerationError("The team's trivia protocol must end with a user prompt, not an assistant prefill.")
        controls = validate_decoding({"max_new_tokens": self.cfg.get("max_new_tokens", 4000), **decoding})
        payload = {
            "model": self.model, "max_tokens": controls["max_new_tokens"],
            "messages": conversation, "output_config": {"effort": self.effort},
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        effective = {
            "max_new_tokens": controls["max_new_tokens"], "max_tokens": controls["max_new_tokens"],
            "output_config": {"effort": self.effort},
            "temperature": "provider_default", "top_p": "provider_default",
            "min_p": "not_exposed", "top_k": "not_exposed",
            "repetition_penalty": "not_exposed", "seed": "not_sent",
            "decoding_protocol": "api_default",
        }
        return payload, effective

    def _get_client(self):
        if self._client is None:
            self.preflight()
            try:
                self._sdk = importlib.import_module("anthropic")
                self._client = self._sdk.Anthropic(
                    api_key=os.environ[ANTHROPIC_KEY_ENV].strip(),
                    base_url=ANTHROPIC_BASE_URL, timeout=self.timeout, max_retries=0,
                )
            except Exception as exc:
                raise GenerationError(f"Anthropic client initialization failed ({type(exc).__name__}); check the SDK installation and terminal configuration.") from None
        return self._client

    def generate(self, messages, decoding, seed=None):
        payload, effective = self.prepare_payload(messages, decoding, seed)
        client = self._get_client()
        try:
            response = client.messages.create(**payload)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(status, int) and not isinstance(status, bool):
                raise GenerationError(
                    f"Anthropic API returned HTTP {status}.",
                    retryable=status == 429 or 500 <= status < 600,
                    fatal=status in {400, 401, 403, 404},
                ) from None
            connection_error = getattr(self._sdk, "APIConnectionError", None)
            timeout_error = getattr(self._sdk, "APITimeoutError", None)
            transient_types = tuple(t for t in (connection_error, timeout_error, TimeoutError, ConnectionError) if isinstance(t, type))
            retryable = isinstance(exc, transient_types)
            raise GenerationError(
                f"Anthropic request failed ({type(exc).__name__}); response bodies and credentials are omitted.",
                retryable=retryable,
            ) from None
        content = _get(response, "content")
        if not isinstance(content, (list, tuple)):
            raise GenerationError("Anthropic returned no structured content list.")
        texts = []
        for block in content:
            if _get(block, "type") == "text":
                text = _get(block, "text")
                if not isinstance(text, str):
                    raise GenerationError("Anthropic returned a malformed text block.")
                texts.append(text)
        stop = _get(response, "stop_reason")
        if not isinstance(stop, str) or not stop:
            raise GenerationError("Anthropic returned no stop_reason.")
        usage = _get(response, "usage", {})
        metadata = self.describe()
        returned_model = _get(response, "model")
        request_id = _get(response, "_request_id")
        metadata.update({
            "returned_model": returned_model if isinstance(returned_model, str) else None,
            "request_id": request_id if isinstance(request_id, str) else None,
            "stop_reason": stop, "truncated": stop == "max_tokens",
            "refused": stop == "refusal", "complete": stop == "end_turn",
            "model_access_verified": True,
            "cache_creation_input_tokens": _count(_get(usage, "cache_creation_input_tokens")),
            "cache_read_input_tokens": _count(_get(usage, "cache_read_input_tokens")),
        })
        return {
            "raw_text": "".join(texts),
            "input_tokens": _count(_get(usage, "input_tokens")),
            "output_tokens": _count(_get(usage, "output_tokens")),
            "finish_reason": {"end_turn": "stop", "max_tokens": "length"}.get(stop, stop),
            "backend_metadata": metadata, "effective_params": effective,
            "seed_applied": False,
        }


def build_backend(cfg):
    if not isinstance(cfg, dict):
        raise GenerationError("Model configuration must be an object.")
    if cfg.get("backend") == "anthropic":
        return AnthropicBackend(cfg)
    return _build_existing_backend(cfg)
