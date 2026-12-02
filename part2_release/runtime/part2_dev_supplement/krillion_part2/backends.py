"""Generation backends for the Part 2 experiment runner.

Only the HF backend imports torch/transformers. API and mock runs use the
Python standard library. No backend reads accepted answers or rarity labels.
"""
from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
import math
import os
import platform
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class GenerationError(Exception):
    """A sanitized generation failure; the runner owns retry policy."""

    def __init__(self, message: str, retryable: bool = False, fatal: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.fatal = fatal


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise GenerationError(f"{name} must be a positive integer.")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GenerationError(f"{name} must be a finite number.")
    if not math.isfinite(value):
        raise GenerationError(f"{name} must be a finite number.")
    return float(value)


def validate_decoding(decoding: dict[str, Any]) -> dict[str, Any]:
    """Return the explicit controls used by an adapter, without config labels."""
    if not isinstance(decoding, dict):
        raise GenerationError("Decoding configuration must be an object.")
    do_sample = decoding.get("do_sample", True)
    if not isinstance(do_sample, bool):
        raise GenerationError("do_sample must be a boolean.")
    temperature = _number(decoding.get("temperature", 1.0), "temperature")
    top_p = _number(decoding.get("top_p", 1.0), "top_p")
    min_p = _number(decoding.get("min_p", 0.0), "min_p")
    repetition_penalty = _number(decoding.get("repetition_penalty", 1.0), "repetition_penalty")
    top_k = decoding.get("top_k", 0)
    if temperature <= 0:
        raise GenerationError("temperature must be greater than zero; use do_sample=false for HF greedy generation.")
    if not 0 < top_p <= 1:
        raise GenerationError("top_p must be in (0, 1].")
    if not 0 <= min_p <= 1:
        raise GenerationError("min_p must be in [0, 1].")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise GenerationError("top_k must be a nonnegative integer.")
    if repetition_penalty <= 0:
        raise GenerationError("repetition_penalty must be greater than zero.")
    return {
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "max_new_tokens": _positive_int(decoding.get("max_new_tokens", 64), "max_new_tokens"),
        "do_sample": do_sample,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }


def _validate_messages(messages: Any) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise GenerationError("messages must be a nonempty list.")
    cleaned = []
    for message in messages:
        if not isinstance(message, dict):
            raise GenerationError("Each message must be an object.")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise GenerationError("Message roles must be system, user, or assistant.")
        if not isinstance(message.get("content"), str):
            raise GenerationError("Message content must be text.")
        cleaned.append({"role": message["role"], "content": message["content"]})
    return cleaned


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63):
        raise GenerationError("seed must be an integer in [0, 2**63), or null.")


def _model_name(model_cfg: dict[str, Any]) -> str:
    model = model_cfg.get("model")
    if not isinstance(model, str) or not model.strip():
        raise GenerationError("Set a model name in the model configuration.")
    model = model.strip()
    upper = model.upper()
    if upper.startswith(("YOUR_", "REPLACE", "SET_", "CHOOSE_", "TODO")) or "<" in model or ">" in model:
        raise GenerationError("Replace the placeholder model name before running a real backend.")
    return model


def _token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class MockBackend:
    """A deterministic plumbing fixture, never a research model."""

    def __init__(self, model_cfg: dict[str, Any]):
        self.cfg = copy.deepcopy(model_cfg)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "mock", "model": self.cfg.get("model", "MOCK_FIXTURE"),
            "revision": "mock-v1", "resolved_revision": "mock-v1", "is_mock": True,
            "warning": "Infrastructure fixture only; outputs are not model experiment results.",
            "python_version": platform.python_version(),
        }

    def generate(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> dict[str, Any]:
        messages = _validate_messages(messages)
        _validate_seed(seed)
        controls = validate_decoding(decoding)
        encoded = json.dumps({"messages": messages, "seed": seed}, ensure_ascii=False, sort_keys=True).encode()
        digest = hashlib.sha256(encoded).hexdigest()[:12]
        return {
            "raw_text": "MOCK_RESPONSE_" + digest,
            "input_tokens": None, "output_tokens": None, "finish_reason": "mock",
            "backend_metadata": self.describe(), "effective_params": controls,
            "seed_applied": seed is not None,
        }


def _endpoint(model_cfg: dict[str, Any]) -> tuple[str, bool]:
    env_name = model_cfg.get("base_url_env")
    if env_name is not None and not isinstance(env_name, str):
        raise GenerationError("base_url_env must be an environment-variable name.")
    base = (os.environ.get(env_name) if env_name else None) or model_cfg.get("base_url", "https://api.openai.com/v1")
    if not isinstance(base, str):
        raise GenerationError("base_url must be an HTTP(S) URL.")
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise GenerationError("base_url must be an absolute HTTP(S) URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise GenerationError("base_url must not contain credentials, query parameters, or a fragment.")
    local = parsed.hostname.lower() == "localhost"
    try:
        local = local or ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        pass
    if parsed.scheme != "https" and not local:
        raise GenerationError("Remote API endpoints must use HTTPS; HTTP is allowed only for loopback hosts.")
    try:
        _ = parsed.port
    except ValueError:
        raise GenerationError("base_url contains an invalid port.") from None
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    endpoint = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    return endpoint, local


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward bearer credentials to a redirected origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAICompatibleBackend:
    """A minimal chat-completions HTTP adapter with explicit capability flags."""

    def __init__(self, model_cfg: dict[str, Any]):
        self.cfg = copy.deepcopy(model_cfg)
        self.model = _model_name(self.cfg)
        self.endpoint, self.local = _endpoint(self.cfg)
        self.key_env = self.cfg.get("api_key_env", "OPENAI_API_KEY")
        if not isinstance(self.key_env, str) or not self.key_env:
            raise GenerationError("api_key_env must name an environment variable.")
        self.token_limit_field = self.cfg.get("token_limit_field", "max_tokens")
        if self.token_limit_field not in {"max_tokens", "max_completion_tokens"}:
            raise GenerationError("token_limit_field must be max_tokens or max_completion_tokens.")
        self.timeout = _number(self.cfg.get("timeout_seconds", 60), "timeout_seconds")
        if self.timeout <= 0:
            raise GenerationError("timeout_seconds must be positive.")
        for flag, default in [("supports_temperature", True), ("supports_top_p", True), ("supports_min_p", False), ("supports_seed", False)]:
            if not isinstance(self.cfg.get(flag, default), bool):
                raise GenerationError(f"{flag} must be a boolean.")
        self.opener = urllib.request.build_opener(_NoRedirect())

    def preflight(self):
        if not self.local and not os.environ.get(self.key_env, "").strip():
            raise GenerationError(f"Set the {self.key_env} environment variable before running this API backend.", fatal=True)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "openai_compatible", "model": self.model,
            "revision": self.cfg.get("revision"), "endpoint": self.endpoint,
            "is_mock": False, "python_version": platform.python_version(),
            "supports_temperature": self.cfg.get("supports_temperature", True),
            "supports_top_p": self.cfg.get("supports_top_p", True),
            "supports_min_p": self.cfg.get("supports_min_p", False),
            "supports_seed": self.cfg.get("supports_seed", False),
            "reproducibility_note": "Provider model aliases and server behavior may change; seeds are best effort when supported.",
        }

    def prepare_payload(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
        messages = _validate_messages(messages)
        _validate_seed(seed)
        controls = validate_decoding(decoding)
        if not controls["do_sample"]:
            raise GenerationError("Generic API mode does not expose guaranteed greedy decoding; use supported sampling configurations.")
        if controls["top_k"] != 0 or controls["repetition_penalty"] != 1.0:
            raise GenerationError("This API adapter does not expose top_k or repetition_penalty controls.")
        payload: dict[str, Any] = {"model": self.model, "messages": messages, self.token_limit_field: controls["max_new_tokens"]}
        effective: dict[str, Any] = {"token_limit_field": self.token_limit_field, "max_new_tokens": controls["max_new_tokens"], "provider_default_controls": []}
        for control, neutral, supported in [
            ("temperature", 1.0, self.cfg.get("supports_temperature", True)),
            ("top_p", 1.0, self.cfg.get("supports_top_p", True)),
            ("min_p", 0.0, self.cfg.get("supports_min_p", False)),
        ]:
            value = controls[control]
            if supported:
                payload[control] = value
                effective[control] = value
            elif value != neutral:
                raise GenerationError(f"The configured API model does not support {control}; the parameter was not silently removed.")
            else:
                effective["provider_default_controls"].append(control)
        effective["top_k"] = "not_exposed"
        effective["repetition_penalty"] = "not_exposed"
        if seed is not None and self.cfg.get("supports_seed", False):
            payload["seed"] = seed
            effective["seed"] = seed
        return payload, effective

    def generate(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> dict[str, Any]:
        payload, effective = self.prepare_payload(messages, decoding, seed)
        api_key = os.environ.get(self.key_env, "").strip()
        if not api_key and not self.local:
            raise GenerationError(f"Set the {self.key_env} environment variable before running this API backend.", fatal=True)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers, method="POST")
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            # Error response bodies may echo request data or credentials; do not log them.
            raise GenerationError(f"API returned HTTP {status}.", retryable=status in {408, 409, 425, 429} or 500 <= status < 600, fatal=status in {400, 401, 403, 404, 422}) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError):
            raise GenerationError("API transport failed or timed out.", retryable=True) from None
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str))
            refused = isinstance(message.get("refusal"), str) and bool(message["refusal"])
            if content is None and refused:
                content = message["refusal"]
            if not isinstance(content, str):
                raise ValueError("No text content")
            usage = data.get("usage") or {}
            if not isinstance(usage, dict):
                usage = {}
            finish_reason = choice.get("finish_reason") or "unknown"
            if not isinstance(finish_reason, str):
                finish_reason = "unknown"
            metadata = self.describe()
            metadata.update({
                "returned_model": data.get("model") if isinstance(data.get("model"), str) else None,
                "system_fingerprint": data.get("system_fingerprint") if isinstance(data.get("system_fingerprint"), str) else None,
                "refused": refused, "truncated": finish_reason == "length",
            })
            return {
                "raw_text": content,
                "input_tokens": _token_count(usage.get("prompt_tokens")),
                "output_tokens": _token_count(usage.get("completion_tokens")),
                "finish_reason": finish_reason, "backend_metadata": metadata,
                "effective_params": effective, "seed_applied": "seed" in payload,
            }
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise GenerationError("API response did not contain a valid chat-completion text result.") from None


class HuggingFaceBackend:
    """Single-request HF generation; batching across requests is owned by runner."""

    def __init__(self, model_cfg: dict[str, Any]):
        self.cfg = copy.deepcopy(model_cfg)
        self.model_name = _model_name(self.cfg)
        try:
            import torch
            import transformers
        except ImportError:
            raise GenerationError("HF backend needs torch, transformers, and accelerate; install requirements-hf.txt first.") from None
        self.torch, self.transformers = torch, transformers
        self.device_name = self._choose_device(self.cfg.get("device", "auto"))
        self.dtype = self._choose_dtype(self.cfg.get("dtype", "auto"))
        self.load_in_4bit = self.cfg.get("load_in_4bit", False)
        if not isinstance(self.load_in_4bit, bool):
            raise GenerationError("load_in_4bit must be a boolean.")
        if self.load_in_4bit and self.device_name != "cuda":
            raise GenerationError("This example's 4-bit loading requires CUDA; set load_in_4bit=false for CPU or MPS.")
        template_kwargs = self.cfg.get("chat_template_kwargs", {})
        if not isinstance(template_kwargs, dict):
            raise GenerationError("chat_template_kwargs must be an object.")
        if set(template_kwargs) & {"tokenize", "add_generation_prompt", "return_tensors", "return_dict"}:
            raise GenerationError("chat_template_kwargs cannot override tokenizer output formatting.")
        revision = self.cfg.get("revision") or "main"
        common = {"revision": revision, "trust_remote_code": False}
        try:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name, **common)
            model_args: dict[str, Any] = {**common, "torch_dtype": self.dtype, "low_cpu_mem_usage": True}
            if self.load_in_4bit:
                model_args["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                model_args["device_map"] = {"": 0}
            self.model = transformers.AutoModelForCausalLM.from_pretrained(self.model_name, **model_args)
            if not self.load_in_4bit:
                self.model.to(self.device_name)
            self.model.eval()
        except Exception as exc:
            # Authentication URLs and tokens can occur inside dependency errors.
            raise GenerationError(f"HF model loading failed ({type(exc).__name__}); check model access, installed dependencies, and available memory.") from None
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None)
        self.template_hash = hashlib.sha256(json.dumps(getattr(self.tokenizer, "chat_template", None), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _choose_device(self, requested: str) -> str:
        if requested not in {"auto", "cuda", "mps", "cpu"}:
            raise GenerationError("device must be auto, cuda, mps, or cpu.")
        cuda = self.torch.cuda.is_available()
        mps_backend = getattr(getattr(self.torch, "backends", None), "mps", None)
        mps = bool(mps_backend is not None and mps_backend.is_available())
        if requested == "auto":
            return "cuda" if cuda else ("mps" if mps else "cpu")
        if (requested == "cuda" and not cuda) or (requested == "mps" and not mps):
            raise GenerationError(f"Requested {requested} device is unavailable.")
        return requested

    def _choose_dtype(self, requested: str):
        if requested == "auto":
            if self.device_name == "cuda":
                return self.torch.bfloat16 if self.torch.cuda.is_bf16_supported() else self.torch.float16
            return self.torch.float16 if self.device_name == "mps" else self.torch.float32
        mapping = {"float32": self.torch.float32, "float16": self.torch.float16, "bfloat16": self.torch.bfloat16}
        if requested not in mapping:
            raise GenerationError("dtype must be auto, float32, float16, or bfloat16.")
        return mapping[requested]

    def describe(self) -> dict[str, Any]:
        hardware = self.torch.cuda.get_device_name(0) if self.device_name == "cuda" else self.device_name
        return {
            "backend": "hf", "model": self.model_name, "revision": self.cfg.get("revision") or "main",
            "resolved_revision": self.resolved_revision, "is_mock": False,
            "torch_version": self.torch.__version__, "transformers_version": self.transformers.__version__,
            "python_version": platform.python_version(), "device": self.device_name,
            "hardware": hardware, "dtype": str(self.dtype), "load_in_4bit": self.load_in_4bit,
            "quantization": "bitsandbytes-nf4-double-quant" if self.load_in_4bit else "none",
            "chat_template_sha256": self.template_hash,
            "chat_template_kwargs": copy.deepcopy(self.cfg.get("chat_template_kwargs", {})),
            "reproducibility_note": "Pin resolved_revision for final runs; deterministic seeds do not guarantee identical output across hardware/library changes.",
        }

    def generation_config(self, decoding: dict[str, Any]):
        controls = validate_decoding(decoding)
        config = copy.deepcopy(self.model.generation_config)
        if controls["min_p"] > 0 and not hasattr(config, "min_p"):
            raise GenerationError("Installed transformers does not expose min_p; upgrade to a compatible release.")
        # Remove inherited model sampling filters so the experiment varies only
        # its specified controls, while retaining required special-token IDs.
        neutral = {
            "num_beams": 1, "num_beam_groups": 1, "num_return_sequences": 1,
            "typical_p": 1.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0,
            "top_h": None, "penalty_alpha": None, "diversity_penalty": 0.0,
            "no_repeat_ngram_size": 0, "sequence_bias": None,
            "bad_words_ids": None, "suppress_tokens": None, "begin_suppress_tokens": None,
            "constraints": None, "force_words_ids": None,
            "min_length": 0, "min_new_tokens": 0, "length_penalty": 1.0,
            "encoder_repetition_penalty": 1.0, "encoder_no_repeat_ngram_size": 0,
            "renormalize_logits": True,
        }
        for key, value in {**neutral, **controls}.items():
            setattr(config, key, value)
        config.return_dict_in_generate = False
        config.output_scores = False
        if not controls["do_sample"]:
            config.temperature, config.top_p, config.min_p, config.top_k = 1.0, 1.0, 0.0, 0
            controls.update(temperature=1.0, top_p=1.0, min_p=0.0, top_k=0)
        if getattr(config, "pad_token_id", None) is None:
            eos = getattr(self.tokenizer, "eos_token_id", None)
            if eos is not None:
                config.pad_token_id = eos
        return config, controls

    def generate(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> dict[str, Any]:
        messages = _validate_messages(messages)
        _validate_seed(seed)
        config, controls = self.generation_config(decoding)
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **self.cfg.get("chat_template_kwargs", {}),
            )
            inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=False)
            input_tokens = int(inputs["input_ids"].shape[-1])
            limits = [getattr(self.model.config, "max_position_embeddings", None), getattr(self.tokenizer, "model_max_length", None)]
            limits = [x for x in limits if isinstance(x, int) and 0 < x < 100_000_000]
            if limits and input_tokens + controls["max_new_tokens"] > min(limits):
                raise GenerationError("Prompt plus requested output exceeds the model context limit; input was not silently truncated.")
            device = self.model.device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            if seed is not None:
                self.torch.manual_seed(seed)
                if self.torch.cuda.is_available():
                    self.torch.cuda.manual_seed_all(seed)
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=config)
            sequences = output.sequences if hasattr(output, "sequences") else output
            token_ids = sequences[0][input_tokens:].tolist()
            raw_text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            eos_ids = getattr(config, "eos_token_id", None)
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
            ended_with_eos = bool(token_ids and eos_ids and token_ids[-1] in eos_ids)
            truncated = len(token_ids) >= controls["max_new_tokens"] and not ended_with_eos
            metadata = self.describe()
            metadata["truncated"] = truncated
            return {
                "raw_text": raw_text, "input_tokens": input_tokens,
                "output_tokens": len(token_ids), "finish_reason": "length" if truncated else "stop",
                "backend_metadata": metadata, "effective_params": controls,
                "seed_applied": seed is not None,
            }
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(f"HF generation failed ({type(exc).__name__}); check the local model configuration, input, and available memory.") from None


def build_backend(model_cfg: dict[str, Any]):
    if not isinstance(model_cfg, dict):
        raise GenerationError("Model configuration must be an object.")
    backend = model_cfg.get("backend")
    if backend == "mock":
        return MockBackend(model_cfg)
    if backend == "hf":
        return HuggingFaceBackend(model_cfg)
    if backend == "mlx":
        from .mlx_backend import MLXBackend
        return MLXBackend(model_cfg)
    if backend == "gguf":
        from .gguf_backend import GGUFBackend
        return GGUFBackend(model_cfg)
    if backend == "openai_compatible":
        return OpenAICompatibleBackend(model_cfg)
    raise GenerationError("backend must be mock, mlx, hf, gguf, or openai_compatible.")
