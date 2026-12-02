"""Apple-silicon MLX adapter for the Part 2 development experiments.

This module imports no optional ML libraries until ``MLXBackend`` is constructed.
The adapter deliberately uses a single request at a time and does not swap models
or change precision/decoding parameters after an out-of-memory error.

Primary implementation references (consulted 2026-11-24):
https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py
https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/sample_utils.py
https://huggingface.co/Qwen/Qwen3-8B-MLX-4bit
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import threading
from pathlib import Path
from typing import Any

from .backends import GenerationError


_GENERATION_LOCK = threading.Lock()
_SAMPLER_ORDER = "mlx_lm: top_p -> min_p -> top_k -> temperature categorical sampling"
_DECODE_KEYS = {
    "config_id", "family", "temperature", "top_p", "min_p",
    "max_new_tokens", "do_sample", "top_k", "repetition_penalty",
}


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GenerationError(f"{name} must be a finite number.")
    value = float(value)
    if not math.isfinite(value):
        raise GenerationError(f"{name} must be a finite number.")
    return value


def _validated_decode(decoding: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(decoding, dict):
        raise GenerationError("Decoding settings must be a dictionary.")
    unknown = set(decoding) - _DECODE_KEYS
    if unknown:
        raise GenerationError("Unsupported MLX decoding field(s): " + ", ".join(sorted(unknown)))
    values = {
        "temperature": _finite(decoding.get("temperature", 1.0), "temperature"),
        "top_p": _finite(decoding.get("top_p", 1.0), "top_p"),
        "min_p": _finite(decoding.get("min_p", 0.0), "min_p"),
        "max_new_tokens": decoding.get("max_new_tokens", 64),
        "do_sample": decoding.get("do_sample", True),
        "top_k": decoding.get("top_k", 0),
        "repetition_penalty": _finite(decoding.get("repetition_penalty", 1.0), "repetition_penalty"),
    }
    if type(values["do_sample"]) is not bool:
        raise GenerationError("do_sample must be true or false.")
    if values["do_sample"] and values["temperature"] <= 0:
        raise GenerationError("Sampling requires temperature > 0; no implicit greedy fallback is allowed.")
    if values["temperature"] < 0:
        raise GenerationError("temperature cannot be negative.")
    if not 0 < values["top_p"] <= 1 or not 0 <= values["min_p"] <= 1:
        raise GenerationError("top_p must be in (0, 1] and min_p in [0, 1].")
    if type(values["max_new_tokens"]) is not int or values["max_new_tokens"] < 1:
        raise GenerationError("max_new_tokens must be a positive integer.")
    if type(values["top_k"]) is not int or values["top_k"] < 0:
        raise GenerationError("top_k must be a nonnegative integer.")
    if values["repetition_penalty"] != 1.0:
        raise GenerationError("This controlled MLX adapter supports repetition_penalty=1 only.")
    if not values["do_sample"]:
        if values["temperature"] != 0 or values["top_p"] != 1 or values["min_p"] != 0 or values["top_k"] != 0:
            raise GenerationError("Explicit greedy mode requires temperature=0, top_p=1, min_p=0, top_k=0.")
    return values


class MLXBackend:
    """Load a fixed MLX snapshot and generate text without backend substitution.

    An 8B 4-bit checkpoint is a candidate for a 16 GB Apple-silicon Mac, not a
    guarantee that it fits alongside every other application. The first small
    pilot must establish memory use on the user's actual machine.
    """

    def __init__(self, model_cfg: dict[str, Any]):
        if not isinstance(model_cfg, dict):
            raise GenerationError("MLX model configuration must be a dictionary.")
        self._cfg = copy.deepcopy(model_cfg)
        self.model_name = self._cfg.get("model", "Qwen/Qwen3-8B-MLX-4bit")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise GenerationError("An MLX model repository or local model directory is required.")
        if platform.system() != "Darwin" or platform.machine().lower() not in {"arm64", "aarch64"}:
            raise GenerationError("The MLX backend requires an Apple-silicon Mac running native arm64 Python; use the mock backend for offline checks here.")
        self.revision = self._cfg.get("revision", "main")
        if not isinstance(self.revision, str) or not self.revision:
            raise GenerationError("revision must be a nonempty snapshot revision or 'main'.")
        template_kwargs = self._cfg.get("chat_template_kwargs", {"enable_thinking": False})
        if not isinstance(template_kwargs, dict):
            raise GenerationError("chat_template_kwargs must be a dictionary.")
        if set(template_kwargs) & {"tokenize", "add_generation_prompt", "return_tensors", "return_dict"}:
            raise GenerationError("chat_template_kwargs cannot override the adapter's tokenization or generation-prompt settings.")
        self._template_kwargs = copy.deepcopy(template_kwargs)
        try:
            self._mx = importlib.import_module("mlx.core")
            lm = importlib.import_module("mlx_lm")
            sample_utils = importlib.import_module("mlx_lm.sample_utils")
            hub = importlib.import_module("huggingface_hub")
        except (ImportError, OSError) as exc:
            raise GenerationError("MLX dependencies are unavailable. On Apple silicon, install the project's requirements-mac.txt in native arm64 Python.") from exc
        self._stream_generate = lm.stream_generate
        self._make_sampler = sample_utils.make_sampler
        local = Path(self.model_name).expanduser()
        self._local_model = local.is_dir()
        try:
            if self._local_model:
                self._model_path = local.resolve()
                if self.revision not in {"main", "local"}:
                    raise GenerationError("A repository revision cannot be applied to a local model directory; use the pinned repository or revision='local'.")
            else:
                self._model_path = Path(hub.snapshot_download(
                    repo_id=self.model_name,
                    revision=self.revision,
                    allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "*.jinja"],
                ))
            self._model, self._tokenizer = lm.load(str(self._model_path))
        except GenerationError:
            raise
        except Exception as exc:
            raise self._load_error(exc) from exc
        if not callable(getattr(self._tokenizer, "apply_chat_template", None)):
            raise GenerationError("The selected MLX tokenizer has no chat-template interface.")
        self._model_config = self._read_model_config()
        snapshot_parent = self._model_path.parent.name == "snapshots"
        self._resolved_revision = self._model_path.name if snapshot_parent else None
        self._local_fingerprint = self._fingerprint_local_assets() if self._local_model else None
        self._versions = {name: _version(name) for name in ["mlx", "mlx-lm", "huggingface-hub", "transformers"]}

    @staticmethod
    def _load_error(exc: Exception) -> GenerationError:
        text = str(exc).casefold()
        if isinstance(exc, MemoryError) or "out of memory" in text or "insufficient memory" in text:
            return GenerationError("MLX ran out of memory. Close other memory-heavy applications and rerun the small pilot; the adapter did not change the model, precision, or sampling settings.", fatal=True)
        return GenerationError(f"MLX model initialization failed ({type(exc).__name__}). Check the model/revision, network access, local files, and installed dependency versions.")

    def _read_model_config(self) -> dict[str, Any]:
        try:
            content = json.loads((self._model_path / "config.json").read_text(encoding="utf-8"))
            return content if isinstance(content, dict) else {}
        except (OSError, ValueError):
            return {}

    def _fingerprint_local_assets(self) -> str:
        # This fingerprints local file metadata plus small configuration contents;
        # it is intentionally NOT claimed to be a full cryptographic weight hash.
        entries = []
        for path in sorted(self._model_path.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".safetensors", ".model", ".tiktoken", ".txt", ".jinja"}:
                continue
            stat = path.stat()
            entry = [str(path.relative_to(self._model_path)), stat.st_size, stat.st_mtime_ns]
            if path.suffix != ".safetensors" and stat.st_size < 1_000_000:
                entry.append(hashlib.sha256(path.read_bytes()).hexdigest())
            entries.append(entry)
        return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

    def describe(self) -> dict[str, Any]:
        quantization = self._model_config.get("quantization", self._model_config.get("quantization_config"))
        return {
            "backend": "mlx", "is_mock": False,
            "model_id": self._cfg.get("id", "open_8b_mac"),
            "model": self.model_name,
            "requested_revision": self.revision,
            "resolved_revision": self._resolved_revision,
            "resolved_model_path": str(self._model_path),
            "local_assets_metadata_fingerprint": self._local_fingerprint,
            "local_assets_fingerprint_is_weight_hash": False,
            "versions": dict(self._versions),
            "platform": platform.system(), "architecture": platform.machine(),
            "device": str(self._mx.default_device()),
            "quantization": quantization,
            "chat_template_kwargs": copy.deepcopy(self._template_kwargs),
            "sampler_implementation": "mlx_lm.sample_utils.make_sampler",
            "sampler_order": _SAMPLER_ORDER,
            "cross_backend_sampling_equivalence": "not assumed",
        }

    def generate(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> dict[str, Any]:
        values = _validated_decode(decoding)
        if not isinstance(messages, list) or not messages:
            raise GenerationError("At least one chat message is required.")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"} or not isinstance(message.get("content"), str):
                raise GenerationError("Each message needs a supported role and text content.")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise GenerationError("seed must be an integer in [0, 2**32) or None.")
        # MLX's RNG is global. Serial execution keeps request-local seed resets
        # from interleaving within this process; no exact cross-device promise.
        with _GENERATION_LOCK:
            try:
                text = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    **self._template_kwargs,
                )
                if not isinstance(text, str):
                    raise GenerationError("The chat template did not produce a string.")
                token_ids = self._tokenizer.encode(text, add_special_tokens=False)
                if not token_ids:
                    raise GenerationError("The formatted prompt has no tokens.")
                context_limit = self._model_config.get("max_position_embeddings")
                if isinstance(context_limit, int) and len(token_ids) + values["max_new_tokens"] > context_limit:
                    raise GenerationError("Prompt plus output allowance exceeds the model context limit; no automatic prompt truncation was applied.")
                if seed is not None:
                    self._mx.random.seed(seed)
                sampler = self._make_sampler(
                    temp=values["temperature"], top_p=values["top_p"],
                    min_p=values["min_p"], top_k=values["top_k"],
                    min_tokens_to_keep=1, xtc_probability=0.0,
                )
                pieces: list[str] = []
                final = None
                for response in self._stream_generate(
                    self._model, self._tokenizer, prompt=token_ids,
                    max_tokens=values["max_new_tokens"], sampler=sampler,
                    logits_processors=[],
                ):
                    if not isinstance(response.text, str):
                        raise GenerationError("MLX produced a non-text response segment.")
                    pieces.append(response.text)
                    final = response
                if final is None:
                    raise GenerationError("MLX returned no generation response.")
            except GenerationError:
                raise
            except Exception as exc:
                error_text = str(exc).casefold()
                if isinstance(exc, MemoryError) or "out of memory" in error_text or "insufficient memory" in error_text:
                    raise self._load_error(exc) from exc
                if isinstance(exc, (TypeError, AttributeError)):
                    raise GenerationError(
                        f"MLX interface failed ({type(exc).__name__}). Check the installed dependency versions; no model or parameter fallback was attempted.",
                        fatal=True,
                    ) from exc
                raise GenerationError(f"MLX generation failed ({type(exc).__name__}); no model or parameter fallback was attempted.") from exc
        output_tokens = getattr(final, "generation_tokens", None)
        if output_tokens is not None:
            output_tokens = int(output_tokens)
        finish = getattr(final, "finish_reason", None) or "unknown"
        meta = self.describe()
        meta.update({
            "library_cumulative_peak_memory_gb": getattr(final, "peak_memory", None),
            "token_count_convention": "mlx_lm GenerationResponse.generation_tokens; may include final EOS",
            "truncated": finish == "length",
        })
        return {
            "raw_text": "".join(pieces),
            "input_tokens": len(token_ids),
            "output_tokens": output_tokens,
            "finish_reason": finish,
            "backend_metadata": meta,
            "effective_params": {**values, "min_tokens_to_keep": 1, "xtc_probability": 0.0,
                                 "sampler_order": _SAMPLER_ORDER, "logits_processors": []},
            "seed_applied": seed is not None,
        }
