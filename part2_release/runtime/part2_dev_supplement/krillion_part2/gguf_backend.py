"""Optional Qwen3 GGUF adapter, using llama-cpp-python's completion interface.

This adapter is intentionally limited to the system/user single-turn messages
used by the independent pilot. It uses Qwen3's official non-thinking prefix,
validates the full local model SHA-256, and never substitutes a smaller model.
Sources: https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json
https://github.com/abetlen/llama-cpp-python/blob/main/llama_cpp/llama.py
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import inspect
import platform
import re
import threading
from pathlib import Path
from typing import Any

from .backends import GenerationError, _validate_messages, validate_decoding

_GENERATION_LOCK = threading.Lock()
_TEMPLATE_VERSION = "qwen3-system-user-nonthinking-v1"
_TEMPLATE_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_ALLOWED_DECODE = {"config_id", "family", "temperature", "top_p", "min_p",
                   "max_new_tokens", "do_sample", "top_k", "repetition_penalty"}


def format_qwen3_non_thinking(messages: list[dict[str, str]]) -> str:
    """Exact official no-tool template for a system/user-only conversation."""
    messages = _validate_messages(messages)
    if any(m["role"] not in {"system", "user"} for m in messages):
        raise GenerationError("The GGUF pilot supports system/user messages only; assistant examples need a separately validated template.")
    if messages[-1]["role"] != "user":
        raise GenerationError("The final GGUF pilot message must have role=user.")
    return "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages) + _TEMPLATE_SUFFIX


def _positive_integer(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise GenerationError(f"{name} must be a positive integer.", fatal=True)
    return value


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class GGUFBackend:
    def __init__(self, model_cfg: dict[str, Any]):
        self._cfg = copy.deepcopy(model_cfg)
        self._model_name = self._cfg.get("model", "")
        if not isinstance(self._model_name, str) or "Qwen3-8B" not in self._model_name:
            raise GenerationError("This validated template is for Qwen3-8B only.", fatal=True)
        path_value = self._cfg.get("model_path")
        if not isinstance(path_value, str) or not path_value:
            raise GenerationError("Set model_path to the downloaded GGUF file.", fatal=True)
        self._path = Path(path_value).expanduser().resolve()
        if not self._path.is_file():
            raise GenerationError("The configured GGUF file is missing. Download the pinned file first.", fatal=True)
        expected_sha = self._cfg.get("model_sha256", "")
        if not isinstance(expected_sha, str) or re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha) is None:
            raise GenerationError("A full expected model_sha256 is required for a GGUF run.", fatal=True)
        self._sha256 = _file_sha256(self._path)
        if self._sha256 != expected_sha.lower():
            raise GenerationError("GGUF SHA-256 mismatch; the model was not loaded.", fatal=True)
        self._n_ctx = _positive_integer(self._cfg.get("n_ctx", 2048), "n_ctx")
        self._n_threads = _positive_integer(self._cfg.get("n_threads", 4), "n_threads")
        self._n_batch = _positive_integer(self._cfg.get("n_batch", 256), "n_batch")
        self._n_gpu_layers = self._cfg.get("n_gpu_layers", 0)
        if type(self._n_gpu_layers) is not int or self._n_gpu_layers < -1:
            raise GenerationError("n_gpu_layers must be -1 or a nonnegative integer.", fatal=True)
        try:
            package = importlib.import_module("llama_cpp")
            self._version = importlib.metadata.version("llama-cpp-python")
            self._llm = package.Llama(
                model_path=str(self._path), n_ctx=self._n_ctx,
                n_threads=self._n_threads, n_threads_batch=self._n_threads,
                n_batch=self._n_batch, n_gpu_layers=self._n_gpu_layers,
                seed=42, use_mmap=True, logits_all=False, embedding=False,
                verbose=False,
            )
            try:
                source = inspect.getsource(package.Llama._init_sampler)
                self._sampler_source_sha256 = hashlib.sha256(source.encode()).hexdigest()
            except (TypeError, OSError, AttributeError):
                self._sampler_source_sha256 = None
            info = package.llama_print_system_info()
            self._system_info = info.decode("utf-8", errors="replace") if isinstance(info, bytes) else str(info)
        except Exception as exc:
            raise GenerationError(f"GGUF initialization failed ({type(exc).__name__}); verify the llama-cpp-python installation and available memory.", fatal=True) from exc

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "gguf", "is_mock": False,
            "model": self._model_name,
            "requested_revision": self._cfg.get("revision"),
            "resolved_revision": self._cfg.get("revision"),
            "model_sha256": self._sha256,
            "resolved_model_path": str(self._path),
            "quantization": self._cfg.get("quantization", "GGUF; see pinned file"),
            "llama_cpp_python_version": self._version,
            "platform": platform.system(), "architecture": platform.machine(),
            "python_version": platform.python_version(),
            "n_ctx": self._n_ctx, "n_threads": self._n_threads,
            "n_batch": self._n_batch, "n_gpu_layers_requested": self._n_gpu_layers,
            "device": "CPU" if self._n_gpu_layers == 0 else "GPU offload requested; inspect runtime build and logs",
            "runtime_system_info": self._system_info,
            "chat_template": _TEMPLATE_VERSION, "enable_thinking": False,
            "prompt_state": "Llama.reset before every completion; no cross-request prefix-cache reuse",
            "sampler_implementation": "llama_cpp.Llama._init_sampler",
            "sampler_source_sha256": self._sampler_source_sha256,
            "cross_backend_sampling_equivalence": "not assumed",
        }

    def generate(self, messages: list[dict[str, str]], decoding: dict[str, Any], seed: int | None) -> dict[str, Any]:
        if not isinstance(decoding, dict) or set(decoding) - _ALLOWED_DECODE:
            raise GenerationError("Unsupported GGUF decoding field.")
        controls = validate_decoding(decoding)
        if not controls["do_sample"]:
            raise GenerationError("This GGUF pilot implements sampling only.")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise GenerationError("GGUF seed must be an integer in [0, 2**32) or None.")
        prompt = format_qwen3_non_thinking(messages)
        with _GENERATION_LOCK:
            try:
                tokens = self._llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
                if not tokens or len(tokens) + controls["max_new_tokens"] > self._n_ctx:
                    raise GenerationError("Prompt plus output allowance exceeds GGUF context; no automatic truncation was applied.")
                self._llm.reset()
                response = self._llm.create_completion(
                    prompt=tokens, max_tokens=controls["max_new_tokens"],
                    temperature=controls["temperature"], top_p=controls["top_p"],
                    min_p=controls["min_p"], top_k=controls["top_k"],
                    repeat_penalty=controls["repetition_penalty"],
                    frequency_penalty=0.0, presence_penalty=0.0,
                    typical_p=1.0, tfs_z=1.0, mirostat_mode=0,
                    seed=seed, stream=False, echo=False,
                    stop=["<|im_end|>", "<|endoftext|>"],
                )
                choice = response["choices"][0]
                text = choice["text"]
                if not isinstance(text, str):
                    raise TypeError("Non-text completion")
                finish = choice.get("finish_reason", "unknown")
                usage = response.get("usage", {})
                output_tokens = usage.get("completion_tokens")
                input_tokens = usage.get("prompt_tokens")
                if input_tokens is not None and input_tokens != len(tokens):
                    raise GenerationError("GGUF prompt token accounting mismatch.", fatal=True)
            except GenerationError:
                raise
            except Exception as exc:
                # Local runtime/interface failures must not consume the rest of
                # the experiment while producing the same error for every row.
                raise GenerationError(f"GGUF generation failed ({type(exc).__name__}); run stopped without changing model or decoding.", fatal=True) from exc
        metadata = self.describe()
        metadata["truncated"] = finish == "length"
        return {
            "raw_text": text, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "finish_reason": finish,
            "backend_metadata": metadata, "seed_applied": seed is not None,
            "effective_params": {**controls, "typical_p": 1.0, "tfs_z": 1.0,
                                 "mirostat_mode": 0, "frequency_penalty": 0.0,
                                 "presence_penalty": 0.0},
        }
