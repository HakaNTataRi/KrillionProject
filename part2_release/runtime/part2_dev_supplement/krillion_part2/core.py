"""Validation and experiment planning; no model libraries or credentials required."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from . import __version__

SCHEMA_VERSION = 1
SYSTEM_PROMPTS = {
    "direct": "Give one correct answer to the user's question. Return only the answer, without explanation or a list.",
    "uncommon": "Give one uncommon but correct answer to the user's question. Return only the answer, without explanation or a list.",
}

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def read_jsonl(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON on line {number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {number} must be an object")
        rows.append(row)
    return rows

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)

def _number(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")

def load_grid(path, max_new_tokens=None):
    raw = read_json(path)
    configs = raw.get("configurations", [])
    if not configs:
        raise ValueError("Grid must contain nonempty configurations")
    seen = set()
    normalized = []
    for item in configs:
        config = dict(raw.get("defaults", {}))
        config.update(item)
        if max_new_tokens is not None:
            config["max_new_tokens"] = max_new_tokens
        for key in ["config_id", "family", "temperature", "top_p", "min_p", "max_new_tokens", "do_sample", "top_k", "repetition_penalty"]:
            if key not in config:
                raise ValueError(f"Missing decoding field {key}")
        cid = config["config_id"]
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError("Config IDs must be unique nonempty strings")
        seen.add(cid)
        _number(config["temperature"], "temperature", 0.000001, 2)
        _number(config["top_p"], "top_p", 0.000001, 1)
        _number(config["min_p"], "min_p", 0, 1)
        if config["do_sample"] is not True:
            raise ValueError("This development grid is sampling-only; do_sample must be true")
        if config["top_k"] != 0 or config["repetition_penalty"] != 1:
            raise ValueError("Controlled grid requires top_k=0 and repetition_penalty=1")
        if isinstance(config["max_new_tokens"], bool) or not isinstance(config["max_new_tokens"], int) or config["max_new_tokens"] < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        normalized.append(config)
    return normalized

def load_models(path, model_ids=None):
    models = read_json(path).get("models", [])
    if not models:
        raise ValueError("No models configured")
    seen = set()
    for model in models:
        if not model.get("id") or model["id"] in seen:
            raise ValueError("Model IDs must be unique and nonempty")
        seen.add(model["id"])
        if model.get("backend") not in {"mock", "hf", "mlx", "gguf", "openai_compatible"}:
            raise ValueError("Unknown model backend")
        if not model.get("model"):
            raise ValueError("Every model needs a model identifier")
        for key in model:
            if key.lower() in {"api_key", "token", "authorization", "password", "headers", "extra_body"}:
                raise ValueError("Do not store credentials/arbitrary request fields in model JSON; use api_key_env")
    if model_ids:
        unknown = set(model_ids) - seen
        if unknown:
            raise ValueError(f"Unknown model IDs: {sorted(unknown)}")
        models = [m for m in models if m["id"] in model_ids]
    return models

def load_prompts(path, limit=None):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            raw = list(csv.DictReader(source))
    else:
        raw = read_jsonl(path)
    seen = set()
    kept = []
    for row in raw:
        for key in ["prompt_id", "class_id", "split", "purpose"]:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Every prompt requires string {key}")
        if row["prompt_id"] in seen:
            raise ValueError(f"Duplicate prompt_id {row['prompt_id']}")
        seen.add(row["prompt_id"])
        if row["purpose"] not in {"research", "smoke_fixture"}:
            raise ValueError("purpose must be research or smoke_fixture")
        if row["split"] != "dev":
            raise ValueError("Weeks 1–2 runner accepts DEV ONLY; provide a separate dev file, without test rows")
        if any(k in row for k in ["accepted_answers", "rarity_score", "tier_points", "correct_answer", "labels"]):
            raise ValueError("Keep accepted answers and scoring metadata in a separate labels file")
        if not row.get("prompt") and not row.get("messages"):
            raise ValueError("Every row needs prompt text or custom messages")
        kept.append({k: row[k] for k in ["prompt_id", "class_id", "split", "purpose", "prompt", "messages"] if k in row})
    if not kept:
        raise ValueError("No development prompts")
    if len({p["purpose"] for p in kept}) != 1:
        raise ValueError("Do not mix smoke fixtures and research data")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        kept = kept[:limit]
    return kept

def build_messages(row, style):
    if style == "custom":
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Custom style requires nonempty messages on every row")
        for message in messages:
            if set(message) != {"role", "content"} or message["role"] not in {"system", "user", "assistant"} or not isinstance(message["content"], str):
                raise ValueError("Custom messages must contain only string role/content")
        return messages
    if style not in SYSTEM_PROMPTS or not isinstance(row.get("prompt"), str):
        raise ValueError("Invalid prompt style or missing prompt")
    return [{"role": "system", "content": SYSTEM_PROMPTS[style]}, {"role": "user", "content": row["prompt"]}]

def unsupported_reason(model, config):
    if model.get("supports_temperature", True) is False:
        return "The sampling grid requires an exposed temperature control"
    if model.get("supports_top_p", True) is False:
        return "The sampling grid requires an exposed top_p control"
    default_min_p = model["backend"] in {"mock", "hf", "mlx", "gguf"}
    if config["min_p"] > 0 and not model.get("supports_min_p", default_min_p):
        return "min_p is not supported by this configured model/provider"
    return None

def build_plan(data_path, models_path, grid_path, *, limit=None, repeats=2, seed=42, model_ids=None, prompt_style="direct", max_new_tokens=None):
    if not isinstance(repeats, int) or not 1 <= repeats <= 100:
        raise ValueError("repeats must be between 1 and 100")
    prompts = load_prompts(data_path, limit)
    models = load_models(models_path, model_ids)
    configs = load_grid(grid_path, max_new_tokens)
    data_hash = digest(prompts)
    template_hash = digest({"style": prompt_style, "prompts": SYSTEM_PROMPTS if prompt_style != "custom" else "per-row"})
    spec = {"schema_version": SCHEMA_VERSION, "harness_version": __version__, "data_hash": data_hash,
            "data_purpose": prompts[0]["purpose"], "split": "dev", "prompt_style": prompt_style,
            "template_hash": template_hash, "models": models, "configurations": configs, "repeats": repeats, "base_seed": seed}
    experiment_id = digest(spec)
    requests = []
    for model in models:
        for config in configs:
            reason = unsupported_reason(model, config)
            for prompt in prompts:
                messages = build_messages(prompt, prompt_style)
                for rep in range(repeats):
                    # Identical prompt/repeat gets the same seed across configurations.
                    sample_seed = int(digest({"base_seed": seed, "prompt_id": prompt["prompt_id"], "repeat": rep})[:8], 16) % (2**31)
                    identity = {"harness_version": __version__, "dataset": data_hash, "model": model,
                                "decoding": config, "messages": messages, "seed": sample_seed, "repeat_index": rep,
                                "prompt_id": prompt["prompt_id"], "template_hash": template_hash}
                    requests.append({"request_id": digest(identity), "prompt_id": prompt["prompt_id"],
                                     "class_id": prompt["class_id"], "split": "dev", "model_id": model["id"],
                                     "backend": model["backend"], "is_mock": model["backend"] == "mock",
                                     "config_id": config["config_id"], "family": config["family"], "repeat_index": rep,
                                     "seed": sample_seed, "messages": messages, "unsupported_reason": reason})
    return {**spec, "experiment_id": experiment_id, "expected_requests": requests,
            "prompt_count": len(prompts), "class_count": len({p["class_id"] for p in prompts}),
            "request_count": len(requests), "supported_count": sum(r["unsupported_reason"] is None for r in requests),
            "unsupported_count": sum(r["unsupported_reason"] is not None for r in requests)}

def extract_answer(raw_text):
    """Only trim whitespace. No answer hunting, semantic repair, or multi-line selection."""
    return raw_text.strip() if isinstance(raw_text, str) else ""
