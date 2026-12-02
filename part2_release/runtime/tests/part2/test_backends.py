"""Offline Anthropic adapter tests; every SDK request is mocked."""
import importlib.machinery
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from part2.backends import (
    AnthropicBackend, GenerationError, TEAM_SYSTEM, build_backend,
    load_models, unsupported_reason,
)


CONFIG = {"id": "opus_api", "backend": "anthropic", "model": "claude-opus-5-5", "effort": "low", "max_new_tokens": 4000,
          "supports_temperature": False, "supports_top_p": False, "supports_min_p": False, "supports_seed": False}
DECODE = {"config_id": "api_default_low", "family": "api_default", "temperature": 1, "top_p": 1, "min_p": 0,
          "max_new_tokens": 4000, "do_sample": True, "top_k": 0, "repetition_penalty": 1}
MESSAGES = [{"role": "system", "content": TEAM_SYSTEM}, {"role": "user", "content": "Name a bird."}]


def fake_response(stop="end_turn", content=None):
    return types.SimpleNamespace(
        model="claude-opus-5-5", _request_id="req_fixture",
        content=content if content is not None else [types.SimpleNamespace(type="text", text="Hoatzin")],
        stop_reason=stop,
        usage=types.SimpleNamespace(input_tokens=20, output_tokens=6, cache_creation_input_tokens=0, cache_read_input_tokens=0),
    )


class TestAnthropicBackend(unittest.TestCase):
    def backend_with_client(self, response=None, error=None):
        backend = build_backend(CONFIG)
        create = Mock(return_value=response or fake_response(), side_effect=error)
        backend._client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
        backend._sdk = types.SimpleNamespace(APIConnectionError=ConnectionError, APITimeoutError=TimeoutError)
        return backend, create

    def test_build_and_describe_never_import_or_call_sdk(self):
        with patch("part2.backends.importlib.import_module") as imported:
            backend = build_backend(CONFIG)
            identity = backend.describe()
            self.assertEqual(identity, backend.describe())
            self.assertFalse(identity["model_access_verified"])
            self.assertEqual(identity["sdk_max_retries"], 0)
            imported.assert_not_called()

    def test_payload_matches_team_request_and_omits_sampling(self):
        payload, effective = build_backend(CONFIG).prepare_payload(MESSAGES, DECODE, 123)
        self.assertEqual(payload["system"], TEAM_SYSTEM)
        self.assertEqual(payload["messages"], [MESSAGES[1]])
        self.assertEqual(payload["output_config"], {"effort": "low"})
        self.assertEqual(payload["max_tokens"], 4000)
        for control in ["temperature", "top_p", "min_p", "top_k", "seed", "tools"]:
            self.assertNotIn(control, payload)
        self.assertEqual(effective["temperature"], "provider_default")

    def test_missing_token_limit_uses_team_4000(self):
        decoding = {k: v for k, v in DECODE.items() if k != "max_new_tokens"}
        payload, _ = build_backend(CONFIG).prepare_payload(MESSAGES, decoding)
        self.assertEqual(payload["max_tokens"], 4000)

    def test_neutral_temperature_sweep_still_unsupported(self):
        self.assertIn("baseline only", unsupported_reason(CONFIG, {**DECODE, "family": "temperature"}))
        with self.assertRaises(GenerationError):
            build_backend(CONFIG).prepare_payload(MESSAGES, {**DECODE, "family": "temperature"})

    def test_non_neutral_controls_are_not_silently_discarded(self):
        for key, value in [("temperature", .7), ("top_p", .9), ("min_p", .05), ("top_k", 20), ("repetition_penalty", 1.2)]:
            with self.subTest(key=key), self.assertRaises(GenerationError):
                build_backend(CONFIG).prepare_payload(MESSAGES, {**DECODE, key: value})

    def test_invalid_capability_claim_and_secret_in_config_rejected(self):
        for changes in [{"supports_seed": True}, {"api_key": "secret"}, {"api_key_env": "OTHER_KEY"}, {"base_url": "https://example.invalid"}, {"base_url": None}, {"effort": ["low"]}]:
            with self.assertRaises(GenerationError):
                build_backend({**CONFIG, **changes})

    def test_preflight_checks_without_client_or_network(self):
        backend = build_backend(CONFIG)
        spec = importlib.machinery.ModuleSpec("anthropic", loader=None)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "not-a-real-key"}), patch("part2.backends.importlib.util.find_spec", return_value=spec), patch("part2.backends.importlib.import_module") as importer:
            status = backend.preflight()
            self.assertEqual(status["network_calls"], 0)
            self.assertTrue(status["credential_present"])
            self.assertNotIn("not-a-real-key", json.dumps(status))
            importer.assert_not_called()

    def test_missing_secret_or_sdk_fail_preflight(self):
        backend = build_backend(CONFIG)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(GenerationError, "ANTHROPIC_API_KEY"):
            backend.preflight()
        with patch("part2.backends.importlib.util.find_spec", return_value=None), self.assertRaisesRegex(GenerationError, "SDK is missing"):
            backend.preflight(require_credentials=False)

    def test_lazy_sdk_disables_retries_and_uses_official_endpoint(self):
        client = types.SimpleNamespace(messages=types.SimpleNamespace(create=Mock(return_value=fake_response())))
        constructor = Mock(return_value=client)
        sdk = types.SimpleNamespace(Anthropic=constructor)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "secret-fixture", "ANTHROPIC_BASE_URL": "https://bad.invalid"}), patch.object(AnthropicBackend, "preflight", return_value={}), patch("part2.backends.importlib.import_module", return_value=sdk):
            result = build_backend(CONFIG).generate(MESSAGES, DECODE, seed=999)
        kwargs = constructor.call_args.kwargs
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertEqual(kwargs["timeout"], 60)
        self.assertEqual(kwargs["base_url"], "https://api.anthropic.com")
        self.assertNotIn("secret-fixture", json.dumps(result))
        self.assertFalse(result["seed_applied"])

    def test_success_and_original_stop_reason(self):
        backend, create = self.backend_with_client()
        result = backend.generate(MESSAGES, DECODE, seed=7)
        self.assertEqual(result["raw_text"], "Hoatzin")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["backend_metadata"]["stop_reason"], "end_turn")
        self.assertEqual(result["backend_metadata"]["returned_model"], "claude-opus-5-5")
        self.assertTrue(result["backend_metadata"]["model_access_verified"])
        self.assertEqual(result["input_tokens"], 20)
        self.assertFalse(result["seed_applied"])
        create.assert_called_once()

    def test_truncation_and_refusal_are_saved_not_retried(self):
        for stop, finish in [("max_tokens", "length"), ("refusal", "refusal"), ("tool_use", "tool_use")]:
            backend, create = self.backend_with_client(fake_response(stop=stop))
            result = backend.generate(MESSAGES, DECODE)
            self.assertEqual(result["finish_reason"], finish)
            self.assertFalse(result["backend_metadata"]["complete"])
            self.assertEqual(result["backend_metadata"]["truncated"], stop == "max_tokens")
            create.assert_called_once()

    def test_thinking_blocks_are_not_treated_as_answers(self):
        response = fake_response(content=[{"type": "thinking", "thinking": "not an answer"}, {"type": "text", "text": "Hoa"}, {"type": "text", "text": "tzin"}])
        backend, _ = self.backend_with_client(response)
        self.assertEqual(backend.generate(MESSAGES, DECODE)["raw_text"], "Hoatzin")

    def test_status_errors_are_sanitized_and_retry_classified(self):
        for status in [400, 401, 403, 404, 408, 409, 429, 503, 529]:
            error = Exception("secret key and response body")
            error.status_code = status
            backend, create = self.backend_with_client(error=error)
            with self.assertRaises(GenerationError) as caught:
                backend.generate(MESSAGES, DECODE)
            self.assertNotIn("secret", str(caught.exception))
            self.assertEqual(caught.exception.retryable, status in {429, 503, 529})
            self.assertEqual(caught.exception.fatal, status in {400, 401, 403, 404})
            create.assert_called_once()

    def test_transport_errors_retryable(self):
        backend, _ = self.backend_with_client(error=ConnectionError("sensitive address"))
        with self.assertRaises(GenerationError) as caught:
            backend.generate(MESSAGES, DECODE)
        self.assertTrue(caught.exception.retryable)
        self.assertNotIn("sensitive address", str(caught.exception))

    def test_model_loader_accepts_anthropic_and_local(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.json"
            path.write_text(json.dumps({"models": [CONFIG, {"id": "fixture", "backend": "mock", "model": "mock"}]}))
            self.assertEqual(len(load_models(path)), 2)
            self.assertEqual(load_models(path, ["opus_api"])[0]["backend"], "anthropic")
            with self.assertRaises(ValueError):
                load_models(path, ["unknown"])

    def test_bad_messages_rejected_before_sdk(self):
        for messages in [[], [{"role": "assistant", "content": "prefill"}], [MESSAGES[1], MESSAGES[0]], [{"role": "tool", "content": "tool"}], [{"role": ["user"], "content": "text"}]]:
            with self.assertRaises(GenerationError):
                build_backend(CONFIG).prepare_payload(messages, DECODE)

    def test_malformed_decoding_rejected_before_sdk(self):
        with self.assertRaises(GenerationError):
            build_backend(CONFIG).prepare_payload(MESSAGES, None)


if __name__ == "__main__":
    unittest.main()
