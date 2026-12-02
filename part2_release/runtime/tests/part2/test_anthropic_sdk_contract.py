"""Optional wire-contract check with the real pinned SDK and an in-memory transport.

No Anthropic endpoint is contacted. Run in the API environment with:
  PYTHONPATH=. python tests/part2/test_anthropic_sdk_contract.py --write-evidence PATH
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import socket
import unittest
from unittest.mock import patch

from part2.backends import GenerationError, TEAM_SYSTEM, build_backend


PINNED_VERSION = "2.14.0"
try:
    SDK_VERSION = importlib.metadata.version("anthropic")
except importlib.metadata.PackageNotFoundError:
    SDK_VERSION = None

CONFIG = {"id": "opus_api", "backend": "anthropic", "model": "claude-opus-5-5",
          "effort": "low", "max_new_tokens": 4000, "timeout_seconds": 60}
DECODING = {"config_id": "api_default_low", "family": "api_default", "temperature": 1,
            "top_p": 1, "min_p": 0, "top_k": 0, "repetition_penalty": 1,
            "max_new_tokens": 4000, "do_sample": True}
MESSAGES = [{"role": "system", "content": TEAM_SYSTEM},
            {"role": "user", "content": "Name a bird."}]


@unittest.skipUnless(SDK_VERSION == PINNED_VERSION, "optional test requires anthropic==2.14.0")
class ActualAnthropicSDKContractTests(unittest.TestCase):
    observations = []

    def request(self, status=200, stop_reason="end_turn"):
        import anthropic
        import httpx2

        requests = []
        clients = []
        real_constructor = anthropic.Anthropic

        def handle(request):
            # Never collect headers: the request carries a deliberately fake key.
            requests.append({"url": str(request.url), "method": request.method,
                             "json": json.loads(request.content),
                             "timeout": request.extensions.get("timeout")})
            if status != 200:
                return httpx2.Response(status, json={"type": "error", "error": {
                    "type": "authentication_error" if status == 401 else "api_error",
                    "message": "mock error body deliberately omitted by adapter"}},
                    headers={"request-id": "req_mock_contract"})
            return httpx2.Response(200, json={
                "id": "msg_mock_contract", "type": "message", "role": "assistant",
                "model": CONFIG["model"], "content": [{"type": "text", "text": "Hoatzin"}],
                "stop_reason": stop_reason, "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 4},
            }, headers={"request-id": "req_mock_contract"})

        transport_client = httpx2.Client(transport=httpx2.MockTransport(handle))

        def constructor(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            self.assertEqual(kwargs["timeout"], 60)
            client = real_constructor(**kwargs, http_client=transport_client)
            clients.append(client)
            return client

        result = error = None
        # Both the actual SDK and our adapter execute, but socket connections are
        # prohibited even if a future SDK accidentally bypasses MockTransport.
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-mock-not-a-real-key"}, clear=True), \
             patch.object(anthropic, "Anthropic", side_effect=constructor), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("External network forbidden")) as connect, \
             patch.object(socket.socket, "connect_ex", side_effect=AssertionError("External network forbidden")) as connect_ex, \
             patch.object(socket, "create_connection", side_effect=AssertionError("External network forbidden")) as create_connection:
            try:
                backend = build_backend(CONFIG)
                self.assertEqual(backend.preflight()["network_calls"], 0)
                result = backend.generate(MESSAGES, DECODING, seed=123)
            except GenerationError as exc:
                error = exc
            finally:
                for client in clients:
                    client.close()
                transport_client.close()
            connect.assert_not_called()
            connect_ex.assert_not_called()
            create_connection.assert_not_called()

        self.assertEqual(len(requests), 1, "SDK must not retry internally")
        self.assertEqual(requests[0]["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(requests[0]["method"], "POST")
        self.assertEqual(requests[0]["timeout"], {"connect": 60.0, "read": 60.0, "write": 60.0, "pool": 60.0})
        self.observations.append({"http_status": status, "mock_requests": len(requests),
                                  "external_connections": 0,
                                  "finish_reason": result["finish_reason"] if result else None,
                                  "fatal": error.fatal if error else False,
                                  "retryable": error.retryable if error else False})
        return requests[0], result, error

    def test_actual_sdk_serializes_team_effort_protocol(self):
        request, result, error = self.request()
        self.assertIsNone(error)
        self.assertEqual(request["json"], {"model": CONFIG["model"], "max_tokens": 4000,
                                           "messages": [MESSAGES[1]], "system": TEAM_SYSTEM,
                                           "output_config": {"effort": "low"}})
        self.assertEqual(result["raw_text"], "Hoatzin")
        self.assertEqual(result["input_tokens"], 20)
        self.assertEqual(result["output_tokens"], 4)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["backend_metadata"]["stop_reason"], "end_turn")
        self.assertEqual(result["backend_metadata"]["returned_model"], CONFIG["model"])
        self.assertEqual(result["backend_metadata"]["request_id"], "req_mock_contract")
        self.assertFalse(result["seed_applied"])

    def test_actual_sdk_definitive_errors_are_fatal_and_not_retried(self):
        for status in [400, 401, 403, 404]:
            with self.subTest(status=status):
                _, result, error = self.request(status=status)
                self.assertIsNone(result)
                self.assertTrue(error.fatal)
                self.assertFalse(error.retryable)
                self.assertNotIn("mock error body", str(error))

    def test_actual_sdk_service_errors_defer_retries_to_runner(self):
        for status in [429, 503]:
            with self.subTest(status=status):
                _, result, error = self.request(status=status)
                self.assertIsNone(result)
                self.assertFalse(error.fatal)
                self.assertTrue(error.retryable)

    def test_actual_sdk_truncation_is_preserved(self):
        _, result, error = self.request(stop_reason="max_tokens")
        self.assertIsNone(error)
        self.assertEqual(result["finish_reason"], "length")
        self.assertTrue(result["backend_metadata"]["truncated"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-evidence")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ActualAnthropicSDKContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.write_evidence:
        evidence = {
            "verification": "actual pinned Anthropic SDK with in-memory HTTP transport",
            "anthropic_version": SDK_VERSION, "python_version": platform.python_version(),
            "http_transport_package": "httpx2",
            "http_transport_version": importlib.metadata.version("httpx2") if SDK_VERSION else None,
            "tests_run": result.testsRun, "tests_passed": result.testsRun - len(result.errors) - len(result.failures) - len(result.skipped),
            "tests_skipped": len(result.skipped), "successful": result.wasSuccessful() and not result.skipped,
            "client_max_retries": 0, "timeout_seconds": 60,
            "serialized_output_config": {"effort": "low"}, "serialized_max_tokens": 4000,
            "sampling_controls_sent": [], "seed_sent": False,
            "observations": ActualAnthropicSDKContractTests.observations,
            "external_api_requests": 0, "paid_api_requests": 0,
            "real_credentials_used": False, "model_access_verified": False,
            "limitation": "Validates installed SDK serialization, response parsing, and adapter error handling only; does not verify model access, account balance, or live API acceptance.",
        }
        Path(args.write_evidence).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
