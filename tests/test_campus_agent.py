"""
Tests for Step 5: tools and the agent loop.

Offline: a scripted fake Gemini (returns pre-written responses, in order),
a fake retriever, and a fake tool runner. No API key, no notifications sent.

Run from the repo root:
    python -m unittest tests.test_campus_agent -v
"""

import unittest
from unittest import mock

from google.genai import types

from agent import tools
from agent.campus_agent import MAX_TOOL_ROUNDS, run_agent, run_tool
from rag.chunker import Chunk
from rag.retriever import SearchResult

RESULTS = [SearchResult(Chunk(5, "Library", "## Library\nSaturday 9:00 AM to 9:00 PM."), 0.65)]


class FakeRetriever:
    def search(self, question, top_k=3):
        return RESULTS


def text_response(text):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))])


def call_response(name, args):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))]))])


class ScriptedClient:
    """Fake Gemini: returns the given responses one by one and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append(list(contents))
        return self.responses.pop(0)


NOTIFY_ARGS = {"title": "Library", "message": "Closes 9:00 PM on Saturday"}


class TestAgentLoop(unittest.TestCase):
    def test_plain_answer_uses_no_tools(self):
        client = ScriptedClient([text_response("It closes at 9:00 PM.")])
        result = run_agent("When does it close?", FakeRetriever(), client=client)
        self.assertEqual(result.text, "It closes at 9:00 PM.")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(len(client.requests), 1)

    def test_tool_call_then_final_answer(self):
        client = ScriptedClient([call_response("send_push_notification", NOTIFY_ARGS),
                                 text_response("Sent you a reminder!")])
        ran = []

        def fake_run_tool(name, args):
            ran.append((name, args))
            return {"status": "sent", "id": "x1"}

        result = run_agent("Remind me", FakeRetriever(), client=client, run_tool_fn=fake_run_tool)

        self.assertEqual(ran, [("send_push_notification", NOTIFY_ARGS)])
        self.assertEqual(result.text, "Sent you a reminder!")
        self.assertEqual(result.tool_calls[0].result, {"status": "sent", "id": "x1"})

        # The 2nd request must contain: the prompt, Gemini's function call, and our function response.
        second = client.requests[1]
        self.assertEqual(len(second), 3)
        self.assertEqual(second[1].parts[0].function_call.name, "send_push_notification")
        self.assertEqual(second[2].parts[0].function_response.response, {"status": "sent", "id": "x1"})

    def test_runaway_tool_loop_is_stopped(self):
        endless = [call_response("send_push_notification", NOTIFY_ARGS) for _ in range(MAX_TOOL_ROUNDS + 1)]
        client = ScriptedClient(endless)
        result = run_agent("Remind me", FakeRetriever(), client=client,
                           run_tool_fn=lambda n, a: {"status": "sent"})
        self.assertIn("stuck", result.text)
        self.assertEqual(len(client.requests), MAX_TOOL_ROUNDS + 1)


class TestRunTool(unittest.TestCase):
    def test_unknown_tool_returns_error(self):
        self.assertEqual(run_tool("launch_rocket", {})["status"], "error")

    def test_bad_arguments_return_error_instead_of_crashing(self):
        self.assertEqual(run_tool("send_push_notification", {"wrong": 1})["status"], "error")


class TestSendPushNotification(unittest.TestCase):
    def test_missing_topic(self):
        with mock.patch.object(tools, "NTFY_TOPIC", ""):
            self.assertEqual(tools.send_push_notification("t", "m")["status"], "error")

    def test_builds_correct_ntfy_request(self):
        captured = {}

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def read(self): return b'{"id": "abc"}'

        def fake_urlopen(request, timeout):
            captured["request"] = request
            return FakeResponse()

        with mock.patch.object(tools, "NTFY_TOPIC", "test-topic"), \
             mock.patch.object(tools.urllib.request, "urlopen", fake_urlopen):
            result = tools.send_push_notification("Hi", "Héllo 🦉", priority="high")

        import json
        body = json.loads(captured["request"].data)
        self.assertEqual(result, {"status": "sent", "id": "abc", "title": "Hi"})
        self.assertEqual(body["topic"], "test-topic")
        self.assertEqual(body["message"], "Héllo 🦉")
        self.assertEqual(body["priority"], 4)


if __name__ == "__main__":
    unittest.main()
