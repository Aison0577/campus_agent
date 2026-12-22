"""
Step 5a: Tools: Python functions the LLM is allowed to ask us to run.

A "tool" has two halves:
  1. The real Python function       -> send_push_notification(...)
  2. A DESCRIPTION for Gemini        -> PUSH_NOTIFICATION_DECLARATION
     (name, what it does, which arguments it takes, as a JSON schema)

Gemini never runs code itself. It only reads the description and, when it
thinks the tool is useful, replies "please call send_push_notification with
title=..., message=...". OUR code runs the function (see campus_agent.py).

Push notifications use ntfy (https://ntfy.sh):
  - free, no account: you publish to a TOPIC name, and anyone subscribed
    to that topic gets the notification (phone app, desktop, browser).
  - The topic name works like a password: anyone who knows it can read your
    notifications, so use a long random one (NTFY_TOPIC in .env).

Try it from the repo root (sends a real notification):
    python -m agent.tools
"""

import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv
from google.genai import types

load_dotenv()

NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")

PRIORITIES = {"low": 2, "default": 3, "high": 4}


# --- 1. The real function -----------------------------------------------------

def send_push_notification(title: str, message: str, priority: str = "default") -> dict:
    """
    Publish one notification to the ntfy topic.
    Returns a small dict describing what happened. That dict is sent back to
    Gemini, so it can tell the user whether it worked.
    """
    if not NTFY_TOPIC:
        return {"status": "error", "error": "NTFY_TOPIC is not set in .env"}

    # ntfy's JSON API: POST to the server root with the topic in the body.
    # (JSON instead of HTTP headers so titles with accents and emoji work.)
    payload = {
        "topic": NTFY_TOPIC,
        "title": title,
        "message": message,
        "priority": PRIORITIES.get(priority, 3),
        "tags": ["owl"],  # shows an owl emoji in the notification
    }
    request = urllib.request.Request(
        NTFY_SERVER,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "campus-agent/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
        return {"status": "sent", "id": body.get("id"), "title": title}
    except (urllib.error.URLError, TimeoutError) as e:
        return {"status": "error", "error": str(e)}


# --- 2. The description Gemini reads ------------------------------------------

PUSH_NOTIFICATION_DECLARATION = types.FunctionDeclaration(
    name="send_push_notification",
    description=(
        "Send a push notification to the student's phone. Use it ONLY when the user explicitly asks "
        "to be reminded, notified, or to have information sent to their phone."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "title": types.Schema(type=types.Type.STRING, description="Short title, max ~50 characters."),
            "message": types.Schema(
                type=types.Type.STRING,
                description="The notification body, with the exact facts (times, places, numbers) from the context.",
            ),
            "priority": types.Schema(
                type=types.Type.STRING,
                enum=["low", "default", "high"],
                description="Use 'high' only for urgent or safety-related messages.",
            ),
        },
        required=["title", "message"],
    ),
)

# The registry: tool name (what Gemini asks for) -> the Python function to run.
TOOL_FUNCTIONS = {
    "send_push_notification": send_push_notification,
}

# What we hand to Gemini in the request.
GEMINI_TOOLS = [types.Tool(function_declarations=[PUSH_NOTIFICATION_DECLARATION])]


def subscribe_url() -> str:
    """Open this link (or subscribe to the topic in the ntfy app) to receive notifications."""
    return f"{NTFY_SERVER}/{NTFY_TOPIC}" if NTFY_TOPIC else ""


if __name__ == "__main__":
    print(f"Topic: {NTFY_TOPIC or '(not set)'}")
    print(f"Subscribe: {subscribe_url()}")
    result = send_push_notification("Campus Agent test", "If you can read this, ntfy works! 🦉")
    print("Result:", result)
