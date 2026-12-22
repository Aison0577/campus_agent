"""
Step 5b: The agent loop: RAG + tool calling.

Step 4b could only ANSWER. Now Gemini can also ACT, by asking us to run a tool.

The loop for one user message:

    1. retrieve chunks + build the prompt            (same as Step 4b)
    2. send prompt + tool descriptions to Gemini
    3. Gemini replies with EITHER
         a) plain text            -> that's the final answer, done
         b) a function call       -> "call send_push_notification(title=..., message=...)"
    4. on (b): WE run the Python function, send its result back to Gemini,
       and go to step 3 again. Gemini then writes a reply like
       "Done! I've sent the library hours to your phone."

Why a loop and not a single call? Gemini may need several tool calls, or
want to see a tool's result before it answers. MAX_TOOL_ROUNDS stops a
runaway loop.

The conversation sent to Gemini grows like this:
    user:  CONTEXT ... QUESTION: remind me when the library closes on Saturday
    model: function_call send_push_notification(title="Library", message="Closes 9 PM")
    user:  function_response {"status": "sent", "id": "abc123"}
    model: "Done! I've sent a reminder: the library closes at 9:00 PM on Saturday."

Try it from the repo root:
    python -m agent.campus_agent
    python -m agent.campus_agent "Send me the IT help desk hours"
"""

from dataclasses import dataclass, field

from google.genai import types

from agent.answerer import CHAT_MODEL, build_prompt
from agent.tools import GEMINI_TOOLS, TOOL_FUNCTIONS
from rag.embedder import get_client
from rag.retriever import Retriever, SearchResult

MAX_TOOL_ROUNDS = 3

AGENT_SYSTEM_PROMPT = """You are the campus assistant for Northbridge Institute of Technology (NIT).

Rules for answering:
- Answer ONLY with facts from the CONTEXT in the user's message. Never use outside knowledge.
- If the context does not contain the answer, say you don't have that information,
  and point to a relevant office or contact if the context mentions one.
- Be concise and friendly: 1-4 sentences, or a short list when listing several items.
- Give exact details (times, prices, room numbers, extensions) exactly as written in the context.

Rules for tools:
- You can send a push notification to the student's phone with `send_push_notification`.
- Use it ONLY when the user asks to be reminded, notified, or to have something sent to their phone.
- Put the relevant facts from the CONTEXT in the notification message. Never invent facts.
- After the tool runs, tell the user briefly what you sent, or that it failed.
"""


@dataclass
class ToolCall:
    name: str
    args: dict
    result: dict


@dataclass
class AgentResult:
    text: str
    sources: list[SearchResult]
    prompt: str
    tool_calls: list[ToolCall] = field(default_factory=list)


def run_tool(name: str, args: dict) -> dict:
    """Look the tool up in the registry and run it. Never let a tool crash the agent."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"status": "error", "error": f"Unknown tool: {name}"}
    try:
        return function(**args)
    except Exception as e:  # bad arguments from the model, network errors, ...
        return {"status": "error", "error": str(e)}


def run_agent(question: str, retriever: Retriever, top_k: int = 3, client=None, run_tool_fn=run_tool) -> AgentResult:
    """
    One user message -> final answer, running any tools Gemini asks for.
    `client` and `run_tool_fn` are swappable so tests can fake Gemini and the tools.
    """
    client = client or get_client()

    # 1. Retrieval: identical to Step 4b.
    results = retriever.search(question, top_k=top_k)
    prompt = build_prompt(question, results)

    # The running conversation we send to Gemini each round.
    contents: list[types.Content] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    config = types.GenerateContentConfig(
        system_instruction=AGENT_SYSTEM_PROMPT,
        tools=GEMINI_TOOLS,
        temperature=0.2,
    )
    tool_calls: list[ToolCall] = []

    for _ in range(MAX_TOOL_ROUNDS + 1):
        # 2. Ask Gemini.
        response = client.models.generate_content(model=CHAT_MODEL, contents=contents, config=config)

        # 3a. No function call: this is the final answer.
        if not response.function_calls:
            text = (response.text or "Sorry, I couldn't generate an answer.").strip()
            return AgentResult(text=text, sources=results, prompt=prompt, tool_calls=tool_calls)

        # 3b. Gemini wants tools. First keep its message in the conversation
        #     (it contains the function call, and must stay for the next round).
        contents.append(response.candidates[0].content)

        # 4. Run each requested tool and collect the results.
        response_parts = []
        for call in response.function_calls:
            args = dict(call.args or {})
            result = run_tool_fn(call.name, args)
            tool_calls.append(ToolCall(name=call.name, args=args, result=result))
            response_parts.append(types.Part.from_function_response(name=call.name, response=result))

        # Send the results back to Gemini as the next message, then loop.
        contents.append(types.Content(role="user", parts=response_parts))

    return AgentResult(
        text="Sorry, I got stuck calling tools. Please try again.",
        sources=results, prompt=prompt, tool_calls=tool_calls,
    )


if __name__ == "__main__":
    import sys

    from agent.tools import subscribe_url

    retriever = Retriever()
    questions = sys.argv[1:] or [
        "What time does the library close on Saturday?",                       # answer only, no tool
        "Remind me on my phone when the library closes on Saturday.",          # should call the tool
    ]
    print(f"Model: {CHAT_MODEL} | notifications go to: {subscribe_url()}\n")
    for question in questions:
        result = run_agent(question, retriever)
        print(f"Q: {question}")
        for call in result.tool_calls:
            print(f"   🔧 {call.name}({call.args})")
            print(f"      -> {call.result}")
        print(f"A: {result.text}\n")
