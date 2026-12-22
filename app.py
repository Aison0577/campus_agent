"""
Step 6: Streamlit chat UI.

Run from the repo root:
    streamlit run app.py

How Streamlit works (the one thing to understand):
  Streamlit re-runs THIS WHOLE SCRIPT from top to bottom every time the user
  does anything (types a message, moves a slider, clicks a button).
  So:
    - anything slow that should happen once (loading campus.db) goes in a
      function decorated with @st.cache_resource, which runs once and is then reused;
    - anything that must survive between re-runs (the chat history) lives in
      st.session_state, a dict that Streamlit keeps for each browser tab.
"""

import streamlit as st

from agent.answerer import CHAT_MODEL
from agent.campus_agent import run_agent
from agent.tools import subscribe_url
from rag.build_index import build_index
from rag.embedder import EMBEDDING_MODEL
from rag.retriever import Retriever

st.set_page_config(page_title="NIT Campus Assistant", page_icon="🦉")

EXAMPLE_QUESTIONS = [
    "What time does the library close on Saturday?",
    "Where can I swim, and is it free?",
    "I feel stressed, who can I talk to?",
    "Send the IT help desk hours to my phone",   # triggers the push notification tool
]


# --- 1. Load the knowledge base ONCE ------------------------------------------

@st.cache_resource(show_spinner="Loading the campus knowledge base...")
def load_retriever() -> Retriever:
    build_index()        # embeds only if campus.db is missing or out of date
    return Retriever()   # loads all chunks + vectors into memory


# --- 2. Sidebar: settings -----------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=6, value=3,
                      help="How many of the best-matching chunks are given to Gemini.")
    show_prompt = st.toggle("Show the prompt sent to Gemini", value=False)

    st.divider()
    st.subheader("🔔 Push notifications")
    if subscribe_url():
        st.markdown(
            f"Ask things like *\"remind me…\"* or *\"send … to my phone\"*. To receive them, open "
            f"[your ntfy topic]({subscribe_url()}) in a browser, or subscribe to it in the ntfy phone app."
        )
    else:
        st.warning("Set NTFY_TOPIC in .env to enable notifications.")

    st.divider()
    st.caption(f"Chat model: `{CHAT_MODEL}`")
    st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- 3. Page header -----------------------------------------------------------

st.title("🦉 NIT Campus Assistant")
st.caption("Ask anything about Northbridge Institute of Technology. Answers come only from the campus knowledge base.")

try:
    retriever = load_retriever()
except Exception as e:  # e.g. missing API key or no internet on first build
    st.error(f"Could not load the knowledge base: {e}")
    st.info("Check that `.env` contains GEMINI_API_KEY, then reload the page.")
    st.stop()


# --- 4. Chat history (survives re-runs thanks to session_state) ---------------

if "messages" not in st.session_state:
    st.session_state.messages = []  # each item: {"role", "content", "sources", "prompt", "tool_calls"}


def show_tool_calls(tool_calls):
    """A badge for every tool the agent ran (Step 5)."""
    for call in tool_calls:
        if call.result.get("status") == "sent":
            st.success(f"🔔 Notification sent: **{call.args.get('title', '')}**: {call.args.get('message', '')}")
        else:
            st.error(f"🔔 `{call.name}` failed: {call.result.get('error', call.result)}")


def show_sources(sources, prompt):
    """The 'show your work' part: which chunks the answer was based on."""
    with st.expander(f"📚 Sources ({len(sources)})"):
        for r in sources:
            heading, _, body = r.chunk.text.partition("\n")
            st.markdown(f"**{r.chunk.section}**, chunk {r.chunk.id}, similarity `{r.score:.2f}`")
            st.text(body)
    if show_prompt and prompt:
        with st.expander("🧾 Prompt sent to Gemini"):
            st.code(prompt, language="text")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🦉" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        show_tool_calls(msg.get("tool_calls", []))
        if msg.get("sources"):
            show_sources(msg["sources"], msg.get("prompt"))


# --- 5. Input: typed question or a clicked example ----------------------------

question = st.chat_input("Ask about the campus...")

if not st.session_state.messages and not question:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, use_container_width=True):
            question = example


# --- 6. Answer it -------------------------------------------------------------

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🦉"):
        try:
            with st.spinner("Searching the campus knowledge base..."):
                result = run_agent(question, retriever, top_k=top_k)   # RAG + tools (Step 5)
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
            st.stop()
        st.markdown(result.text)
        show_tool_calls(result.tool_calls)
        show_sources(result.sources, result.prompt)

    st.session_state.messages.append({
        "role": "assistant", "content": result.text, "sources": result.sources,
        "prompt": result.prompt, "tool_calls": result.tool_calls,
    })
    st.rerun()  # redraw so the example buttons disappear and history renders consistently
