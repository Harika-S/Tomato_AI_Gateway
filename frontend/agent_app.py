"""M8: Streamlit chat UI for the Tomato refund-resolution agent.

The agent only talks to LLMs through the gateway; this page shows its
answers, the tool calls it made, and the gateway request traces."""
import asyncio
import os

import httpx
import streamlit as st

from app.agent.refund_agent import RefundAgent
from app.config import settings

st.set_page_config(page_title="Tomato Refund Agent", page_icon="🍅")

GATEWAY_URL = os.environ.get("GATEWAY_PUBLIC_URL", settings.gateway_public_url)

st.title("🍅 Tomato Refund Agent")
st.caption(
    "Ask refund questions, e.g. 'Can I get a refund for order ORD-5001?' "
    "or 'What orders does priya.sharma@example.com have?'"
)

if "agent" not in st.session_state:
    st.session_state.agent = RefundAgent(base_url=GATEWAY_URL)
if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("tool_calls"):
            with st.expander(f"Tool calls ({len(turn['tool_calls'])})"):
                for call in turn["tool_calls"]:
                    st.json({"name": call["name"],
                             "arguments": call["arguments"],
                             "result": call["result"]})
        if turn.get("traces"):
            with st.expander(f"Gateway traces ({len(turn['traces'])})"):
                st.code("\n".join(turn["traces"]))

question = st.chat_input("Type your refund question…")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Resolving…"):
            try:
                result = asyncio.run(st.session_state.agent.handle(question))
            except (httpx.HTTPError, RuntimeError) as exc:
                result = {"answer": f"Gateway error: {exc}", "tool_calls": [], "traces": []}
        st.markdown(result["answer"])
        if result["tool_calls"]:
            with st.expander(f"Tool calls ({len(result['tool_calls'])})"):
                for call in result["tool_calls"]:
                    st.json({"name": call["name"],
                             "arguments": call["arguments"],
                             "result": call["result"]})
        if result["traces"]:
            with st.expander(f"Gateway request traces ({len(result['traces'])})"):
                st.code("\n".join(result["traces"]))
        st.session_state.history.append({
            "role": "assistant", "content": result["answer"],
            "tool_calls": result["tool_calls"], "traces": result["traces"],
        })
