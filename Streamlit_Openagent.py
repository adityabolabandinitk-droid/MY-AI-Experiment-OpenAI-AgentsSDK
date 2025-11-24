# streamlit_frontend.py
from __future__ import annotations

import os
import tempfile
import json
import streamlit as st
import pandas as pd
from pyvis.network import Network

# Load environment variables from .venv file
try:
    with open('.venv', 'r') as f:
        for line in f:
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                key, value = line.split('=', 1)
                value = value.strip().strip('"').strip("'")
                os.environ[key.strip()] = value
except FileNotFoundError:
    pass  # .venv file not found, assume env vars are set elsewhere

from my_agentbackend_app import run_agent_for_input

# Example uploaded file path (developer-provided). We'll show it as "example file URL" in UI.
EXAMPLE_UPLOADED_PATH = "/mnt/data/0ae65dc9-8748-4b3a-a8cf-4b44b26965c9.png"

st.set_page_config(page_title="Agent Triage Visualizer", layout="wide")
st.title("Agent Triage — Chat + Trace + Debug")

if "history" not in st.session_state:
    st.session_state.history = []
if "trace" not in st.session_state:
    st.session_state.trace = {"nodes": [], "edges": []}
if "table" not in st.session_state:
    st.session_state.table = []
if "summary" not in st.session_state:
    st.session_state.summary = {}

left, right = st.columns([2.5, 1.5])

with left:
    st.subheader("Chat")
    user_msg = st.text_input("Enter your message", key="msg_input")
    col_send, col_clear = st.columns([1,1])
    with col_send:
        if st.button("Send"):
            text = user_msg.strip()
            if text:
                st.session_state.history.append({"role": "user", "text": text})
                final_text, graph, table_rows, summary = run_agent_for_input(text, folder="File_Index")
                st.session_state.history.append({"role": "agent", "text": final_text})
                st.session_state.trace = graph
                st.session_state.table = table_rows
                st.session_state.summary = summary
                st.rerun()
    with col_clear:
        if st.button("Clear Chat"):
            st.session_state.history = []
            st.session_state.trace = {"nodes": [], "edges": []}
            st.session_state.table = []
            st.session_state.summary = {}

    st.markdown("### Conversation")
    for m in st.session_state.history:
        if m["role"] == "user":
            st.markdown(f"**You:** {m['text']}")
        else:
            st.markdown(f"**Agent:** {m['text']}")

    st.markdown("---")
    st.markdown("Place your `.txt`/`.md`/`.csv` files into `./File_Index/` for the File Agent to search.")
    if os.path.exists(EXAMPLE_UPLOADED_PATH):
        st.markdown("Example uploaded file (will be sent as a file-url in tool calls):")
        st.write(EXAMPLE_UPLOADED_PATH)
        st.image(EXAMPLE_UPLOADED_PATH, use_column_width=False, width=300)

with right:
    st.subheader("Execution Table")
    if st.session_state.table:
        df = pd.DataFrame(st.session_state.table)
        for c in ["agent_name","instructions","transition","call_type"]:
            if c not in df.columns:
                df[c] = ""
        df = df[["agent_name","instructions","transition","call_type"]]
        st.dataframe(df, height=240)
    else:
        st.info("Execution table will appear after a query.")

    st.markdown("---")
    st.subheader("Execution Graph")
    graph = st.session_state.trace
    if graph.get("nodes"):
        try:
            net = Network(height="420px", width="100%", directed=True, notebook=False)
            for n in graph["nodes"]:
                net.add_node(n["id"], label=n["label"], title=n["label"])
            for e in graph.get("edges", []):
                net.add_edge(e["from"], e["to"], arrows="to")
            net.force_atlas_2based()
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w')
            tmp.close()
            net.save_graph(tmp.name)
            with open(tmp.name, "r", encoding="utf-8") as f:
                html = f.read()
            st.components.v1.html(html, height=460, scrolling=True)
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
        except Exception as e:
            st.error(f"Error rendering graph: {e}")
            st.write("Graph data:", graph)
    else:
        st.info("Graph will appear here after a query.")

    st.markdown("---")
    st.subheader("Debug & Tracing Details")
    summary = st.session_state.summary or {}
    if summary:
        st.markdown("**Chosen agent (span-derived or fallback):**")
        st.write(summary.get("chosen_agent"))
        if summary.get("chosen_agent_reason"):
            st.write("Reason:", summary.get("chosen_agent_reason"))
        st.write("Raw span count:", summary.get("raw_span_count"))
        st.markdown("**Reasoning snippets (from spans)**")
        st.json(summary.get("reasoning_snippets", []))
        st.markdown("**Debug info**")
        st.json(summary.get("debug_info", {}))
        # show raw spans preview if present
        if summary.get("debug_info") and summary["debug_info"].get("spans_preview"):
            st.markdown("**Raw spans preview:**")
            st.json(summary["debug_info"]["spans_preview"])
    else:
        st.info("No debug summary yet. Run a query to populate debug data.")
