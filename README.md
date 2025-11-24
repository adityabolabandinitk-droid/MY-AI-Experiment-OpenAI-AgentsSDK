# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **Agent Triage System** with a Streamlit frontend that demonstrates multi-agent orchestration using the OpenAI Agents SDK. The system routes user queries to specialized agents (Math, File Search, or Web Search) based on content analysis, with built-in PII guardrails and execution tracing/visualization.

## Architecture

### Two-Layer Design

1. **Backend Layer** ([my_agentbackend_app.py](my_agentbackend_app.py))
   - Core agent orchestration using OpenAI Agents SDK
   - Four agents: Triage Agent (router), Math Agent, File Agent, Web Agent
   - Tool implementations: `file_search_tool` (local docs), `web_search_tool` (Tavily AI)
   - PII detection guardrail using `InputGuardrail` mechanism
   - Trace extraction from SDK spans for visualization
   - Entry point: `run_agent_for_input(user_text, folder)` → returns `(final_text, graph, table_rows, summary)`

2. **Frontend Layer** ([Streamlit_Openagent.py](Streamlit_Openagent.py))
   - Streamlit UI with chat interface, execution graph, table, and debug panel
   - Automatically loads environment variables from `.venv` file on startup
   - Uses `st.session_state` to persist: `history`, `trace`, `table`, `summary`
   - Graph visualization via `pyvis.Network` → renders to HTML → displays in `st.components.v1.html`
   - Calls `run_agent_for_input()` on message send, updates state, then `st.rerun()`

### Agent Flow

```
User Input → Triage Agent → [Math Agent | File Agent | Web Agent | History Tutor] → Final Output
                ↓
          PII Guardrail (blocks if personal info detected)
```

### Key Components

- **Triage Agent**: Determines routing based on query content; has handoffs to all specialist agents
- **Math Agent**: Evaluates arithmetic expressions using AST-based safe evaluator with `calculate_tool`
- **File Agent**: Searches `.txt/.md/.csv` files in `File_Index/` folder using keyword matching. Has detailed instructions to extract key terms, use the file_search tool, and provide answers with file references
- **Web Agent**: Uses Tavily AI for web search (falls back to demo results if no API key)
- **History Tutor**: Answers historical questions about events, figures, and dates (no tools, uses LLM knowledge)
- **Trace Extraction**: `extract_trace_and_reason()` processes SDK spans to build graph nodes/edges, execution table, and metadata (chosen agent, reasoning snippets)
- **Fallback Classifier**: If span-based agent detection fails, uses keyword heuristics (`_fallback_classify()`) including history-related keywords

## Running the Application

### Environment Setup

1. Activate the conda environment:
   ```bash
   conda activate openai_agents
   ```

2. Set environment variables (stored in `.venv` file):
   - `OPENAI_API_KEY`: Required for OpenAI Agents SDK
   - `TAVILY_API_KEY`: Optional for web search (falls back to demo results)

   Load environment variables:
   ```bash
   export $(cat .venv | xargs)
   ```

### Start the Application

```bash
streamlit run Streamlit_Openagent.py
```

The app will open at `http://localhost:8501`

**Note:** The Streamlit app automatically loads environment variables from the `.venv` file, so you don't need to manually export them before running the app.

### File Search Data

Place searchable documents in `File_Index/` directory:
- Supports: `.txt`, `.md`, `.csv` files
- Current example files: `Employee_Loan.txt`, `Learning&Education_Reimbursement_Policy.txt`, `Travel_ExpensePolicy.txt`

## Common Streamlit Patterns in This Codebase

### Session State Management
- **Never modify widget-bound session state** after widget instantiation (causes `StreamlitAPIException`)
- Use `st.rerun()` to refresh the page instead of manually clearing input fields
- Widget keys (e.g., `key="msg_input"`) create automatic session state bindings

### Graph Rendering with pyvis
- Use `notebook=False` parameter in `Network()` initialization
- Use `net.save_graph(path)` instead of `net.show(path)` for better reliability
- Always wrap in try-except due to potential Jinja2 template issues
- Close tempfile before writing to it on macOS: `tmp.close()` before `net.save_graph(tmp.name)`

## Agent SDK Patterns

### Tool Definition
Use `@function_tool` decorator with SDK-native parameters:
```python
@function_tool(name_override="tool_name", description_override="Tool description")
async def tool_func(ctx: ToolContext, param: str) -> dict[str, Any]:
    # ctx.context contains runtime context passed from Runner.run()
    return {"result": "value"}
```

### Agent Handoffs
```python
agent = Agent(
    name="Agent Name",
    instructions="Agent behavior description",
    handoffs=[other_agent1, other_agent2],  # List of agents this can transfer to
    tools=[tool1, tool2]  # Tools available to this agent
)
```

### Guardrails
```python
async def guardrail_func(ctx, agent, text: str) -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(
        output_info=YourOutputModel(...),
        tripwire_triggered=bool  # True blocks execution
    )

agent = Agent(
    input_guardrails=[InputGuardrail(guardrail_function=guardrail_func)]
)
```

### Running Agents
```python
result = await Runner.run(agent, user_input, context={"key": "value"})
final_output = result.final_output  # or result.output depending on SDK version
spans = result.trace.spans  # Access execution trace
```

## Trace Processing

### SDK Span Extraction vs Manual Trace

The OpenAI Agents SDK v0.6.1 does **not** provide trace/span data by default. The `extract_trace_and_reason()` function attempts to extract spans but typically receives an empty list.

**Fallback Strategy:**
When no spans are available (common case), `run_agent_async()` builds a **manual trace** that shows:
1. **User Input** → Initial query node
2. **Triage Agent** → Router decision with transition info
3. **Chosen Agent** → The specialist agent (Math/File/Web/History)
4. **Final Output** → Result text preview

This manual trace provides visibility into the execution flow even without SDK-level tracing.

The `extract_trace_and_reason()` function (for when spans become available):
- Uses `_span_get(span, *attrs)` helper to try multiple attribute names
- Extracts: `id/span_id`, `parent_id/parent`, `name/label`, `type/span_type`, `metadata`
- Builds graph representation for visualization
- Detects chosen agent via span type heuristics or fallback classifier

## Testing

Two test scripts are available:

### 1. Agent Routing Test
[test_agents.py](test_agents.py) - Tests routing to all four agents:
```bash
python test_agents.py
```

This will test:
- History question → History Tutor
- Math calculation → Math Agent
- Document search → File Agent

### 2. Trace Visualization Test
[test_trace.py](test_trace.py) - Verifies trace graph and table generation:
```bash
python test_trace.py
```

This will show:
- Graph nodes and edges
- Execution table rows
- Debug information about SDK span availability
- Whether manual trace fallback is being used

## Troubleshooting

### pyvis Template Errors
If `AttributeError: 'NoneType' object has no attribute 'render'` occurs:
```bash
pip uninstall pyvis
pip install pyvis
```

### Agent SDK Import Errors or Circular Import
If you see circular import errors with the `agents` package:
```bash
rm -rf /path/to/site-packages/openai_agents*
pip install openai-agents==0.6.1
```

The package name is `openai-agents` but imports as `agents`. Current version: 0.6.1

### Tavily Web Search Issues

**Common Issues:**
1. **Invalid API Key** - Returns demo results with error message
2. **Missing API Key** - Returns demo results with configuration instructions
3. **API Key has extra spaces** - Check `.venv` file formatting

**How to Fix:**

1. **Get a Valid API Key:**
   - Go to https://tavily.com
   - Sign up for a free account (1000 searches/month free)
   - Copy your API key from the dashboard

2. **Update `.venv` File:**
   ```bash
   OPENAI_API_KEY="your-openai-key-here"
   TAVILY_API_KEY="your-tavily-api-key-here"
   ```
   **Important:** No spaces around the `=` sign!

3. **Test Tavily API:**
   ```bash
   python test_tavily.py
   ```
   Should return actual web search results, not "Invalid API key" error

4. **Test Web Agent:**
   ```bash
   python test_web_agent.py
   ```
   Should route to Web Agent and return real search results (not demo)

**Demo Mode:**
- If API key is invalid/missing, Web Agent automatically falls back to demo results
- Demo results clearly indicate they're not real search results
- App continues to work, just without real web search capability
- Check `summary["debug_info"]["tavily_key_present"]` in debug panel

**Verification:**
Ask a web search question like "What is artificial intelligence?" and check if the answer:
- ✓ Contains real information → API key is working
- ⚠️ Mentions "demo results" or "invalid API key" → Need to fix API key

### File Search Returns No Results or Wrong Answer

**Common Issue:** File Agent says "no results found" even though the file contains the information.

**Fixes Applied:**
1. **Enhanced File Agent Instructions** - The agent now has step-by-step instructions to:
   - Extract key terms from the question
   - Call file_search tool with those terms
   - Try different keywords if nothing found
   - Always include file name in the answer

2. **Improved Fallback Classifier** - Added many policy/document-related keywords:
   - "policy", "loan", "reimbursement", "eligibility", "sanctioned", "maximum", "employee"
   - "what is the", "how much", "based on the", "according to"

3. **Keyword Extraction** - The File Agent is instructed to try multiple search strategies

**How to Verify:**
```python
from my_agentbackend_app import run_agent_for_input
query = "What is the maximum loan that can be sanctioned to an employee?"
final_text, graph, table_rows, summary = run_agent_for_input(query, folder="File_Index")
print(f"Agent: {summary['chosen_agent']}")  # Should be "File Agent"
print(final_text)  # Should mention "six times the monthly basic pay"
```

**If still having issues:**
- Verify files exist in `File_Index/` (case-sensitive on some systems)
- File search is case-insensitive keyword matching
- Only searches `.txt`, `.md`, `.csv` extensions
- Check that file encoding is UTF-8
- Make sure query contains at least one keyword related to the file content

### Agent Not Routing Correctly
- Check the fallback classifier in `_fallback_classify()` for keyword matches
- History questions should contain keywords like: "president", "war", "who was", "when did", etc.
- Math questions need operators (+, -, *, /) AND digits
- File searches need keywords like "policy", "document", "employee", etc.

### Trace Shows "No Trace" or Empty Graph
**Root Cause:** OpenAI Agents SDK v0.6.1 doesn't provide span/trace data by default.

**Solution:** The code now has a **manual trace fallback** that automatically generates a visualization showing:
- User input → Triage Agent → Chosen Agent → Final output

This fallback activates when `span_count == 0` (which is the normal case). Check the debug panel in Streamlit to see:
- `span_count`: Should show 0 (expected)
- Manual trace will show 4 nodes: user, triage, chosen_agent, final

If you're still seeing "No Trace":
1. Check that the query is being processed (final answer appears)
2. Verify the `graph` object has nodes: `len(graph.get('nodes', []))` should be >= 4
3. Check browser console for JavaScript errors in graph rendering

