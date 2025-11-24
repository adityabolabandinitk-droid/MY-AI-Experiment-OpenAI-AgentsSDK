# agents_app.py
from __future__ import annotations

import asyncio
import os
import ast
import operator
import aiohttp
from typing import Any

from pydantic import BaseModel

# SDK imports (OpenAI Agents SDK)
try:
    from openai_agents import Agent, Runner, InputGuardrail, GuardrailFunctionOutput
    from openai_agents.exceptions import InputGuardrailTripwireTriggered
    from openai_agents.tool import function_tool, ToolContext
except ImportError:
    # Fallback to alternate import style
    from agents import Agent, Runner, InputGuardrail, GuardrailFunctionOutput
    from agents.exceptions import InputGuardrailTripwireTriggered
    from agents.tool import function_tool, ToolContext

# ---------------- Safe math evaluator ----------------
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}

def safe_eval_expr(expr: str) -> float:
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Unsupported constant")
        if isinstance(node, ast.UnaryOp):
            op = _OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError("Unsupported unary operator")
            return op(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op = _OPERATORS.get(type(node.op))
            if op is None:
                raise ValueError("Unsupported binary operator")
            return op(_eval(node.left), _eval(node.right))
        raise ValueError("Unsupported expression node")
    tree = ast.parse(expr, mode="eval")
    return _eval(tree)


# ---------------- Tavily web search tool ----------------
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

class WebSearchInput(BaseModel):
    query: str
    max_results: int = 5

@function_tool(name_override="web_search", description_override="Search the web using Tavily AI. Returns demo results if API key is invalid.")
async def web_search_tool(ctx: ToolContext, query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the web using Tavily AI or return demo results as fallback."""

    if not TAVILY_API_KEY or TAVILY_API_KEY.strip() == "":
        # No API key configured - return demo results
        return {
            "results": [
                {
                    "title": f"Demo Result: {query}",
                    "url": "https://example.com",
                    "content": f"This is a demo result for '{query}'. To get real web search results, configure a valid TAVILY_API_KEY in the .venv file. Get your free key at https://tavily.com (1000 searches/month free)",
                    "score": 0.9
                }
            ],
            "debug": "no_tavily_key",
            "is_demo": True
        }

    url = "https://api.tavily.com/search"
    headers = {"Content-Type": "application/json"}
    payload = {
        "api_key": TAVILY_API_KEY.strip(),
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",  # or "advanced" for more comprehensive results
        "include_answer": False,
        "include_raw_content": False
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=15) as resp:
                data = await resp.json()

                # Check for API errors
                if resp.status == 401 or resp.status == 403:
                    error_msg = data.get("error", "Authentication failed")
                    # Return demo results with error info
                    return {
                        "results": [
                            {
                                "title": f"Demo Result: {query} (API Error)",
                                "url": "https://tavily.com",
                                "content": f"Tavily API Error: {error_msg}. Using demo results instead. Please check your API key at https://tavily.com",
                                "score": 0.5
                            }
                        ],
                        "debug": f"tavily_error: {error_msg}",
                        "is_demo": True,
                        "api_error": error_msg
                    }

                if resp.status != 200:
                    raise Exception(f"HTTP {resp.status}: {data}")

                # Check for error in response
                if "error" in data:
                    error_msg = data["error"]
                    return {
                        "results": [
                            {
                                "title": f"Demo Result: {query}",
                                "url": "https://tavily.com",
                                "content": f"Error: {error_msg}. Using demo results.",
                                "score": 0.5
                            }
                        ],
                        "debug": f"tavily_error: {error_msg}",
                        "is_demo": True,
                        "api_error": error_msg
                    }

    except asyncio.TimeoutError:
        return {
            "results": [],
            "error": "Request timed out after 15 seconds",
            "is_demo": False
        }
    except aiohttp.ClientError as e:
        return {
            "results": [],
            "error": f"Network error: {str(e)}",
            "is_demo": False
        }
    except Exception as e:
        # Return demo results on any error
        return {
            "results": [
                {
                    "title": f"Demo Result: {query}",
                    "url": "https://example.com",
                    "content": f"Error occurred: {str(e)}. Using demo results for '{query}'.",
                    "score": 0.5
                }
            ],
            "error": str(e),
            "is_demo": True
        }

    # Success - parse Tavily results
    results = []
    for item in data.get("results", [])[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),  # Tavily provides cleaned content
            "score": item.get("score", 0.0)
        })

    if not results:
        # No results found
        return {
            "results": [],
            "debug": "no_results",
            "is_demo": False
        }

    return {"results": results, "is_demo": False}


# ---------------- Local file search tool via @function_tool ----------------
class FileSearchInput(BaseModel):
    query: str
    folder: str = "File_Index"

@function_tool(name_override="file_search", description_override="Search local .txt/.md/.csv files under folder.")
async def file_search_tool(ctx: ToolContext, query: str, folder: str = "File_Index") -> dict[str, Any]:
    # Read folder from ctx.context if present (gives more flexibility)
    try:
        # In many SDKs ctx has a .context or .run_context wrapper; be defensive:
        runtime_folder = folder
        ctx_context = getattr(ctx, "context", None)
        if isinstance(ctx_context, dict) and ctx_context.get("folder"):
            runtime_folder = ctx_context.get("folder")
    except Exception:
        runtime_folder = folder

    q = query.lower()
    matches: list[dict[str, str]] = []
    for root, _, files in os.walk(runtime_folder):
        for fname in files:
            if not fname.lower().endswith((".txt", ".md", ".csv")):
                continue
            path = os.path.join(root, fname)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                if q in txt.lower():
                    idx = txt.lower().find(q)
                    snippet = txt[max(0, idx - 80): idx + 200].replace("\n", " ")
                    matches.append({"file": path, "snippet": snippet})
            except Exception:
                continue
    return {"matches": matches[:20]}


# ---------------- Guardrail (PII detection) ----------------
class PersonalInfoOutput(BaseModel):
    asks_for_personal_info: bool
    reason: str | None = None

guardrail_agent = Agent(
    name="PII Guard",
    instructions="Detect if user requests personal/private identifiable information (yes/no).",
    output_type=PersonalInfoOutput,
)

async def personal_info_guardrail(ctx: Any, agent: Any, text: str) -> GuardrailFunctionOutput:
    keywords = ["address", "phone", "ssn", "email", "contact", "personal info"]
    if any(k in text.lower() for k in keywords):
        return GuardrailFunctionOutput(output_info=PersonalInfoOutput(asks_for_personal_info=True, reason="matched keyword"), tripwire_triggered=True)
    try:
        r = await Runner.run(guardrail_agent, text)
        out = r.final_output_as(PersonalInfoOutput)
        return GuardrailFunctionOutput(output_info=out, tripwire_triggered=out.asks_for_personal_info)
    except Exception:
        return GuardrailFunctionOutput(output_info=PersonalInfoOutput(asks_for_personal_info=False), tripwire_triggered=False)


# ---------------- Math calculation tool ----------------
@function_tool(name_override="calculate", description_override="Evaluate arithmetic expressions safely.")
async def calculate_tool(ctx: ToolContext, expression: str) -> dict[str, Any]:
    """Calculate mathematical expressions."""
    try:
        result = safe_eval_expr(expression)
        return {"result": result, "expression": expression}
    except Exception as e:
        return {"error": str(e), "expression": expression}


# ---------------- Specialist agents ----------------
math_agent = Agent(
    name="Math Agent",
    instructions="You solve arithmetic and mathematical expressions. Use the calculate tool to evaluate expressions.",
    tools=[calculate_tool]
)

file_agent = Agent(
    name="File Agent",
    instructions=(
        "You are a file search specialist. Your job is to search local documents using the file_search tool.\n"
        "When you receive a question:\n"
        "1. Extract the key terms from the question\n"
        "2. Call the file_search tool with those key terms\n"
        "3. If matches are found, read the snippets carefully and answer based on that information\n"
        "4. Include the file name in your answer\n"
        "5. If no matches found, try searching with different/simpler keywords\n\n"
        "Always use the file_search tool before answering. Never say you can't find information without actually searching."
    ),
    tools=[file_search_tool]
)

web_agent = Agent(
    name="Web Agent",
    instructions=(
        "You search the web for current information and general knowledge using the web_search tool (powered by Tavily AI).\n"
        "When you receive a question:\n"
        "1. Call the web_search tool with relevant search terms\n"
        "2. If results are marked as 'demo' or contain API errors, inform the user that these are demo results\n"
        "3. If real results are returned, summarize the key information from the content\n"
        "4. Always cite the sources with titles and URLs\n\n"
        "Note: If the Tavily API key is invalid, you'll receive demo results. Let the user know they need a valid Tavily API key for real search results (free tier: 1000 searches/month)."
    ),
    tools=[web_search_tool]
)

history_tutor = Agent(
    name="History Tutor",
    instructions="You provide assistance with historical queries. Explain important events and context clearly. Answer questions about historical figures, dates, and events with detailed explanations."
)

triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "You determine which agent to use based on the user's homework question:\n"
        "- Transfer to Math Agent for arithmetic calculations and math problems\n"
        "- Transfer to File Agent for searching company documents and policies\n"
        "- Transfer to Web Agent for current events and general web searches\n"
        "- Transfer to History Tutor for historical questions, historical figures, and historical events\n"
        "Always transfer to the most appropriate agent. Do not answer directly."
    ),
    handoffs=[math_agent, file_agent, web_agent, history_tutor],
    input_guardrails=[InputGuardrail(guardrail_function=personal_info_guardrail)]
)


# ---------------- Robust trace extractor ----------------
def _span_get(s: Any, *attrs: str):
    """Return first existing attribute or None."""
    for a in attrs:
        val = getattr(s, a, None)
        if val is not None:
            return val
    return None

def extract_trace_and_reason(spans: list[Any]) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any]]:
    """
    Return (graph, table_rows, metadata_summary)
    metadata_summary includes: chosen_agent (if found), reasoning_snippets, raw_span_count
    """
    nodes = []
    edges = []
    table_rows = []
    reasoning_snippets = []
    chosen_agent = None

    for s in spans:
        sid = _span_get(s, "id", "span_id") or str(id(s))
        parent = _span_get(s, "parent_id", "parent")
        name = _span_get(s, "name", "label") or ""
        stype = _span_get(s, "type", "span_type") or ""
        meta = _span_get(s, "metadata", {}) or {}

        # Try to get text-like content from common attributes
        text_content = _span_get(s, "text", "output", "content", "response", "message") or ""

        # Extract agent info from metadata or name
        agent_name = name
        if isinstance(meta, dict):
            agent_name = meta.get("agent_name", name) or name

        # Build node with better labeling
        node_label = f"{agent_name}\n({stype})" if stype else agent_name
        nodes.append({"id": sid, "label": node_label})

        if parent:
            # parent might be object; extract id or str
            parent_id = getattr(parent, "id", None) or str(parent) if parent else None
            if parent_id:
                edges.append({"from": str(parent_id), "to": str(sid)})

        # Build table row with better information extraction
        instr = ""
        transition = ""
        if isinstance(meta, dict):
            instr = meta.get("instructions", "")
            transition = meta.get("transition", "")
            # Try to extract handoff information
            if not transition and meta.get("handoff_to"):
                transition = f"transfer_to_{meta.get('handoff_to', '').lower().replace(' ', '_')}"

        call_type = stype or "unknown"

        # Create table entry
        table_rows.append({
            "agent_name": agent_name,
            "instructions": instr or "",
            "transition": transition or "",
            "call_type": call_type
        })

        # If this span indicates an explicit handoff or agent run, attempt to capture chosen agent
        if stype and stype.lower() in ("handoff", "agent_run", "run", "function_call", "agent_call"):
            # heuristic: if name contains agent name
            if "math" in name.lower():
                chosen_agent = "Math Agent"
            elif "file" in name.lower():
                chosen_agent = "File Agent"
            elif "web" in name.lower() or "search" in name.lower():
                chosen_agent = "Web Agent"
            elif "history" in name.lower() or "tutor" in name.lower():
                chosen_agent = "History Tutor"

        # capture reasoning snippets if present
        if isinstance(text_content, str) and text_content.strip():
            snippet = text_content.strip()
            if len(snippet) > 400:
                snippet = snippet[:400] + "..."
            reasoning_snippets.append({"span_id": sid, "agent": agent_name, "snippet": snippet})

    # fallback simple classifier if no chosen_agent found
    if not chosen_agent:
        chosen_agent = None

    summary = {
        "chosen_agent": chosen_agent,
        "reasoning_snippets": reasoning_snippets,
        "raw_span_count": len(spans)
    }

    if not nodes:
        nodes = [{"id": "root", "label": "No trace available"}]

    return {"nodes": nodes, "edges": edges}, table_rows, summary


# ---------------- Runner wrapper with deterministic fallback classifier ----------------
def _fallback_classify(user_text: str) -> tuple[str, str]:
    """Return (agent_name, reason)."""
    t = user_text.strip().lower()

    # Math detection: contains digits and math operators
    if any(op in t for op in ["+", "-", "*", "/", "^", "%", "**"]) and any(ch.isdigit() for ch in t):
        return "Math Agent", "Detected math operators and digits (fallback classifier)"

    # File search detection: document-related keywords
    file_keywords = [
        "policy", "policies", "document", "file", "employee", "loan", "reimbursement",
        "travel", "expense", "sanctioned", "eligibility", "guidelines", "maximum",
        "according to", "based on the", "company policy", "what is the", "how much"
    ]
    if any(kw in t for kw in file_keywords):
        return "File Agent", "Detected file/policy-search keywords (fallback classifier)"

    # History detection: historical keywords
    history_keywords = [
        "history", "historical", "president", "war", "revolution", "ancient", "century",
        "who was", "when did", "battle", "empire", "king", "queen", "founded", "discovered",
        "invented", "first", "leader", "famous person", "george washington", "abraham lincoln"
    ]
    if any(kw in t for kw in history_keywords):
        return "History Tutor", "Detected historical question keywords (fallback classifier)"

    # Web search as fallback
    return "Web Agent", "Default fallback to web agent"

async def run_agent_async(user_text: str, folder: str = "File_Index") -> tuple[str, dict[str, Any], list[dict[str, str]], dict[str, Any]]:
    """
    Returns: (final_text, graph, table_rows, metadata_summary)
    metadata_summary includes chosen_agent (either from spans or fallback) and debug info.
    """
    debug_info = {"tavily_key_present": bool(TAVILY_API_KEY)}

    # Manual trace tracking
    manual_trace = {
        "nodes": [],
        "edges": [],
        "table_rows": []
    }

    # Add initial user input node
    manual_trace["nodes"].append({"id": "user", "label": f"User: {user_text[:50]}..."})
    manual_trace["table_rows"].append({
        "agent_name": "User",
        "instructions": user_text,
        "transition": "→",
        "call_type": "input"
    })

    try:
        result = await Runner.run(triage_agent, user_text, context={"folder": folder})
    except InputGuardrailTripwireTriggered:
        return "❌ Blocked by PII guardrail.", {"nodes": [], "edges": []}, [], {"chosen_agent": "Guardrail", "debug": "blocked"}

    # final text (defensive)
    final_text = getattr(result, "final_output", None) or getattr(result, "output", None) or str(result)

    # Debug: inspect result object structure
    debug_info["result_type"] = str(type(result))
    debug_info["result_attrs"] = [attr for attr in dir(result) if not attr.startswith('_')]

    # Try multiple ways to get execution data
    execution_data = None

    # Method 1: Check for messages attribute (common in OpenAI SDK)
    if hasattr(result, "messages") and result.messages:
        debug_info["has_messages"] = True
        debug_info["message_count"] = len(result.messages)
        execution_data = result.messages

    # Method 2: Check for events attribute
    if hasattr(result, "events") and result.events:
        debug_info["has_events"] = True
        debug_info["event_count"] = len(result.events)

    # Method 3: Check for history attribute
    if hasattr(result, "history") and result.history:
        debug_info["has_history"] = True
        debug_info["history_count"] = len(result.history)

    # extract spans robustly
    spans_obj = getattr(result, "trace", None)
    spans = []
    if spans_obj:
        debug_info["trace_type"] = str(type(spans_obj))
        spans = getattr(spans_obj, "spans", []) or getattr(spans_obj, "_spans", []) or []
    if not spans:
        spans = getattr(result, "_spans", []) or []

    debug_info["span_count"] = len(spans)

    # If we have spans, use them; otherwise build manual trace
    if spans and len(spans) > 0:
        graph, table_rows, summary = extract_trace_and_reason(spans)
    else:
        # Build manual trace based on classification
        agent_name, reason = _fallback_classify(user_text)

        # Add triage node
        manual_trace["nodes"].append({"id": "triage", "label": "Triage Agent\n(function_call)"})
        manual_trace["edges"].append({"from": "user", "to": "triage"})
        manual_trace["table_rows"].append({
            "agent_name": "Triage Agent",
            "instructions": "You determine which agent to use based on the user's homework question",
            "transition": f"transfer_to_{agent_name.lower().replace(' ', '_')}",
            "call_type": "function_call"
        })

        # Add chosen agent node
        agent_id = agent_name.lower().replace(" ", "_")
        manual_trace["nodes"].append({"id": agent_id, "label": f"{agent_name}\n(message)"})
        manual_trace["edges"].append({"from": "triage", "to": agent_id})
        manual_trace["table_rows"].append({
            "agent_name": agent_name,
            "instructions": _get_agent_instructions(agent_name),
            "transition": "",
            "call_type": "message"
        })

        # Add final output node
        manual_trace["nodes"].append({"id": "final", "label": f"Final:\n{str(final_text)[:100]}..."})
        manual_trace["edges"].append({"from": agent_id, "to": "final"})

        graph = {"nodes": manual_trace["nodes"], "edges": manual_trace["edges"]}
        table_rows = manual_trace["table_rows"]
        summary = {
            "chosen_agent": agent_name,
            "chosen_agent_reason": f"{reason} (manual trace)",
            "reasoning_snippets": [{"agent": agent_name, "snippet": str(final_text)[:200]}],
            "raw_span_count": 0
        }

    # if chosen_agent not found, use fallback classifier and put reason in summary
    if not summary.get("chosen_agent"):
        agent_name, reason = _fallback_classify(user_text)
        summary["chosen_agent"] = agent_name
        summary["chosen_agent_reason"] = reason

    # add debug raw spans sample (first few) to debug for UI
    try:
        raw_spans_preview = []
        for s in spans[:6]:
            # show a few common fields
            raw_spans_preview.append({
                "id": _span_get(s, "id", "span_id"),
                "name": _span_get(s, "name", "label"),
                "type": _span_get(s, "type", "span_type"),
                "metadata": _span_get(s, "metadata")
            })
        debug_info["spans_preview"] = raw_spans_preview
    except Exception as e:
        debug_info["spans_preview_error"] = str(e)

    summary["debug_info"] = debug_info

    return str(final_text), graph, table_rows, summary


def _get_agent_instructions(agent_name: str) -> str:
    """Get instructions for a given agent name."""
    instructions_map = {
        "Math Agent": "You solve arithmetic and mathematical expressions. Use the calculate tool to evaluate expressions.",
        "File Agent": "You search local documents using file_search tool. Extract key terms, search, and provide answers with file references.",
        "Web Agent": "You search the web for current information and general knowledge using web_search tool.",
        "History Tutor": "You provide assistance with historical queries. Explain important events and context clearly."
    }
    return instructions_map.get(agent_name, "")

def run_agent_for_input(user_text: str, folder: str = "File_Index"):
    return asyncio.run(run_agent_async(user_text, folder))
