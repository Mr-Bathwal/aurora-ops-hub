# =====================================================================================
# FILE: orchestrator.py  -  THE LLM ROUTER ("plain English -> the right specialist agent")
# =====================================================================================
# WHAT IT IS: a small LangGraph STATE MACHINE with one ROUTER node and four exits.
#   request -> router (LLM picks ONE word) -> health | log | backup | unknown -> END
# KEYWORDS: LLM ROUTER, StateGraph, CONDITIONAL EDGE, specialist agents, 'unknown' fallback,
# temperature 0.
# WHY AN LLM ROUTER AND NOT KEYWORD RULES: operators type 'why is my server slow?', not 'check CPU'.
# A prompt
#           handles that with no training data. COST: one extra model call and it can mis-route, so
# the answer is
#           forced to ONE WORD and anything unrecognised becomes 'unknown' instead of a guess.
# Hide cosmetic deprecation warnings so server logs stay clean.
# CROSS-Q (brief): WHY LangGraph and not a plain if/elif?  A: an explicit state machine - named
# nodes, a shared typed state and a conditional edge - is easy to inspect, extend (add a node) and
# is the same pattern auto_ops.py uses. WHY an LLM router and not keyword matching?  A: operators
# type free-form language ('is my box ok?'). WHY a one-word closed menu?  A: a constrained reply is
# parseable and hard to derail. WHY temperature 0 (set in agents.py)?  A: the same request should
# route the same way. WHY substring match on the reply?  A: models add punctuation ('health.'). WHY
# an `unknown` node without an LLM?  A: a safe, free answer for requests we can't route. WHY no
# loop?  A: this graph is a one-step fan-out; the multi-step chain lives in auto_ops.py.
# HONEST NOTES: only the router is LLM-decided; the three agents run with their own tools. Options
# are checked in the order health, log, backup, so a reply that mentions several resolves to the
# first; the router sees the request text but no host context.
import warnings
warnings.filterwarnings("ignore")

# TypedDict: a typed dictionary describing the shape of the shared state.
from typing import TypedDict
# HumanMessage wraps the prompt text as a user message for the chat model.
from langchain_core.messages import HumanMessage
# LangGraph: StateGraph builds the state machine, START/END are the special entry and exit points.
from langgraph.graph import StateGraph, START, END
# The three specialist ReAct agents (System Health, Log Analyzer, Backup & DR) and the shared Groq
# `llm`.
from agents import run_system_health, run_log_analyzer, run_backup_dr, llm

# 1. SHARED STATE: the 'clipboard' that flows through the graph and is updated by each node.
# 1. The shared "clipboard" that flows through the graph
# HubState has three fields, filled in one after another.
class HubState(TypedDict):
    # The user's plain-English request.
    request: str
    # Which specialist the router chose: 'health', 'log', 'backup' or 'unknown'.
    agent: str
    # The finished answer text from whichever specialist ran.
    result: str

# 2. THE ROUTER NODE: the only place the LLM makes a decision. Everything after it is plain Python.
# 2. The ROUTER node — the LLM reads the request and picks one agent
# A node takes the state and returns ONLY the fields it wants to update.
def router_node(state: HubState) -> dict:
    # The router PROMPT (a multi-line f-string): it gives the model a CLOSED MENU and demands ONE
    # WORD. The menu is health (CPU, memory, disk, overall health), log (analysing or summarising
    # log files), backup (backups and disaster recovery) and unknown (the safe fallback when nothing
    # fits). A closed menu means predictable parsing. The user's request is dropped into the prompt
    # at the end.
    prompt = f"""You are a router for an IT operations platform.
Based on the user's request, choose which ONE agent should handle it.
Reply with ONLY one word:
- health  : checking CPU, memory, disk, or overall system health
- log     : analyzing or summarizing log files
- backup  : backups or disaster recovery status
- unknown : if none of these fit

User request: "{state['request']}"
"""
    # Call the model (temperature 0 in agents.py, so the same question gives the same route). Strip
    # and lower-case the reply.
    # Single LLM call (no tools): the only non-deterministic decision in this graph.
    decision = llm.invoke([HumanMessage(content=prompt)]).content.strip().lower()
    # Look for each allowed word INSIDE the reply: tolerates 'health.' or 'It is health' without an
    # exact match.
    # Order of the loop = priority when a reply mentions more than one word.
    for option in ("health", "log", "backup"):
        # First match wins.
        if option in decision:
            # Return the state update: which agent to use.
            return {"agent": option}
    # Nothing matched: record 'unknown' rather than guessing.
    return {"agent": "unknown"}

# 3. ONE NODE PER AGENT: each calls its specialist and stores the text in `result`.
# 3. One node per agent — each runs its specialist and saves the result
# health_node -> System Health agent (read-only, 18 tools).
def health_node(state: HubState) -> dict:
    return {"result": run_system_health()}

# log_node -> Log Analyzer agent (read-only, 7 tools).
def log_node(state: HubState) -> dict:
    return {"result": run_log_analyzer()}

# backup_node -> Backup & DR agent (the only one that can change things, 8 tools).
def backup_node(state: HubState) -> dict:
    return {"result": run_backup_dr()}

# unknown_node: no LLM call. A friendly message that tells the operator what the platform CAN do.
def unknown_node(state: HubState) -> dict:
    return {"result": "I couldn't match that to an agent. Try asking about system health, logs, or backups."}

# 4. THE ROUTING FUNCTION for the conditional edge: it just returns the router's decision.
# 4. Reads the router's choice to decide which path to take
# Returns a string; LangGraph maps that string to the next node below.
def choose_agent(state: HubState) -> str:
    return state["agent"]

# 5. BUILD THE FLOWCHART.
# 5. Build the flowchart
# StateGraph(HubState): a graph whose state is the HubState dictionary.
# The builder is mutable: add nodes/edges, then compile() freezes it into a runnable graph.
builder = StateGraph(HubState)
# Register the router and the four exits as named nodes.
builder.add_node("router", router_node)
builder.add_node("health", health_node)
builder.add_node("log", log_node)
builder.add_node("backup", backup_node)
builder.add_node("unknown", unknown_node)

# START -> router: every run begins at the router.
builder.add_edge(START, "router")
# add_conditional_edges: after 'router', call choose_agent(state) and look up its result in this
# mapping.
# The dict maps each possible return value of choose_agent to a node name; any value not in it would
# raise an error.
builder.add_conditional_edges("router", choose_agent, {
    # 'health' -> health node.
    "health": "health",
    "log": "log",
    "backup": "backup",
    # 'unknown' -> unknown node.
    "unknown": "unknown",
})
# Every exit goes straight to END, so this graph is a one-step fan-out, not a loop.
builder.add_edge("health", END)
builder.add_edge("log", END)
builder.add_edge("backup", END)
builder.add_edge("unknown", END)

# .compile() produces the runnable graph that api.py imports as `orchestrator_graph`.
# compile() is called once at import time; invoke() can then be called many times (it is stateless
# between calls).
orchestrator = builder.compile()

# 6. PUBLIC FUNCTION used by the CLI menu and by api.py (/api/orchestrate).
# 6. A simple function the platform can call
def run_orchestrator(request: str) -> str:
    # .invoke runs the graph and returns the final state.
    # Only {'request': ...} is provided; `agent` and `result` are filled in by the nodes.
    final_state = orchestrator.invoke({"request": request})
    # Return only the specialist's text.
    return final_state["result"]

# Run this file directly to try one routed request from a terminal.
if __name__ == "__main__":
    print(run_orchestrator("how is my computer doing right now?"))