# =====================================================================================
# FILE: auto_ops.py  -  THE "DIAGNOSE -> DECIDE -> ACT -> VERIFY" CHAIN (CV keyword)
# =====================================================================================
# WHAT IT IS: a LangGraph STATE MACHINE. A request goes in, and four steps run in a fixed order:
#   1. DIAGNOSE  - the Log Analyzer ReAct agent inspects the logs, then one yes/no LLM call decides
#   2. DECIDE    - a CONDITIONAL EDGE reads that answer and picks the next node
#   3. ACT       - only if needed, the Backup & DR agent (the ONLY agent that can change anything)
# runs
#   4. VERIFY    - a supervisor LLM call with NO TOOLS reviews everything and writes the final
# report
# KEYWORDS: LangGraph, StateGraph, shared STATE (TypedDict), node, edge, CONDITIONAL EDGE, ReAct
# agent,
#           self-verifying chain, supervisor, human-readable final report.
# WHY A GRAPH AND NOT ONE BIG PROMPT: the ROUTE is fixed and testable. The model chooses INSIDE each
# step,
#           never the shape of the whole run. The run always ends in VERIFY.
# HONEST LIMIT: verify REVIEWS what the agents reported. It does not re-measure the machine.
# Silence cosmetic deprecation warnings from the libraries so the console output stays readable.
# CROSS-Q (brief): WHY a graph for this and not one big agent?  A: separation of duties - the Log
# Analyzer can only READ, the Backup agent is the ONLY one whose tools change anything and it runs
# only when the gate says so, and the supervisor can only REVIEW text. WHY a yes/no LLM gate
# (conditional edge) instead of always remediating?  A: least privilege - don't touch backups unless
# the diagnosis or the request points there. WHY does verify have no tools?  A: an independent
# reviewer can't be tricked into acting; it summarises what happened. WHY pass `request` into the
# nodes?  A: so what the operator typed actually steers the run (see the long comment above
# diagnose_node).
# HONEST NOTES: the gate is `'yes' in reply` (substring), so an odd reply such as 'eyes' would count
# as yes; verify reads the agents' text and does not re-probe the system, so 'verified' means
# reviewed, not re-measured; the whole chain makes 3-4 LLM calls, so it is slower and costs more
# than the single-agent routes.
import warnings
warnings.filterwarnings("ignore")

# TypedDict: gives the shared state a typed shape (field names + types) without making it a class.
from typing import TypedDict
# HumanMessage: LangChain's wrapper for a message that comes FROM the user/system side of the chat.
from langchain_core.messages import HumanMessage
# LangGraph building blocks: StateGraph (the graph builder), START and END (special entry/exit
# nodes).
from langgraph.graph import StateGraph, START, END
# run_log_analyzer / run_backup_dr: the two ReAct AGENTS from agents.py. `llm` is the shared Groq
# LLAMA 3.3 70B model.
from agents import run_log_analyzer, run_backup_dr, llm

# The shared STATE: one dictionary-like object every node can READ and every node returns UPDATES
# to.
# The shared clipboard for this collaborative workflow
# OpsState = the 'clipboard' that travels through the whole graph. LangGraph merges each node's
# returned dict into it.
class OpsState(TypedDict):
    # The operator's plain-English request (also steers what the Log Analyzer leads with).
    request: str
    # Filled by DIAGNOSE: the Log Analyzer agent's findings, as text.
    diagnosis: str
    # Filled by DIAGNOSE: the yes/no DECISION. True means 'send this run to the Backup agent'.
    needs_backup: bool
    # Filled by ACT (remediate_node): what the Backup agent did. Absent when ACT is skipped.
    remediation: str
    # Filled by VERIFY: the supervisor's final report that goes back to the console.
    final_report: str

# STEP 1 — DIAGNOSE: the Log Analyzer inspects, then we decide if a backup is needed
#
# The operator's own words reach both halves of this node, and that is the point of the fix.
# Before, `request` was carried the length of the graph and then read only by the supervisor
# writing the summary — so the chain walked an identical route no matter what anyone typed,
# and the request changed nothing but the wording of the closing paragraph.
#
# It now steers two things: what the Log Analyzer leads with, and whether the router opens the
# remediation lane. The second matters more. Asked "are my backups running?", the old router
# saw a log diagnosis with no backup errors in it, answered 'no', and skipped the one agent
# that could have answered the question.
# NODE 1 - DIAGNOSE. A node is just a function: it takes the current state and returns the fields it
# wants to UPDATE.
# A node = plain function: state in, dict of UPDATED fields out (LangGraph merges it into the
# state).
def diagnose_node(state: OpsState) -> dict:
    # Read the operator's request from the shared state (default to empty text if none was given).
    request = state.get("request", "")
    # Run the LOG ANALYZER ReAct agent. This is the first LLM-driven step: it calls log tools, reads
    # results, loops, then writes a diagnosis.
    diagnosis = run_log_analyzer(request=request)
    # Second LLM call (this one has no tools): a tiny ROUTER question that returns only 'yes' or
    # 'no'.
    # Second LLM call, no tools: a yes/no classifier that sets the boolean `needs_backup`.
    check = llm.invoke([HumanMessage(content=(
        # The prompt asks: 'should the Backup & DR agent run?'. Keeping the answer to ONE WORD makes
        # it easy to parse and hard to misread.
        "You route work in an IT operations platform. Decide whether the Backup & "
        "disaster-recovery agent should run.\n\n"
        # 'yes' if EITHER the diagnosis mentions a backup/DR problem OR the operator asked about
        # backups, snapshots or restores.
        "Answer 'yes' if EITHER the diagnosis points at a backup or DR problem, OR the "
        "operator's request asks about backups, snapshots, restores or disaster recovery.\n"
        "Answer 'no' otherwise.\n\n"
        "Answer ONLY 'yes' or 'no'.\n\n"
        # The operator's request is passed in on purpose: asked 'are my backups running?', the old
        # version skipped the Backup agent.
        f"Operator's request: {request or '(none given)'}\n\n"
        f"Diagnosis: {diagnosis}"
    # `.content` is the text of the reply; strip + lower-case so ' Yes.' or 'YES' are all treated
    # the same.
    ))]).content.strip().lower()
    # Return the state UPDATE: the diagnosis text, and a boolean needs_backup (substring match so
    # 'yes.' still counts as yes).
    # Because the check text is lower-cased, 'Yes.' / 'YES' / 'yes, ...' all match.
    return {"diagnosis": diagnosis, "needs_backup": "yes" in check}

# DECISION function used by the CONDITIONAL EDGE below. It does NOT run an LLM, it only reads the
# flag set by DIAGNOSE.
# DECISION — hand off to the Backup agent, or skip to verification?
# A routing function returns the NAME of the next node as a string, and LangGraph looks it up in the
# mapping given to add_conditional_edges.
def route_after_diagnosis(state: OpsState) -> str:
    # needs_backup True -> go to 'remediate' (ACT). False -> skip straight to 'verify'.
    # Routing function: pure Python on the state, no LLM.
    return "remediate" if state["needs_backup"] else "verify"

# NODE 2 - ACT / REMEDIATE. Only reached when the decision above said yes.
# STEP 2 — REMEDIATE: the Backup agent fixes the problem
def remediate_node(state: OpsState) -> dict:
    # Run the BACKUP & DR agent (the ONLY agent whose tools change anything: create, restore,
    # cleanup) with the same request for context.
    return {"remediation": run_backup_dr(request=state.get("request", ""))}

# NODE 3 - VERIFY. The supervisor step that makes the chain SELF-VERIFYING (CV keyword): it reviews
# its own agents' work before reporting.
# STEP 3 — VERIFY: the supervisor reviews everything and writes the final report
def verify_node(state: OpsState) -> dict:
    # The supervisor PROMPT (a multi-line f-string). It contains: the supervisor role, an
    # instruction to write a short final report and to state clearly whether the issue appears
    # RESOLVED (the console later reads that sentence to colour the outcome, with a negation check),
    # the original request, the Log Analyzer diagnosis, and the Backup agent's remediation.
    # `.get('remediation', default)` is used because that key is missing when ACT was skipped, so
    # the supervisor is told no backup issue was found.
    prompt = f"""You are the supervisor of an IT operations platform.
Review the work your agents did and write a short, clear final report for the user.
State clearly whether the issue appears resolved.

Original request: {state['request']}
Diagnosis (from Log Analyzer): {state['diagnosis']}
Remediation taken (from Backup agent): {state.get('remediation', 'None needed - no backup issue found.')}
"""
    # Plain llm.invoke with NO tools, so verify can only REVIEW text. It cannot re-run a probe (that
    # is the honest limitation).
    # The final report is plain text from the model (no structured output), returned to the console.
    return {"final_report": llm.invoke([HumanMessage(content=prompt)]).content}

# BUILD THE GRAPH. First tell LangGraph what the shared state looks like.
# Build the collaborative graph
# StateGraph(OpsState): the builder object for a state machine whose state is OpsState.
# The graph shape: START -> diagnose -> (remediate ->) verify -> END.
builder = StateGraph(OpsState)
# add_node(name, function): register each step under a string name.
builder.add_node("diagnose", diagnose_node)
builder.add_node("remediate", remediate_node)
builder.add_node("verify", verify_node)

# add_edge(START, 'diagnose'): the run always begins at DIAGNOSE.
builder.add_edge(START, "diagnose")
# add_conditional_edges: after 'diagnose', call route_after_diagnosis(state) and follow the edge
# named by its return value.
builder.add_conditional_edges("diagnose", route_after_diagnosis, {
    # Mapping part 1: return value 'remediate' -> run the remediate node.
    "remediate": "remediate",
    # Mapping part 2: return value 'verify' -> skip to the verify node.
    "verify": "verify",
})
# A normal edge: after remediate, ALWAYS go to verify.
builder.add_edge("remediate", "verify")
# verify -> END: the run finishes after the supervisor writes the report.
builder.add_edge("verify", END)

# .compile() turns the builder into a runnable graph object. This is the thing the API calls with
# .invoke(...).
# Compiled once at import time; the API calls run_auto_ops(request) which invokes it.
auto_ops = builder.compile()

# Public entry point used by api.py (/api/auto-remediate). The default request makes a bare POST
# still run a sweep.
def run_auto_ops(request="Check the system for problems and fix anything you can."):
    # .invoke runs the whole graph synchronously and returns the FINAL state dictionary.
    final = auto_ops.invoke({"request": request})
    # Only the final report string goes back to the caller (api.py also returns diagnosis,
    # needs_backup and remediation separately).
    return final["final_report"]

# Lets you run this file directly from a terminal to try the chain without the web server.
if __name__ == "__main__":
    print(run_auto_ops())