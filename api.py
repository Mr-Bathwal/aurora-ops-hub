# =====================================================================================
# FILE: api.py  -  THE FASTAPI APPLICATION (entry point:  uvicorn api:app --port 8000)
# =====================================================================================
# WHAT IT IS: creates the FastAPI app, wires CORS, mounts the authenticated control-plane router
# (control_api.py), starts the background collector, and exposes the original single-machine
# ("legacy")
# endpoints the console calls: /api/system-health, /api/log-analysis, /api/backup, /api/orchestrate,
# /api/auto-remediate, /api/custom-tools, /api/vitals.
# KEYWORDS: FastAPI, CORS with credentials, exception handlers vs middleware order, run_with_trace
# (the agent
#           TRACE), Depends (dependency injection), legacy_guard (auth switch), startup/shutdown
# hooks,
#           Pydantic models, rate limit (503) vs provider rejection (502).
# THE BUG STORY IN THIS FILE: an unhandled 500 skips the CORS headers, so the browser reports a fake
# 'network error'.
# The specific exception handler below fixes it.
# Hide cosmetic deprecation warnings.
# CROSS-Q (brief): WHY FastAPI?  A: typed request/response models, automatic validation and docs,
# and easy dependency injection for auth. WHY CORS middleware?  A: the console (localhost:3000) and
# the API (:8000) are different origins, so the browser demands CORS headers; credentials are
# allowed because the session cookie is used. WHY start the collector in a startup event and not at
# import?  A: importing this module (tests, scripts) must not spawn a thread that writes to the
# database. WHY run_with_trace?  A: it returns the agent's report AND the tool-call trace (which
# tools ran with what result) so the UI can show 'how it decided'. WHY an exception handler that
# adds CORS headers?  A: an unhandled 500 otherwise has no CORS headers and the browser reports a
# misleading CORS error (see the bug story).
# HONEST NOTES: allowed origins are hard-coded to localhost:3000 (change them for a deployed
# console); the legacy endpoints are open unless ITOPS_REQUIRE_AUTH=1.
import warnings
warnings.filterwarnings("ignore")

# os: used to check files and paths for the custom-tools listing.
import os
# psutil: reads the machine's CPU/memory/disk for the legacy /api/vitals endpoint.
import psutil
# FastAPI pieces: Depends (dependency injection), FastAPI (the app), Request (the incoming request).
from fastapi import Depends, FastAPI, Request
# CORSMiddleware: adds the Access-Control-Allow-* headers browsers require for cross-origin calls.
from fastapi.middleware.cors import CORSMiddleware
# JSONResponse: build a response with an explicit status code.
from fastapi.responses import JSONResponse
# Groq SDK error classes: APIStatusError (the API answered with an error status) and RateLimitError
# (HTTP 429).
from groq import APIStatusError, RateLimitError
# Pydantic BaseModel: describes and validates JSON request bodies.
from pydantic import BaseModel
# LangChain message classes used to turn the agent's message history into a trace.
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

# Import the three agents, their system prompts and the saved-tools file paths from agents.py.
from agents import (
    system_health_agent, log_analyzer_agent, backup_dr_agent,
    HEALTH_SYSTEM_PROMPT, LOG_SYSTEM_PROMPT, BACKUP_SYSTEM_PROMPT,
    _CUSTOM_TOOLS_FILE, _LOG_CUSTOM_TOOLS_FILE, _BACKUP_CUSTOM_TOOLS_FILE,
)
# The LLM router graph (orchestrator.py).
from orchestrator import orchestrator as orchestrator_graph
# The diagnose -> decide -> act -> verify chain (auto_ops.py).
from auto_ops import auto_ops as auto_ops_graph

# The authenticated control plane (accounts, hosts, jobs, metrics) and `legacy_guard`, the switch
# that can lock the old endpoints.
from control_api import router as control_router, legacy_guard
# init_db creates the SQLite tables on boot.
from db import init_db

# THE APP OBJECT. `uvicorn api:app` serves this.
app = FastAPI(title="IT Ops Assistant Hub API")

# CORS: the console runs on :3000 and the API on :8000, which are different ORIGINS, so the browser
# demands CORS headers.
# allow_credentials is required for the session cookie to survive a cross-origin request from
# allow_credentials=True is REQUIRED so the HttpOnly session cookie is sent cross-origin. With it,
# origins cannot be '*', so they are listed explicitly.
# the Next.js dev server; with it set, the origin list may not be a wildcard, which is why
# these are named explicitly rather than "*".
# Register the CORS middleware.
app.add_middleware(
    CORSMiddleware,
    # Only the local console origins are allowed.
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    # Allow cookies/credentials on cross-origin requests.
    allow_credentials=True,
    # All HTTP methods (GET, POST, PUT, DELETE ...).
    allow_methods=["*"],
    # All request headers.
    allow_headers=["*"],
)

# Create the tables if they do not exist (safe to call on every boot).
init_db()
# Mount the control-plane router: /api/auth/*, /api/hosts/*, /api/agent/*, /api/runs,
# /api/collector, /api/health.
app.include_router(control_router)


# THE CORS-MASKED 500 BUG: an unhandled error is caught by Starlette's ServerErrorMiddleware, which
# sits OUTSIDE CORSMiddleware, so its 500 has no CORS headers; the browser blocks it and fetch()
# fails with a network error.
# An unhandled exception in a route is caught by Starlette's ServerErrorMiddleware, which sits
# *outside* CORSMiddleware — so its 500 goes back without the CORS headers, the browser blocks
# the response, and `fetch` rejects with a network error. The console then reported the one
# thing that was not true: "Can't reach the backend. Is it running?" — sending you to check a
# server that answered fine.
#
# FIX: a handler for a SPECIFIC exception class runs in ExceptionMiddleware, which is INSIDE CORS,
# so the response reaches the browser with its real message.
# Handlers registered for a specific exception class run in ExceptionMiddleware instead, which
# is *inside* CORS, so these responses reach the browser intact and the real reason is shown.
# Register a handler for any error the model provider (Groq) returns with an HTTP status.
@app.exception_handler(APIStatusError)
# async def: FastAPI exception handlers are coroutines.
async def _groq_error(request: Request, exc: APIStatusError) -> JSONResponse:
    # 429 Too Many Requests = the rate limit is used up.
    if isinstance(exc, RateLimitError):
        # Return 503 (service unavailable) with a clear message the console can show.
        return JSONResponse(
            status_code=503,
            content={"detail": "The model provider's rate limit is exhausted. It refills on a "
                               "rolling window — wait a few minutes and run it again."},
        )
    # Any other provider rejection (400, 401...) becomes 502 (bad gateway) with the upstream status
    # in the message.
    return JSONResponse(
        status_code=502,
        content={"detail": f"The model provider rejected the request ({exc.status_code}). "
                           "This is usually a malformed tool call; running it again normally clears it."},
    )


@app.on_event("startup")
def _start_collector() -> None:
    """Begin background metric collection once the app is up.

    Started here rather than at import so that importing this module for a test or a script
    does not silently spawn a thread that writes to the database."""
    import collector
    collector.start()


# On server shutdown, stop the collector thread cleanly.
@app.on_event("shutdown")
# Hook function.
def _stop_collector() -> None:
    # Lazy import.
    import collector
    # Stop the background loop.
    collector.stop()


# Pydantic request body for /api/orchestrate: one required string.
class OrchestrateRequest(BaseModel):
    request: str


# Pydantic request body for /api/auto-remediate.
class AutoRemediateRequest(BaseModel):
    """Optional, so the existing callers that POST an empty body keep working."""
    # Optional field so a bare POST with no body still works (the old console called it that way).
    request: str | None = None


# run_with_trace: THE TRACE. Runs an agent and returns (trace, final_text), where the trace lists
# every tool call and tool result in order. The console shows this as the 'reasoning trace'.
def run_with_trace(agent, messages):
    """Invoke a react agent and turn its message history into a step-by-step trace
    of real tool calls and tool outputs, instead of just the final answer."""
    # try/except: provider errors must not become a 500.
    try:
        # agent.invoke runs the whole ReAct loop and returns the full message history.
        result = agent.invoke({"messages": messages})
    # Rate limit, a malformed tool call rejected by Groq, or a network error.
    except Exception as exc:
        # The model occasionally emits a malformed tool call (e.g. a syntax error in
        # generated code) which the Groq API rejects outright, or the request hits a
        # transient network/rate-limit error. Either way, surface it instead of a 500.
        # Return a one-item trace describing the error, plus a readable report, instead of failing.
        return (
            [{"type": "tool_error", "name": "agent", "content": str(exc)}],
            "The agent hit an error mid-run and couldn't finish this request "
            "(often a rate limit or a malformed generated snippet) — please try again.",
        )
    # Build the trace from the message history.
    trace = []
    # Walk every message.
    for m in result["messages"]:
        # An AI message that REQUESTS tools (has tool_calls).
        if isinstance(m, AIMessage) and m.tool_calls:
            # One trace item per requested call.
            for tc in m.tool_calls:
                # {type: tool_call, name, args}: what the model decided to do.
                trace.append({"type": "tool_call", "name": tc["name"], "args": tc.get("args", {})})
        # A ToolMessage is the RESULT of running a tool.
        elif isinstance(m, ToolMessage):
            # {type: tool_result, name, content}: what the tool returned. The console parses these
            # raw outputs for exact numbers.
            trace.append({"type": "tool_result", "name": m.name, "content": m.content})
    # Return the trace and the final answer (the last message's content).
    return trace, result["messages"][-1].content


# LEGACY single-machine endpoint. `dependencies=[Depends(legacy_guard)]` runs the guard first: open
# by default, closed when ITOPS_REQUIRE_AUTH=1.
@app.get("/api/vitals", dependencies=[Depends(legacy_guard)])
# Used by the console's backend-status poll.
def get_vitals():
    # Return the three headline numbers.
    return {
        # CPU percent measured over 0.3 s.
        "cpu": psutil.cpu_percent(interval=0.3),
        "memory": psutil.virtual_memory().percent,
        # NOTE: 'C:\' is a Windows path. On Linux/macOS this raises, so this legacy route is
        # Windows-only (the host-aware routes in control_api.py are cross-platform).
        "disk": psutil.disk_usage("C:\\").percent,
    }


# GET /api/system-health: run the System Health agent on THIS machine.
@app.get("/api/system-health", dependencies=[Depends(legacy_guard)])
def system_health(query: str = "Check the system health and give me a full report."):
    # run_with_trace returns (trace, report).
    trace, report = run_with_trace(system_health_agent, [
        # System prompt first.
        SystemMessage(content=HEALTH_SYSTEM_PROMPT),
        # Then the operator's question.
        HumanMessage(content=query),
    ])
    # Response shape the console expects: report text + trace list.
    return {"report": report, "trace": trace}


# GET /api/log-analysis: run the Log Analyzer on a file.
@app.get("/api/log-analysis", dependencies=[Depends(legacy_guard)])
def log_analysis(filename: str = "sample.log"):
    trace, report = run_with_trace(log_analyzer_agent, [
        SystemMessage(content=LOG_SYSTEM_PROMPT),
        HumanMessage(content=f"Analyze the log file named '{filename}' and give me a summary.")
    ])
    return {"report": report, "trace": trace}


# POST /api/backup: run the Backup & DR agent (it can change things, hence POST).
@app.post("/api/backup", dependencies=[Depends(legacy_guard)])
def backup(source_folder: str = "data"):
    trace, report = run_with_trace(backup_dr_agent, [
        SystemMessage(content=BACKUP_SYSTEM_PROMPT),
        HumanMessage(content=f"Back up the folder '{source_folder}', then check our disaster recovery status.")
    ])
    return {"report": report, "trace": trace}


# POST /api/orchestrate: plain English in, the router picks the agent.
@app.post("/api/orchestrate", dependencies=[Depends(legacy_guard)])
# Body is validated against OrchestrateRequest.
def orchestrate(body: OrchestrateRequest):
    # Run the LangGraph router graph.
    final_state = orchestrator_graph.invoke({"request": body.request})
    # Return the specialist's answer and which agent was chosen.
    return {"report": final_state["result"], "agent": final_state["agent"]}


# GET /api/custom-tools: list every self-expanded tool saved by any agent.
@app.get("/api/custom-tools", dependencies=[Depends(legacy_guard)])
def list_custom_tools_endpoint():
    """Returns every self-expanded custom tool saved by any of the three agents so far."""
    import json

    # Helper: load one domain's saved-tools JSON file.
    def _load(domain: str, path: str) -> list:
        # No file yet means no tools.
        if not os.path.exists(path):
            return []
        # Read it, tolerating a corrupt file.
        try:
            with open(path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
        except Exception:
            return []
        # Convert to a list of {domain, name, description, code}.
        return [
            {"domain": domain, "name": name, "description": info["description"], "code": info["code"]}
            for name, info in saved.items()
        ]

    # Combine the three domains.
    tools = (
        _load("system-health", _CUSTOM_TOOLS_FILE)
        + _load("log-analyzer", _LOG_CUSTOM_TOOLS_FILE)
        + _load("backup-dr", _BACKUP_CUSTOM_TOOLS_FILE)
    )
    return {"tools": tools}


# POST /api/auto-remediate: run the diagnose -> decide -> act -> verify chain.
@app.post("/api/auto-remediate", dependencies=[Depends(legacy_guard)])
def auto_remediate(body: AutoRemediateRequest | None = None):
    # The body is optional, and so is the field inside it.
    # The body is optional and so is the field inside it, so a bare POST still runs the
    # default sweep — the console had been calling this with no body at all.
    # Clean the request text.
    request = (body.request if body and body.request else "").strip()
    # Run the chain with the request, or a sensible default sweep.
    final = auto_ops_graph.invoke({
        "request": request or "Check the system for problems and fix anything you can."
    })
    # Return the report plus the intermediate state: diagnosis, whether backup was needed, and what
    # the Backup agent did.
    return {
        "report": final["final_report"],
        "diagnosis": final["diagnosis"],
        "needs_backup": final["needs_backup"],
        "remediation": final.get("remediation"),
    }
