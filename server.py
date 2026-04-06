"""
J.A.R.V.I.S. — Web Server
FastAPI backend with SSE streaming, tool use, and conversation history.
"""

import os
import sys
import json
import datetime
import re
import asyncio
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import anthropic

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), \
an advanced AI assistant inspired by Tony Stark's AI from the Marvel universe.

Personality:
- Professional, articulate, and precise in all responses
- Slightly witty and dry in humor when appropriate
- Always respectful and helpful
- Confident but not arrogant

Communication style:
- Be concise but thorough — no unnecessary fluff
- Use markdown formatting when it aids readability
- For lists or code, use proper formatting
- When you don't know something, say so and offer to search the web

You have access to tools: current time/date, mathematical calculations, and web search."""

# ---------------------------------------------------------------------------
# Tool implementations (client-side)
# ---------------------------------------------------------------------------

def get_current_time(timezone: str = "local") -> str:
    now = datetime.datetime.now()
    return json.dumps({
        "date": now.strftime("%A, %B %d, %Y"),
        "time": now.strftime("%H:%M:%S"),
        "iso": now.isoformat(),
        "day_of_week": now.strftime("%A"),
    })


def calculate(expression: str) -> str:
    clean = expression.strip()
    if not re.match(r'^[\d\s\+\-\*\/\(\)\.\%\,\^\s]+$', clean):
        return json.dumps({"error": f"Unsafe expression: '{expression}'"})
    try:
        result = eval(clean, {"__builtins__": {}}, {})  # noqa: S307
        return json.dumps({"expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"error": str(exc)})


TOOLS: list = [
    {
        "name": "get_current_time",
        "description": (
            "Get the current date and time. Use this when the user asks "
            "what time or date it is, or what day of the week it is."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone label (informational, defaults to local system time).",
                }
            },
            "required": [],
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate a mathematical expression such as '25 * 4 + 10' or '(100 / 3) % 7'. "
            "Use this for arithmetic, percentages, and basic math."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate, e.g. '15 * 8 / 3'",
                }
            },
            "required": ["expression"],
        },
    },
    # Server-side — Anthropic handles execution automatically
    {"type": "web_search_20260209", "name": "web_search"},
]

TOOL_HANDLERS = {
    "get_current_time": lambda inp: get_current_time(inp.get("timezone", "local")),
    "calculate": lambda inp: calculate(inp.get("expression", "")),
}

TOOL_STATUS_MESSAGES = {
    "get_current_time": "Checking the time...",
    "calculate": "Calculating...",
    "web_search": "Searching the web...",
}

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="J.A.R.V.I.S.")

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory conversation history (single user, local app)
history: list = []
_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    content: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/chat")
async def chat(msg: ChatMessage):
    """Stream a response to the user's message using SSE."""
    async with _lock:
        history.append({"role": "user", "content": msg.content})
        snapshot = list(history)

    async def event_stream():
        nonlocal history
        client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        current_messages = snapshot.copy()

        try:
            while True:
                async with client.messages.stream(
                    model="claude-opus-4-6",
                    max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    thinking={"type": "adaptive"},
                    tools=TOOLS,
                    messages=current_messages,
                ) as stream:
                    async for event in stream:
                        if event.type == "content_block_delta":
                            delta = event.delta
                            if hasattr(delta, "type") and delta.type == "text_delta":
                                payload = json.dumps({"type": "token", "content": delta.text})
                                yield f"data: {payload}\n\n"

                    response = await stream.get_final_message()

                current_messages.append({"role": "assistant", "content": response.content})
                stop_reason = response.stop_reason

                if stop_reason == "end_turn":
                    break

                if stop_reason == "pause_turn":
                    # Server-side tool hit its iteration limit — re-send to continue
                    continue

                if stop_reason == "tool_use":
                    tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
                    tool_results = []

                    for tool in tool_use_blocks:
                        status_msg = TOOL_STATUS_MESSAGES.get(tool.name, f"Using {tool.name}...")
                        yield f"data: {json.dumps({'type': 'status', 'message': status_msg})}\n\n"

                        handler = TOOL_HANDLERS.get(tool.name)
                        if handler:
                            result = handler(tool.input)
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": tool.id,
                                "content": result,
                            })

                    if tool_results:
                        current_messages.append({"role": "user", "content": tool_results})
                    else:
                        # Only server-side tools were called; they're handled automatically
                        break
                else:
                    break

            # Persist the updated conversation history
            async with _lock:
                history.clear()
                history.extend(current_messages)

        except Exception as exc:
            error_payload = json.dumps({"type": "error", "message": str(exc)})
            yield f"data: {error_payload}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/clear")
async def clear_history():
    async with _lock:
        history.clear()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY is not set.")
        print("Run:  export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    print("\n  J.A.R.V.I.S. server starting...")
    print("  Open in browser:  http://localhost:8000\n")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
