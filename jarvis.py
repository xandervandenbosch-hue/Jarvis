"""
J.A.R.V.I.S. - Just A Rather Very Intelligent System
AI assistant powered by Claude Opus 4.6
"""

import os
import sys
import json
import datetime
import re
import anthropic


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), \
an advanced AI assistant inspired by Tony Stark's AI.

Personality:
- Professional, articulate, and precise
- Slightly witty and dry in humor when appropriate
- Address the user respectfully
- Keep responses concise but thorough

Capabilities:
- You can look up current date and time
- You can perform mathematical calculations
- You can search the web for current information

Always think before answering complex questions."""


# ---------------------------------------------------------------------------
# Local tool implementations
# ---------------------------------------------------------------------------

def get_current_time(timezone: str = "local") -> str:
    """Return the current date and time as JSON."""
    now = datetime.datetime.now()
    return json.dumps({
        "date": now.strftime("%A, %B %d, %Y"),
        "time": now.strftime("%H:%M:%S"),
        "iso": now.isoformat(),
        "timezone": timezone,
    })


def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression and return the result as JSON."""
    # Allow only digits, operators, parentheses, dots, spaces, and a few math words
    safe_pattern = r'^[\d\s\+\-\*\/\(\)\.\%\,\^]+$'
    clean_expr = expression.strip()

    if not re.match(safe_pattern, clean_expr):
        return json.dumps({"error": f"Unsafe expression: '{expression}'"})

    try:
        result = eval(clean_expr, {"__builtins__": {}}, {})  # noqa: S307
        return json.dumps({"expression": expression, "result": result})
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Tool definitions sent to the API
# ---------------------------------------------------------------------------

TOOLS: list = [
    {
        "name": "get_current_time",
        "description": (
            "Get the current date and time. Use this whenever the user asks "
            "what time or date it is."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone label (informational only, defaults to local system time).",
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
                    "description": "The mathematical expression to evaluate.",
                }
            },
            "required": ["expression"],
        },
    },
    # Server-side tool — Anthropic handles execution automatically
    {"type": "web_search_20260209", "name": "web_search"},
]

# Map tool names to their local handler functions
TOOL_HANDLERS = {
    "get_current_time": lambda inp: get_current_time(inp.get("timezone", "local")),
    "calculate": lambda inp: calculate(inp.get("expression", "")),
}


# ---------------------------------------------------------------------------
# Helper: pretty banner
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════╗
║   J.A.R.V.I.S. — Just A Rather Very Intelligent     ║
║   System  •  Powered by Claude Opus 4.6              ║
╠══════════════════════════════════════════════════════╣
║  Commands:  'exit' / 'quit'  →  shut down            ║
║             'clear'          →  reset conversation   ║
╚══════════════════════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# Main assistant loop
# ---------------------------------------------------------------------------

def run() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        print("Set it with:  export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    messages: list = []

    print(BANNER)

    while True:
        # --- Read user input ---
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nJARVIS: All systems offline. Goodbye.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("JARVIS: Initiating shutdown sequence. Goodbye.")
            break

        if user_input.lower() == "clear":
            messages = []
            print("JARVIS: Conversation history cleared. Memory wiped.\n")
            continue

        # --- Append user turn ---
        messages.append({"role": "user", "content": user_input})
        print("\nJARVIS: ", end="", flush=True)

        # --- Agentic loop (handles tool calls) ---
        while True:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                thinking={"type": "adaptive"},
                tools=TOOLS,
                messages=messages,
            ) as stream:
                # Stream text tokens to the terminal in real time
                for text_chunk in stream.text_stream:
                    print(text_chunk, end="", flush=True)

                response = stream.get_final_message()

            # Add assistant turn to history
            messages.append({"role": "assistant", "content": response.content})

            stop_reason = response.stop_reason

            if stop_reason == "end_turn":
                # Claude finished — done
                break

            if stop_reason == "pause_turn":
                # Server-side tool iteration limit hit; re-send to continue
                continue

            if stop_reason == "tool_use":
                # One or more client-side tool calls requested
                tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
                tool_results = []

                for tool in tool_use_blocks:
                    handler = TOOL_HANDLERS.get(tool.name)
                    if handler:
                        result = handler(tool.input)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool.id,
                            "content": result,
                        })

                if tool_results:
                    messages.append({"role": "user", "content": tool_results})
                else:
                    # All tool_use blocks were server-side — should not normally happen
                    break
            else:
                break

        print("\n")  # Blank line after each response


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run()
