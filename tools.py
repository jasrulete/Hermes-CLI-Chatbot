"""
tools.py
Local, free tools the agent can call:
  - read_file(path): reads a local file's contents
  - duckduckgo_search(query): searches the web via duckduckgo-search (no API key)
"""

import os
from ddgs import DDGS


def read_file(path: str) -> str:
    """
    Read and return the contents of a local text file.
    """
    try:
        if not os.path.exists(path):
            return f"Error: file not found at path '{path}'"

        if os.path.isdir(path):
            return f"Error: '{path}' is a directory, not a file."

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        # Cap output so we don't blow up the context window on huge files
        max_chars = 6000
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n... [truncated, file has {len(content)} chars total]"

        return content

    except Exception as e:
        return f"Error reading file '{path}': {e}"


def duckduckgo_search(query: str, max_results: int = 5) -> str:
    """
    Perform a free, keyless web search using DuckDuckGo and return
    a formatted summary of the top results.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = r.get("title", "")
                body = r.get("body", "")
                href = r.get("href", "")
                results.append(f"- {title}\n  {body}\n  Source: {href}")

        if not results:
            return f"No search results found for: {query}"

        return "Search results for '{}':\n\n{}".format(query, "\n\n".join(results))

    except Exception as e:
        return f"Error performing search for '{query}': {e}"


# --- Tool registry -----------------------------------------------------
# This maps tool names (as the LLM will call them) to actual Python functions,
# and also holds human-readable descriptions used in the system prompt.

TOOL_REGISTRY = {
    "read_file": {
        "function": read_file,
        "description": (
            "read_file(path: str) -> str\n"
            "  Reads a local file from disk and returns its text contents. "
            "Use this when the user asks about the contents of a specific local file."
        ),
    },
    "duckduckgo_search": {
        "function": duckduckgo_search,
        "description": (
            "duckduckgo_search(query: str) -> str\n"
            "  Searches the web via DuckDuckGo (no API key needed) and returns top results. "
            "Use this when the user asks about current events, facts you're unsure of, "
            "or anything that needs up-to-date web information."
        ),
    },
}


def get_tool_descriptions() -> str:
    """Return a formatted block describing all available tools, for the system prompt."""
    lines = []
    for name, meta in TOOL_REGISTRY.items():
        lines.append(f"- {meta['description']}")
    return "\n".join(lines)


def call_tool(name: str, arguments: dict) -> str:
    """
    Execute a tool by name with the given arguments dict.
    Returns the tool's string output, or an error message if something went wrong.
    """
    if name not in TOOL_REGISTRY:
        return f"Error: unknown tool '{name}'. Available tools: {list(TOOL_REGISTRY.keys())}"

    func = TOOL_REGISTRY[name]["function"]
    try:
        return func(**arguments)
    except TypeError as e:
        return f"Error: bad arguments for tool '{name}': {e}"
    except Exception as e:
        return f"Error running tool '{name}': {e}"