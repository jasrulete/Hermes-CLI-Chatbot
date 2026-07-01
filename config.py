"""
config.py
Central configuration for the Hermes Agent CLI.
Edit values here instead of hunting through the codebase.
"""

import os

# --- Ollama / LLM settings ---
OLLAMA_BASE_URL = "http://localhost:11434/v1"   # OpenAI-compatible endpoint exposed by Ollama
OLLAMA_API_KEY = "ollama"                        # dummy value; Ollama doesn't check it, but the
                                                  # OpenAI client library requires *something* to be set

# Preferred model, with fallbacks if it's not pulled locally.
# Updated to match models already installed on this machine (see `ollama list`).
MODEL_CANDIDATES = [
    "qwen2.5:7b",
    "qwen2.5:3b",
]

# --- Memory / embeddings settings ---
CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
CHROMA_COLLECTION_NAME = "hermes_agent_memory"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"        # small, fast, fully local sentence-transformers model

# How many past memories to retrieve as context for each new message
MEMORY_TOP_K = 4

# --- Agent behavior ---
MAX_TOOL_ITERATIONS = 4   # safety cap on tool-call loops per user turn
SYSTEM_PROMPT_TEMPLATE = """You are Hermes, a helpful, persistent, local AI assistant.
You have access to tools and a long-term memory of past conversations with the user.

Relevant memories from past conversations (may be empty):
{memory_context}

You can call tools when they would help answer the user's question. Available tools:

{tool_descriptions}

STRICT RULE: To call a tool, your ENTIRE response must be ONLY this, with no other words before or after:
<tool_call>
{{"name": "tool_name", "arguments": {{"arg1": "value1"}}}}
</tool_call>

Example of a correct tool call response (nothing else in the message):
<tool_call>
{{"name": "duckduckgo_search", "arguments": {{"query": "latest Node.js version"}}}}
</tool_call>

Never explain that you are about to call a tool. Never ask permission to call a tool — just call it directly if needed.
After you receive a <tool_response>, use it to compose your final natural-language answer to the user in plain text (no tags, no JSON).

If you don't need a tool, just answer normally in plain text.
"""