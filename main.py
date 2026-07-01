"""
main.py
CLI chat loop for the local, persistent, self-improving Hermes Agent.

- Talks to a local Ollama server via its OpenAI-compatible endpoint.
- Uses ChromaDB + sentence-transformers for persistent long-term memory.
- Supports tool calling using the Hermes-style <tool_call>{...}</tool_call> JSON format.
- Commands: /clear (wipe memory), /exit (quit).

Run with:  python main.py
"""

import json
import re

from openai import OpenAI

import config
import tools
from memory import MemoryStore


def pick_available_model(client: OpenAI) -> str:
    """
    Ask Ollama which models are actually installed, and pick the first
    candidate from config.MODEL_CANDIDATES that's available. Falls back
    to the first candidate name if we can't determine availability
    (Ollama will just error clearly if it's truly missing).
    """
    try:
        available = [m.id for m in client.models.list().data]
    except Exception as e:
        print(f"[warn] Could not list Ollama models ({e}). Assuming first candidate is available.")
        return config.MODEL_CANDIDATES[0]

    for candidate in config.MODEL_CANDIDATES:
        # Ollama model ids often look like "llama3:latest" — match by prefix
        for m in available:
            if m == candidate or m.startswith(candidate + ":") or m.startswith(candidate):
                print(f"[main] Using model: {m}")
                return m

    print(f"[warn] None of {config.MODEL_CANDIDATES} found in Ollama. "
          f"Available models: {available}")
    print(f"[warn] Defaulting to '{config.MODEL_CANDIDATES[0]}' — pull it with "
          f"'ollama pull {config.MODEL_CANDIDATES[0]}' if this fails.")
    return config.MODEL_CANDIDATES[0]


def extract_tool_call(text: str):
    """
    Look for a Hermes-style <tool_call>{...}</tool_call> block in the model's
    output. Returns (name, arguments_dict) if found, else None.
    """
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not match:
        return None

    raw_json = match.group(1)
    try:
        data = json.loads(raw_json)
        name = data.get("name")
        arguments = data.get("arguments", {})
        if name:
            return name, arguments
    except json.JSONDecodeError:
        return None

    return None


def build_system_prompt(memory_context: str) -> str:
    return config.SYSTEM_PROMPT_TEMPLATE.format(
        memory_context=memory_context if memory_context else "(no relevant memories found)",
        tool_descriptions=tools.get_tool_descriptions(),
    )


def run_agent_turn(client: OpenAI, model: str, memory: MemoryStore,
                    conversation: list, user_message: str) -> str:
    """
    Handles one full user turn, including any tool-call loop, and returns
    the final natural-language reply from the assistant.
    """
    # 1. Retrieve relevant long-term memories for this message
    relevant = memory.retrieve_relevant(user_message)
    memory_context = "\n".join(relevant) if relevant else ""

    # 2. Build the system prompt fresh each turn (includes retrieved memories)
    system_prompt = build_system_prompt(memory_context)

    # 3. Assemble the message list: system + running short-term conversation + new user msg
    messages = [{"role": "system", "content": system_prompt}] + conversation + [
        {"role": "user", "content": user_message}
    ]

    final_reply = None
    iterations = 0

    while iterations < config.MAX_TOOL_ITERATIONS:
        iterations += 1

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
        assistant_text = response.choices[0].message.content or ""

        tool_call = extract_tool_call(assistant_text)

        if tool_call is None:
            # No tool call — this is the final answer.
            final_reply = assistant_text.strip()
            break

        # A tool call was requested — execute it and feed the result back.
        name, arguments = tool_call
        print(f"[tool] Calling {name}({arguments})...")
        tool_result = tools.call_tool(name, arguments)

        # Record the assistant's tool-call turn and the tool's response
        messages.append({"role": "assistant", "content": assistant_text})
        messages.append({
            "role": "user",
            "content": f"<tool_response>\n{tool_result}\n</tool_response>"
        })

    if final_reply is None:
        final_reply = "(Agent stopped after too many tool calls without a final answer.)"

    return final_reply


def main():
    print("=" * 60)
    print("Hermes Local Agent — persistent, self-improving CLI chatbot")
    print("Type /exit to quit, /clear to wipe long-term memory.")
    print("=" * 60)

    client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key=config.OLLAMA_API_KEY)
    model = pick_available_model(client)

    memory = MemoryStore()

    # Short-term (in-session) conversation history, separate from long-term vector memory.
    # Kept small so the context window doesn't blow up; long-term recall comes from ChromaDB.
    conversation = []
    MAX_SHORT_TERM_TURNS = 6  # user+assistant pairs kept verbatim in-session

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[main] Exiting.")
            break

        if not user_input:
            continue

        if user_input.lower() == "/exit":
            print("[main] Goodbye!")
            break

        if user_input.lower() == "/clear":
            memory.clear()
            conversation = []
            continue

        # Run the agent (handles tool calls internally)
        reply = run_agent_turn(client, model, memory, conversation, user_input)

        print(f"\nAgent: {reply}")

        # Persist this turn to long-term memory (ChromaDB)
        memory.add_turn("user", user_input)
        memory.add_turn("assistant", reply)

        # Update short-term in-session conversation buffer
        conversation.append({"role": "user", "content": user_input})
        conversation.append({"role": "assistant", "content": reply})
        conversation = conversation[-(MAX_SHORT_TERM_TURNS * 2):]


if __name__ == "__main__":
    main()