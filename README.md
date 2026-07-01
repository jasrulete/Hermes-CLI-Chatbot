# Hermes Local Agent

A persistent, self-improving CLI chatbot that runs **100% locally and free**:

- **LLM**: local Ollama model (configured for `qwen2.5-coder:7b`, fallback `deepseek-v2:16b`)
- **Memory**: ChromaDB (local, persistent vector store) + `sentence-transformers` embeddings
- **Tools**: local file reading + free DuckDuckGo web search (no API keys)
- **Interface**: simple CLI chat loop

No OpenAI/Anthropic API keys. No cloud services. Works offline after the initial
embedding model download.

## Setup (Windows / PowerShell)

Ollama is assumed to already be installed and running as a background service
(check the system tray icon, or run `ollama list` to confirm).

```powershell
cd C:\@JERIC\Coding\Hermes\hermes-agent

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

If PowerShell blocks `venv\Scripts\activate` with an execution policy error, run once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Run it

```powershell
python main.py
```

First run downloads the local `all-MiniLM-L6-v2` embedding model (a few hundred MB,
one-time, then fully offline).

## Usage

```
You: hi, remember that my favorite language is Python
Agent: Got it! I'll remember that your favorite language is Python.

You: search the web for the latest Python release
Agent: [calls duckduckgo_search tool automatically, then summarizes results]

You: read the file requirements.txt
Agent: [calls read_file tool automatically, then summarizes contents]

You: /clear
[memory] Memory cleared.

You: /exit
[main] Goodbye!
```

## How memory persistence works

Every user message and assistant reply is embedded with a local
`sentence-transformers` model (`all-MiniLM-L6-v2`) and stored in a ChromaDB
collection persisted to `.\chroma_db\` on disk. On each new message, the top-K
most semantically similar past turns are retrieved and injected into the
system prompt as context — so the agent "remembers" things across restarts,
not just within a single session.

## How tool calling works

The system prompt instructs the model to emit:

```
<tool_call>
{"name": "duckduckgo_search", "arguments": {"query": "..."}}
</tool_call>
```

`main.py` parses this, executes the corresponding Python function in
`tools.py`, and feeds the result back to the model as a `<tool_response>`
so it can produce a final natural-language answer.

## Switching models

Edit `MODEL_CANDIDATES` in `config.py` — the app auto-picks the first one
found installed via `ollama list`. Pull a new model any time with:

```powershell
ollama pull <model-name>
```

## Troubleshooting

- **`Connection refused` errors**: confirm Ollama is running — check the
  system tray icon, or run `ollama list` in a new terminal.
- **Model not found**: run `ollama list` to see installed models, and update
  `MODEL_CANDIDATES` in `config.py` to match exactly.
- **`python` not recognized**: install Python from https://python.org and
  check "Add python.exe to PATH" during install, or use `py` instead.
- **Slow first run**: the embedding model downloads once and caches locally;
  subsequent runs are fully offline.
