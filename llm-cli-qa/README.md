# ask-cli

Ask Claude (`claude-opus-5-5`) a question from the terminal and stream the answer.

## Setup

```bash
cd llm-cli-qa
uv sync
export ANTHROPIC_API_KEY=...   # or keep it in the Keychain and export from there
```

## Usage

```bash
uv run ask "What is a vector database?"
echo "Explain TCP slow start" | uv run ask

# System prompt
uv run ask -s "Answer in one sentence." "Why is the sky blue?"
uv run ask --system-file prompts/tutor.txt "What is recursion?"

# Conversation history: saved to the file after each answer, reloaded next time
uv run ask --history chats/rust.json "What is ownership in Rust?"
uv run ask --history chats/rust.json "Show me an example"

# Interactive follow-ups in one conversation (combine with --history to persist it)
uv run ask -i

# Structured JSON output (default schema: {"answer": str, "key_points": [str]})
uv run ask --json "Pros and cons of SQLite?"
uv run ask --json --schema schema.json "List three Python web frameworks"

# Thinking depth
uv run ask --effort high "Prove there are infinitely many primes"
```

Refused requests are re-run on Anthropic's recommended fallback model
(`fallbacks: "default"`). If the fallback also refuses, the CLI prints
`[refused: ...]` and exits non-zero.

## Tests

```bash
uv run pytest
```
