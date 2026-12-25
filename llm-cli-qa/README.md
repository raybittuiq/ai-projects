# ask-cli

Ask an OpenAI model (default `gpt-6-luna`) a question from the terminal and stream the answer.

## Setup

```bash
cd llm-cli-qa
uv sync
# put OPENAI_API_KEY in the .env file at the root of ai-projects (see ../.env.example)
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

# Pick a model or how hard it thinks (--effort: none|low|medium|high, default medium)
uv run ask --model gpt-5.5 --effort high "Prove there are infinitely many primes"

# Randomness, 0 to 2 (only sent when given; switches --effort to none,
# because the model can only use a custom temperature when it is not thinking)
uv run ask --temperature 1.2 "Give me a name for a coffee shop"
```

If the model refuses or OpenAI's content filter stops it, the CLI prints a
`[refused: ...]` / `[stopped by the content filter]` note and exits non-zero.

## Tests

```bash
uv run pytest
```
