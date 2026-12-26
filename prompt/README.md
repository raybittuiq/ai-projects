# prompt

A playground for writing prompts and trying them on an OpenAI model (`gpt-6-luna`).

## Setup

```bash
cd prompt
uv sync
# put OPENAI_API_KEY in the .env file at the root of ai-projects (see ../.env.example)
```

## Usage

```bash
uv run main.py "What is a vector database?"
```

Edit `prompts/starter.txt` to change how the model answers. To use another
prompt file, change `PROMPT_FILE` at the top of `main.py`.

## Tests

```bash
uv run pytest
```
