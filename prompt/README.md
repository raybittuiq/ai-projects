# prompt

A playground for writing prompts and trying them on an OpenAI model (`gpt-6-luna`).

## Setup

```bash
cd prompt
uv sync
export OPENAI_API_KEY='sk-...'   # or keep it in the Keychain and export from there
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
