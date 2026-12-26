# ai-projects

My personal AI projects. Each project lives in its own folder at the repo root
(e.g. `llm-cli-qa/`). I'm learning by building these, and I experiment in the code a lot.

## How to write code here

- **Write simple, human-style code, not "AI-style" code.** Code a learner can read
  top to bottom and change easily:
  - Plain `if` / `else` and `for` loops over clever one-liners, nested ternaries,
    `**kwargs` dict-splatting, or slice tricks like `items[:] = ...`.
  - Small functions with clear names; one job each.
  - Spell out keyword arguments in API calls so each setting is visible.
  - Put settings I may want to tweak (model, limits, defaults) as constants at the top
    of the file.
- **Comment generously.** Explain *what* each part does and *why* — new concepts
  especially (streaming, tokens, system prompts, stop reasons, JSON Schema, etc.).
  Use section headers (`# ----- Settings -----`) to split longer files.
- Tests should be just as readable: plain fakes instead of heavy mocking, with a
  comment on what each test checks.

## Project setup

- Python 3.13 with `uv` (`uv sync`, `uv run ...`).
- The machine's package-age check (safe-chain) blocks brand-new releases. Each
  project sets `[tool.uv] exclude-newer` in `pyproject.toml` instead of turning
  the check off.
- The OpenAI API key is `OPENAI_API_KEY` in the `.env` file at the repo root. Every project loads
  that file with `python-dotenv`. Git ignores it. Never commit it.
