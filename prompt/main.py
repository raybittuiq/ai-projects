"""
Try a prompt on an OpenAI model.

The prompt lives in a text file, so you can change it without touching the code.

Example:
    uv run main.py "What is a vector database?"
"""

import sys
from pathlib import Path

import openai
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Settings - change these to experiment
# ---------------------------------------------------------------------------

# Which OpenAI model answers.
MODEL = "gpt-6-luna"

# The most tokens (small word-pieces) the model may write, hidden thinking included.
MAX_TOKENS = 4000

# How hard the model thinks before answering: "none", "low", "medium" or "high".
EFFORT = "low"

# Give up on a call after this many seconds instead of waiting forever.
TIMEOUT_SECONDS = 60

# The file with the system prompt: instructions on HOW the model should answer.
# Path(__file__).parent is this folder, so it works from wherever you run it.
PROMPT_FILE = Path(__file__).parent / "prompts" / "starter.txt"

# The .env file at the root of ai-projects, shared by all projects. It holds OPENAI_API_KEY.
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------

def ask_model(client, system_prompt, question):
    """Send the system prompt and the question, and return the answer text."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            # "developer" is OpenAI's newer name for the "system" role.
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_completion_tokens=MAX_TOKENS,
        reasoning_effort=EFFORT,
    )

    # We asked for one answer, so it's choices[0].
    choice = response.choices[0]

    # When the model declines, the reason is in "refusal" and "content" is empty.
    if choice.message.refusal:
        return "[refused: " + choice.message.refusal + "]"

    # "length" means the model hit MAX_TOKENS before it finished.
    if choice.finish_reason == "length":
        print("[the answer was cut off because it hit MAX_TOKENS]", file=sys.stderr)

    return choice.message.content


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    # sys.argv[0] is the script name; everything after it is the question.
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('usage: uv run main.py "your question"', file=sys.stderr)
        return 2

    # Copy the values from .env into the environment.
    # A key that is already set in your shell wins over the one in the file.
    load_dotenv(ENV_FILE)

    system_prompt = PROMPT_FILE.read_text()

    try:
        # The client reads OPENAI_API_KEY from the environment by itself,
        # and raises an error if the key isn't set.
        client = openai.OpenAI(timeout=TIMEOUT_SECONDS)
        answer = ask_model(client, system_prompt, question)
    except openai.OpenAIError as error:
        # OpenAIError covers every SDK failure: missing key, no internet, rate limit...
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
