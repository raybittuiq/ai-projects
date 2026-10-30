"""
ask - a small command-line tool that sends a question to Claude and prints
the answer while Claude is still writing it (this is called "streaming").

Examples:
    ask "What is a vector database?"
    ask -s "Answer in one sentence." "Why is the sky blue?"
    ask --history chats/rust.json "What is ownership in Rust?"
    ask --json "Pros and cons of SQLite?"
    ask -i          (keep asking follow-up questions)
"""

import argparse
import json
import sys
from pathlib import Path

import anthropic

# ---------------------------------------------------------------------------
# Settings - change these to experiment
# ---------------------------------------------------------------------------

# Which Claude model we talk to.
MODEL = "claude-opus-5-5"

# The maximum number of tokens (small word-pieces) Claude may write in one answer.
# Because we stream the answer, a big number is fine - the request won't time out.
MAX_TOKENS = 64000

# Sometimes Claude's safety checks decline a question (a "refusal").
# With this beta switched on, the API automatically retries the question
# on a backup model that Anthropic picks for us.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# In interactive mode (-i) we stop after this many questions,
# so the loop can never run forever by accident.
MAX_QUESTIONS_PER_SESSION = 100

# The shape of the answer when you use --json.
# This is a "JSON Schema". It says: give me an object with an "answer" string
# and a "key_points" list of strings - and no other fields.
DEFAULT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "key_points"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Conversation history (saved in a JSON file)
# ---------------------------------------------------------------------------

def load_history(history_file):
    """Read earlier messages from a JSON file. Returns an empty list if there are none."""
    # No --history flag was given, so we start a brand-new conversation.
    if history_file is None:
        return []

    # The file doesn't exist yet - this is the first question in this conversation.
    if not history_file.exists():
        return []

    text = history_file.read_text()
    return json.loads(text)


def save_history(history_file, history):
    """Write all messages back to the JSON file so the next run can continue."""
    if history_file is None:
        return

    # Create the folder if needed (e.g. "chats/" in "chats/rust.json").
    history_file.parent.mkdir(parents=True, exist_ok=True)

    text = json.dumps(history, indent=2)
    history_file.write_text(text)


# ---------------------------------------------------------------------------
# Talking to Claude
# ---------------------------------------------------------------------------

def build_output_config(effort, json_schema):
    """
    output_config holds settings about HOW Claude should answer.

    - effort: how hard Claude thinks before answering (low ... max).
    - format: only for --json. Forces the answer to be JSON matching the schema.
    """
    output_config = {"effort": effort}

    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}

    return output_config


def ask_claude(client, history, question, system_prompt, output_config):
    """
    Send the question to Claude and print the answer as it arrives.

    Returns Claude's reply (a list of content blocks) so we can save it in the
    history. Returns None if something went wrong.
    """
    # The API does not remember anything between calls.
    # So every time we send the WHOLE conversation so far, plus the new question.
    messages = history + [{"role": "user", "content": question}]

    # The system prompt is optional. If we don't have one, we tell the SDK
    # to leave the "system" field out of the request completely.
    if system_prompt:
        system = system_prompt
    else:
        system = anthropic.omit

    try:
        # messages.stream() opens a live connection. Claude's answer arrives in
        # small pieces of text, and we print each piece the moment it comes in.
        # We use client.beta because "fallbacks" is a beta feature.
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            output_config=output_config,
            betas=[FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            for piece_of_text in stream.text_stream:
                # end="" -> don't add a newline after each piece
                # flush=True -> show it on screen right away
                print(piece_of_text, end="", flush=True)

            # When the stream is done, get the complete message
            # (it includes the stop reason and all content blocks).
            final_message = stream.get_final_message()

    # Each kind of failure gets its own clear message instead of a long traceback.
    except anthropic.AuthenticationError:
        print("error: your ANTHROPIC_API_KEY was rejected - check the key", file=sys.stderr)
        return None
    except anthropic.RateLimitError:
        print("error: too many requests - wait a bit and try again", file=sys.stderr)
        return None
    except anthropic.APIStatusError as error:
        print(f"error: the API returned {error.status_code}: {error.message}", file=sys.stderr)
        return None
    except anthropic.APIConnectionError:
        print("error: could not reach the Anthropic API - check your internet", file=sys.stderr)
        return None
    except TypeError:
        # The SDK raises this before sending anything when it can't find any API key.
        print("error: no API key found - set ANTHROPIC_API_KEY", file=sys.stderr)
        return None

    # Finish the answer with a newline.
    print()

    # stop_reason tells us WHY Claude stopped writing.
    #   "end_turn"   -> it finished normally
    #   "max_tokens" -> it hit MAX_TOKENS and the answer is cut off
    #   "refusal"    -> it declined (even after the fallback model tried)
    if final_message.stop_reason == "refusal":
        category = None
        if final_message.stop_details:
            category = final_message.stop_details.category
        print(f"[refused: {category or 'no category'}]", file=sys.stderr)
        return None

    if final_message.stop_reason == "max_tokens":
        print("[the answer was cut off because it hit MAX_TOKENS]", file=sys.stderr)

    # Claude's reply is a list of "content blocks" (text, thinking, ...).
    # They are Python objects, so we turn each one into a plain dict
    # that can be saved as JSON and sent back next time.
    reply = []
    for block in final_message.content:
        reply.append(block.model_dump(mode="json", exclude_none=True))
    return reply


def remember_turn(history, question, reply):
    """Add the question and Claude's reply to the conversation history."""
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})


# ---------------------------------------------------------------------------
# Interactive mode (-i)
# ---------------------------------------------------------------------------

def run_interactive(client, history, system_prompt, output_config, history_file):
    """Keep asking questions in one conversation until the user stops."""
    print("Interactive mode - press Enter on an empty line (or Ctrl-D) to quit.", file=sys.stderr)

    for _ in range(MAX_QUESTIONS_PER_SESSION):
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D or Ctrl-C -> quit nicely
            print(file=sys.stderr)
            return

        # Empty line -> quit
        if not question:
            return

        reply = ask_claude(client, history, question, system_prompt, output_config)
        if reply is not None:
            remember_turn(history, question, reply)
            save_history(history_file, history)

    print(f"Reached the limit of {MAX_QUESTIONS_PER_SESSION} questions - bye!", file=sys.stderr)


# ---------------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    """Describe the command-line flags and read them."""
    parser = argparse.ArgumentParser(prog="ask", description="Ask Claude a question.")

    # nargs="*" lets you type the question without quotes: ask what is rust
    parser.add_argument("question", nargs="*", help="your question (or pipe it in on stdin)")

    parser.add_argument("-s", "--system", help="system prompt text")
    parser.add_argument("--system-file", type=Path, help="read the system prompt from a file")
    parser.add_argument("--history", type=Path, help="JSON file to keep the conversation in")
    parser.add_argument("-i", "--interactive", action="store_true", help="keep asking follow-up questions")
    parser.add_argument("--json", action="store_true", help="answer as JSON")
    parser.add_argument("--schema", type=Path, help="your own JSON Schema file for --json")
    parser.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        default="medium",
        help="how hard Claude thinks (default: medium)",
    )

    args = parser.parse_args(argv)

    # A few flag combinations don't make sense - stop early with a clear message.
    if args.system and args.system_file:
        parser.error("use either --system or --system-file, not both")
    if args.schema and not args.json:
        parser.error("--schema only works together with --json")

    return args


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)

    # 1. Work out the system prompt (from the flag or from a file).
    system_prompt = args.system
    if args.system_file:
        system_prompt = args.system_file.read_text()

    # 2. Work out the JSON schema, if --json was used.
    json_schema = None
    if args.json:
        if args.schema:
            json_schema = json.loads(args.schema.read_text())
        else:
            json_schema = DEFAULT_JSON_SCHEMA

    output_config = build_output_config(args.effort, json_schema)

    # 3. Create the client. It reads ANTHROPIC_API_KEY from the environment by itself.
    client = anthropic.Anthropic()

    # 4. Load earlier messages (empty list if this is a new conversation).
    history = load_history(args.history)

    # 5. Get the question: from the command line, or piped in like  echo "hi" | ask
    question = " ".join(args.question).strip()
    if not question and not args.interactive and not sys.stdin.isatty():
        question = sys.stdin.read().strip()

    # 6. Ask it.
    if question:
        reply = ask_claude(client, history, question, system_prompt, output_config)
        if reply is None:
            return 1  # non-zero exit code = something failed
        remember_turn(history, question, reply)
        save_history(args.history, history)
    elif not args.interactive:
        print("error: give a question, pipe one in, or use -i", file=sys.stderr)
        return 2

    # 7. With -i, keep the conversation going.
    if args.interactive:
        run_interactive(client, history, system_prompt, output_config, args.history)

    return 0


if __name__ == "__main__":
    sys.exit(main())
