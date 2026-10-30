"""`ask` - ask Claude a question from the terminal and stream the answer."""

import argparse
import json
import sys
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
MAX_TOKENS = 64000
# Re-run a refused request on Anthropic's recommended fallback model, routed by refusal category.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Used by --json when no --schema is given.
DEFAULT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "key_points"],
    "additionalProperties": False,
}


def load_history(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    return json.loads(path.read_text())


def save_history(path: Path | None, messages: list[dict]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(messages, indent=2))


def build_output_config(effort: str, json_schema: dict | None) -> dict:
    output_config: dict = {"effort": effort}
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    return output_config


def stream_answer(
    client: anthropic.Anthropic,
    messages: list[dict],
    system: str | None,
    output_config: dict,
) -> list[dict] | None:
    """Stream one answer to stdout. Returns the assistant content to keep in history, or None on refusal."""
    request = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
        "output_config": output_config,
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }
    if system:
        request["system"] = system

    with client.beta.messages.stream(**request) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        final = stream.get_final_message()
    print()

    if final.stop_reason == "refusal":
        category = final.stop_details.category if final.stop_details else None
        print(f"[refused: {category or 'no category'}]", file=sys.stderr)
        return None
    if final.stop_reason == "max_tokens":
        print("[answer cut off at max_tokens]", file=sys.stderr)
    # Keep every block (thinking, fallback, text) unchanged so later turns can replay them.
    return [block.model_dump(mode="json", exclude_none=True) for block in final.content]


def ask_once(client, messages, question, system, output_config) -> bool:
    """Ask one question, appending the turn to `messages`. Returns False if the turn failed."""
    turn = messages + [{"role": "user", "content": question}]
    try:
        content = stream_answer(client, turn, system, output_config)
    except anthropic.AuthenticationError:
        print("error: ANTHROPIC_API_KEY was rejected - check the key", file=sys.stderr)
        return False
    except TypeError:
        # Raised by the SDK before sending when no API key, token, or profile is configured.
        print("error: no credentials found - set ANTHROPIC_API_KEY", file=sys.stderr)
        return False
    except anthropic.RateLimitError:
        print("error: rate limited - wait and retry", file=sys.stderr)
        return False
    except anthropic.APIStatusError as e:
        print(f"error: API returned {e.status_code}: {e.message}", file=sys.stderr)
        return False
    except anthropic.APIConnectionError:
        print("error: could not reach the Anthropic API", file=sys.stderr)
        return False
    if content is None:
        return False
    messages[:] = turn + [{"role": "assistant", "content": content}]
    return True


def run_interactive(client, messages, system, output_config, history_path) -> None:
    print("Interactive mode - empty line or Ctrl-D to quit.", file=sys.stderr)
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return
        if not question:
            return
        if ask_once(client, messages, question, system, output_config):
            save_history(history_path, messages)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ask", description=__doc__)
    parser.add_argument("question", nargs="*", help="question to ask; read from stdin when omitted and stdin is piped")
    parser.add_argument("-s", "--system", help="system prompt text")
    parser.add_argument("--system-file", type=Path, help="read the system prompt from a file")
    parser.add_argument("--history", type=Path, help="JSON file to load the conversation from and save it back to")
    parser.add_argument("-i", "--interactive", action="store_true", help="keep asking follow-ups in one conversation")
    parser.add_argument("--json", action="store_true", help="answer as JSON matching --schema (default: answer + key_points)")
    parser.add_argument("--schema", type=Path, help="JSON Schema file for --json output")
    parser.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        default="medium",
        help="how hard Claude thinks (default: medium)",
    )
    args = parser.parse_args(argv)
    if args.system and args.system_file:
        parser.error("use either --system or --system-file, not both")
    if args.schema and not args.json:
        parser.error("--schema needs --json")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    system = args.system_file.read_text() if args.system_file else args.system
    json_schema = None
    if args.json:
        json_schema = json.loads(args.schema.read_text()) if args.schema else DEFAULT_JSON_SCHEMA
    output_config = build_output_config(args.effort, json_schema)

    client = anthropic.Anthropic()
    messages = load_history(args.history)

    question = " ".join(args.question).strip()
    if not question and not args.interactive and not sys.stdin.isatty():
        question = sys.stdin.read().strip()

    if question:
        if not ask_once(client, messages, question, system, output_config):
            return 1
        save_history(args.history, messages)
    elif not args.interactive:
        print("error: give a question, pipe one on stdin, or use -i", file=sys.stderr)
        return 2

    if args.interactive:
        run_interactive(client, messages, system, output_config, args.history)
    return 0


if __name__ == "__main__":
    sys.exit(main())
