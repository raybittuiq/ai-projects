"""
Tests for the ask CLI.

We never call the real API here (that costs money and needs a key).
Instead we build a tiny fake client that pretends to stream an answer.
"""

from types import SimpleNamespace

import pytest

from ask_cli import cli

# ---------------------------------------------------------------------------
# A fake Anthropic client
# ---------------------------------------------------------------------------

class FakeBlock:
    """Pretends to be one content block (like a text block) in Claude's reply."""

    def __init__(self, data):
        self.data = data

    def model_dump(self, **kwargs):
        return self.data


class FakeStream:
    """Pretends to be what client.beta.messages.stream(...) returns."""

    def __init__(self, text_pieces, final_message):
        self.text_stream = text_pieces
        self.final_message = final_message

    # These two methods let it be used in a "with ... as stream:" block.
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def get_final_message(self):
        return self.final_message


def make_final_message(stop_reason="end_turn", text="Hi", stop_details=None):
    """Build a fake finished message with one text block."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=[FakeBlock({"type": "text", "text": text})],
    )


def make_fake_client(final_message, text_pieces=("Hi",)):
    """
    Build a fake client. Every request it receives is stored in `requests`,
    so a test can check what we would have sent to the API.
    """
    requests = []

    def fake_stream(**request):
        requests.append(request)
        return FakeStream(list(text_pieces), final_message)

    messages = SimpleNamespace(stream=fake_stream)
    beta = SimpleNamespace(messages=messages)
    client = SimpleNamespace(beta=beta)
    return client, requests


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_answer_is_printed_and_returned(capsys):
    client, requests = make_fake_client(make_final_message())

    reply = cli.ask_claude(client, [], "hello?", "be brief", {"effort": "low"})

    # The streamed text was printed, followed by a newline.
    assert capsys.readouterr().out == "Hi\n"
    # The reply comes back as plain dicts, ready to save.
    assert reply == [{"type": "text", "text": "Hi"}]

    # Check what we sent.
    sent = requests[0]
    assert sent["system"] == "be brief"
    assert sent["messages"] == [{"role": "user", "content": "hello?"}]
    assert sent["fallbacks"] == "default"
    assert sent["betas"] == [cli.FALLBACK_BETA]


def test_earlier_messages_are_sent_again():
    client, requests = make_fake_client(make_final_message())
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [{"type": "text", "text": "one"}]},
    ]

    cli.ask_claude(client, history, "second", None, {"effort": "low"})

    sent_messages = requests[0]["messages"]
    assert len(sent_messages) == 3
    assert sent_messages[0]["content"] == "first"
    assert sent_messages[2]["content"] == "second"
    # No system prompt -> the "system" field is left out.
    assert requests[0]["system"] is cli.anthropic.omit


def test_refusal_returns_none(capsys):
    details = SimpleNamespace(category="cyber")
    final_message = make_final_message(stop_reason="refusal", stop_details=details)
    client, _ = make_fake_client(final_message, text_pieces=())

    reply = cli.ask_claude(client, [], "q", None, {"effort": "low"})

    assert reply is None
    assert "[refused: cyber]" in capsys.readouterr().err


def test_remember_turn_adds_question_and_reply():
    history = []
    cli.remember_turn(history, "hi", [{"type": "text", "text": "hello"}])

    assert history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
    ]


def test_history_is_saved_and_loaded(tmp_path):
    history_file = tmp_path / "chats" / "test.json"

    # Nothing saved yet -> empty list.
    assert cli.load_history(history_file) == []

    history = [{"role": "user", "content": "hi"}]
    cli.save_history(history_file, history)
    assert cli.load_history(history_file) == history


def test_json_flag_adds_the_schema():
    with_json = cli.build_output_config("medium", cli.DEFAULT_JSON_SCHEMA)
    assert with_json == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": cli.DEFAULT_JSON_SCHEMA},
    }

    without_json = cli.build_output_config("low", None)
    assert without_json == {"effort": "low"}


@pytest.mark.parametrize(
    "argv",
    [
        ["-s", "x", "--system-file", "f", "q"],  # two system prompts at once
        ["--schema", "s.json", "q"],  # --schema without --json
    ],
)
def test_bad_flag_combinations_are_rejected(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)
