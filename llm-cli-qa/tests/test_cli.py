"""
Tests for the ask CLI.

We never call the real API here (that costs money and needs a key).
Instead we build a tiny fake client that pretends to stream an answer.
"""

from types import SimpleNamespace

import pytest

from ask_cli import cli

# ---------------------------------------------------------------------------
# A fake OpenAI client
# ---------------------------------------------------------------------------

def make_chunk(content=None, refusal=None, finish_reason=None):
    """Build one fake streamed chunk, shaped like OpenAI's ChatCompletionChunk."""
    delta = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def make_fake_client(chunks):
    """
    Build a fake client whose chat.completions.create() returns our chunks.
    Every request it receives is stored in `requests`, so a test can check
    what we would have sent to the API.
    """
    requests = []

    def fake_create(**request):
        requests.append(request)
        return iter(chunks)

    completions = SimpleNamespace(create=fake_create)
    chat = SimpleNamespace(completions=completions)
    client = SimpleNamespace(chat=chat)
    return client, requests


def ask(client, history=None, question="hello?", system_prompt=None, temperature=None):
    """Small helper so each test doesn't repeat every argument."""
    if history is None:
        history = []
    return cli.ask_model(
        client,
        "test-model",
        history,
        question,
        system_prompt,
        "low",
        temperature,
        cli.openai.omit,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_answer_is_printed_and_returned(capsys):
    chunks = [make_chunk("Hel"), make_chunk("lo"), make_chunk(finish_reason="stop")]
    client, requests = make_fake_client(chunks)

    answer = ask(client, system_prompt="be brief")

    # The streamed pieces were printed one after another, then a newline.
    assert capsys.readouterr().out == "Hello\n"
    # The pieces are glued into one answer string.
    assert answer == "Hello"

    # Check what we sent: the system prompt goes first, as a "developer" message.
    sent = requests[0]
    assert sent["model"] == "test-model"
    assert sent["stream"] is True
    assert sent["messages"] == [
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": "hello?"},
    ]


def test_earlier_messages_are_sent_again():
    client, requests = make_fake_client([make_chunk("ok", finish_reason="stop")])
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
    ]

    ask(client, history=history, question="second")

    # No system prompt -> no developer message, just history + new question.
    assert requests[0]["messages"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "second"},
    ]


def test_refusal_returns_none(capsys):
    client, _ = make_fake_client([make_chunk(refusal="I can't help with that.", finish_reason="stop")])

    answer = ask(client)

    assert answer is None
    assert "[refused: I can't help with that.]" in capsys.readouterr().err


def test_content_filter_returns_none(capsys):
    client, _ = make_fake_client([make_chunk(finish_reason="content_filter")])

    assert ask(client) is None
    assert "content filter" in capsys.readouterr().err


def test_remember_turn_adds_question_and_answer():
    history = []
    cli.remember_turn(history, "hi", "hello")

    assert history == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_history_is_saved_and_loaded(tmp_path):
    history_file = tmp_path / "chats" / "test.json"

    # Nothing saved yet -> empty list.
    assert cli.load_history(history_file) == []

    history = [{"role": "user", "content": "hi"}]
    cli.save_history(history_file, history)
    assert cli.load_history(history_file) == history


def test_json_flag_adds_the_schema():
    response_format = cli.build_response_format(cli.DEFAULT_JSON_SCHEMA)
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"] == cli.DEFAULT_JSON_SCHEMA
    assert response_format["json_schema"]["strict"] is True

    # Without --json we leave response_format out of the request.
    assert cli.build_response_format(None) is cli.openai.omit


@pytest.mark.parametrize(
    "argv",
    [
        ["-s", "x", "--system-file", "f", "q"],  # two system prompts at once
        ["--schema", "s.json", "q"],  # --schema without --json
        ["--temperature", "-0.1", "q"],  # below the allowed range
        ["--temperature", "2.5", "q"],  # above the allowed range
    ],
)
def test_bad_flag_combinations_are_rejected(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


def test_temperature_is_left_out_when_not_given():
    client, requests = make_fake_client([make_chunk("ok", finish_reason="stop")])

    ask(client)

    # No --temperature -> we send "omit", so the field isn't in the request at all.
    assert requests[0]["temperature"] is cli.openai.omit


def test_temperature_is_sent_when_given():
    client, requests = make_fake_client([make_chunk("ok", finish_reason="stop")])

    ask(client, temperature=0.7)

    assert requests[0]["temperature"] == 0.7


def test_flag_defaults():
    args = cli.parse_args(["q"])

    # No --effort -> DEFAULT_EFFORT ("medium") is used.
    assert args.effort == cli.DEFAULT_EFFORT == "medium"
    # No --temperature -> None, meaning "don't send it".
    assert args.temperature is None

    # --temperature text is turned into a number.
    assert cli.parse_args(["--temperature", "0.3", "q"]).temperature == 0.3


def test_temperature_switches_effort_to_none():
    # --temperature without --effort -> effort becomes "none" automatically.
    args = cli.parse_args(["--temperature", "0.3", "q"])
    assert args.effort == "none"

    # Asking for "none" yourself is fine too.
    args = cli.parse_args(["--temperature", "0.3", "--effort", "none", "q"])
    assert args.effort == "none"

    # An explicit --effort without --temperature is kept as-is.
    assert cli.parse_args(["--effort", "high", "q"]).effort == "high"


def test_temperature_with_thinking_effort_is_rejected():
    # The model can't use a custom temperature while it thinks.
    with pytest.raises(SystemExit):
        cli.parse_args(["--temperature", "0.3", "--effort", "high", "q"])
