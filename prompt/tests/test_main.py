"""
Tests for main.py.

We never call the real API (it costs money and needs a key).
A tiny fake client returns a ready-made answer instead.
"""

from types import SimpleNamespace

import main


def make_fake_client(content=None, refusal=None, finish_reason="stop"):
    """Build a fake client, plus a list that records every request sent to it."""
    requests = []

    def fake_create(**request):
        requests.append(request)
        message = SimpleNamespace(content=content, refusal=refusal)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice])

    completions = SimpleNamespace(create=fake_create)
    chat = SimpleNamespace(completions=completions)
    return SimpleNamespace(chat=chat), requests


# The prompt and the question are sent in the right roles, and we get the answer back.
def test_sends_prompt_and_question():
    client, requests = make_fake_client(content="Hi!")

    answer = main.ask_model(client, "Be nice.", "hello?")

    assert answer == "Hi!"
    assert requests[0]["messages"] == [
        {"role": "developer", "content": "Be nice."},
        {"role": "user", "content": "hello?"},
    ]


# A refusal is shown to the user instead of an empty answer.
def test_shows_refusal():
    client, requests = make_fake_client(refusal="I can't help with that.")

    answer = main.ask_model(client, "Be nice.", "something bad")

    assert answer == "[refused: I can't help with that.]"


# A cut-off answer is still returned, with a warning on stderr.
def test_warns_when_answer_is_cut_off(capsys):
    client, requests = make_fake_client(content="Once upon", finish_reason="length")

    answer = main.ask_model(client, "Be nice.", "tell me a story")

    assert answer == "Once upon"
    assert "cut off" in capsys.readouterr().err


# The prompt file that main.py points to exists and isn't empty.
def test_prompt_file_has_text():
    assert main.PROMPT_FILE.read_text().strip()
