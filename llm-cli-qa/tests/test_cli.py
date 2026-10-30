from types import SimpleNamespace

import pytest

from ask_cli import cli


class FakeStream:
    def __init__(self, chunks, final):
        self.text_stream = chunks
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._final


class FakeBlock:
    def __init__(self, data):
        self._data = data

    def model_dump(self, **_):
        return self._data


def fake_client(final, chunks=("Hi",)):
    calls = []

    def stream(**request):
        calls.append(request)
        return FakeStream(list(chunks), final)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    return client, calls


def final_message(stop_reason="end_turn", text="Hi", stop_details=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=[FakeBlock({"type": "text", "text": text})],
    )


def test_ask_once_streams_and_appends_turn(capsys):
    client, calls = fake_client(final_message())
    messages = []
    ok = cli.ask_once(client, messages, "hello?", "be brief", {"effort": "low"})

    assert ok
    assert capsys.readouterr().out == "Hi\n"
    assert messages == [
        {"role": "user", "content": "hello?"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
    ]
    request = calls[0]
    assert request["system"] == "be brief"
    assert request["fallbacks"] == "default"
    assert request["betas"] == [cli.FALLBACK_BETA]


def test_ask_once_sends_prior_history():
    client, calls = fake_client(final_message())
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [{"type": "text", "text": "one"}]},
    ]
    cli.ask_once(client, messages, "second", None, {"effort": "low"})

    assert [m["content"] for m in calls[0]["messages"]][:2] == ["first", [{"type": "text", "text": "one"}]]
    assert "system" not in calls[0]
    assert len(messages) == 4


def test_refusal_leaves_history_unchanged(capsys):
    details = SimpleNamespace(category="cyber")
    client, _ = fake_client(final_message(stop_reason="refusal", stop_details=details), chunks=())
    messages = []

    assert not cli.ask_once(client, messages, "q", None, {"effort": "low"})
    assert messages == []
    assert "[refused: cyber]" in capsys.readouterr().err


def test_history_round_trip(tmp_path):
    path = tmp_path / "chats" / "c.json"
    assert cli.load_history(path) == []
    messages = [{"role": "user", "content": "hi"}]
    cli.save_history(path, messages)
    assert cli.load_history(path) == messages


def test_json_mode_sets_schema_format():
    config = cli.build_output_config("medium", cli.DEFAULT_JSON_SCHEMA)
    assert config == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": cli.DEFAULT_JSON_SCHEMA},
    }
    assert cli.build_output_config("low", None) == {"effort": "low"}


@pytest.mark.parametrize(
    "argv",
    [["-s", "x", "--system-file", "f", "q"], ["--schema", "s.json", "q"]],
)
def test_conflicting_flags_rejected(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)
