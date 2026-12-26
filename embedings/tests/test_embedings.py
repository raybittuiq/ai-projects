"""
Tests for main.py. They use a fake client, so they never call OpenAI or cost money.
Each test saves to tmp_path, a temporary folder that pytest makes for us.
"""

import json
from types import SimpleNamespace

import pytest

import main


def make_fake_client():
    """Build a fake client, plus a list that records the texts of every API call."""
    calls = []

    def fake_create(model, input, dimensions):
        calls.append(list(input))
        data = []
        for index in range(len(input)):
            data.append(SimpleNamespace(index=index, embedding=[float(index), 0.5]))
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=7))

    client = SimpleNamespace(embeddings=SimpleNamespace(create=fake_create))
    return client, calls


# All documents go out in one call, and the results land in the file.
def test_sends_everything_in_one_call_and_saves_it(tmp_path):
    client, calls = make_fake_client()
    output_file = tmp_path / "output" / "embeddings.json"

    main.embed_new_documents(client, ["a", "b"], output_file)

    assert calls == [["a", "b"]]
    saved = json.loads(output_file.read_text())
    assert saved[1]["text"] == "b"
    assert saved[1]["vector"] == [1.0, 0.5]


# Running again with the same documents makes no API call at all.
def test_second_run_sends_nothing(tmp_path):
    client, calls = make_fake_client()
    output_file = tmp_path / "embeddings.json"

    main.embed_new_documents(client, ["a", "b"], output_file)
    main.embed_new_documents(client, ["a", "b"], output_file)

    assert len(calls) == 1


# When one document is added later, only that one is sent.
def test_only_the_new_document_is_sent(tmp_path):
    client, calls = make_fake_client()
    output_file = tmp_path / "embeddings.json"

    main.embed_new_documents(client, ["a"], output_file)
    saved = main.embed_new_documents(client, ["a", "b"], output_file)

    assert calls == [["a"], ["b"]]
    assert len(saved) == 2


# The same text twice in the list is sent once.
def test_duplicate_in_the_list_is_sent_once(tmp_path):
    client, calls = make_fake_client()

    main.embed_new_documents(client, ["a", "a"], tmp_path / "embeddings.json")

    assert calls == [["a"]]


# Too many new documents: stop before calling the API.
def test_too_many_documents_sends_nothing(tmp_path):
    client, calls = make_fake_client()
    documents = []
    for number in range(main.MAX_NEW_DOCUMENTS_PER_RUN + 1):
        documents.append(f"document {number}")

    with pytest.raises(ValueError):
        main.embed_new_documents(client, documents, tmp_path / "embeddings.json")

    assert calls == []


# A broken results file must not make us send everything again.
def test_broken_file_sends_nothing(tmp_path):
    client, calls = make_fake_client()
    output_file = tmp_path / "embeddings.json"
    output_file.write_text("not json")

    with pytest.raises(json.JSONDecodeError):
        main.embed_new_documents(client, ["a"], output_file)

    assert calls == []
