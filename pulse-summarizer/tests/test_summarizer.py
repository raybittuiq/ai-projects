"""
Tests for the summarizer, the task, the API and the commands.

They use SQLite (see config/test_settings.py) and never call the real LLM -
we swap llm.write_summary for a fake that records the prompt it was given.
"""

from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.utils import timezone

from events import llm, summarizer, tasks
from events.models import Event, Summary

# Every test that touches the database needs this mark.
pytestmark = pytest.mark.django_db

UTC = ZoneInfo("UTC")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_event(minutes_after_10, message="Something happened", level="info", source="auth"):
    """Create an event at 10:MM UTC on 2026-11-13."""
    created_at = datetime(2026, 11, 13, 10, 0, tzinfo=UTC) + timedelta(minutes=minutes_after_10)
    return Event.objects.create(source=source, level=level, message=message, created_at=created_at)


WINDOW_START = datetime(2026, 11, 13, 10, 0, tzinfo=UTC)
WINDOW_END = datetime(2026, 11, 13, 11, 0, tzinfo=UTC)


@pytest.fixture
def fake_llm(monkeypatch):
    """
    Replace the real LLM call with a fake one.
    The fake remembers every prompt it got, so tests can look at them.
    """
    prompts = []

    def fake_write_summary(prompt):
        prompts.append(prompt)
        return llm.LLMResult(text="Fake summary.", input_tokens=812, output_tokens=240)

    monkeypatch.setattr(llm, "write_summary", fake_write_summary)
    return prompts


# ---------------------------------------------------------------------------
# Time window
# ---------------------------------------------------------------------------

def test_previous_full_hour():
    now = datetime(2026, 11, 13, 11, 20, 45, tzinfo=UTC)

    start, end = summarizer.previous_full_hour(now)

    assert start == WINDOW_START
    assert end == WINDOW_END


# ---------------------------------------------------------------------------
# Building the prompt
# ---------------------------------------------------------------------------

def test_prompt_lists_events_without_html_escaping():
    event = make_event(5, message="Charge failed for order <4411> & refund queued", level="error", source="payments")

    prompt = summarizer.build_prompt([event], 1, WINDOW_START, WINDOW_END)

    # The event is in the prompt as a timeline line.
    assert "[error] payments: Charge failed for order <4411> & refund queued" in prompt
    # & and < stayed as they are (not &amp; / &lt;).
    assert "&amp;" not in prompt
    assert "Total events in this window: 1" in prompt
    assert "left out" not in prompt


def test_prompt_mentions_events_left_out():
    event = make_event(5)

    prompt = summarizer.build_prompt([event], 10, WINDOW_START, WINDOW_END)

    assert "Total events in this window: 10" in prompt
    assert "9 older ones were left out" in prompt


# ---------------------------------------------------------------------------
# Summarizing
# ---------------------------------------------------------------------------

def test_no_events_means_no_llm_call(fake_llm):
    summary = summarizer.summarize_events(WINDOW_START, WINDOW_END)

    assert summary is None
    assert fake_llm == []  # the LLM was never called
    assert Summary.objects.count() == 0


def test_summary_is_saved(fake_llm):
    make_event(5, message="first")
    make_event(30, message="second")
    make_event(75, message="outside the window")  # 11:15 - after the window ends

    summary = summarizer.summarize_events(WINDOW_START, WINDOW_END)

    assert summary.text == "Fake summary."
    assert summary.event_count == 2
    assert summary.model == llm.MODEL
    assert summary.input_tokens == 812
    assert summary.output_tokens == 240

    # Events go into the prompt oldest first; the one outside the window doesn't.
    prompt = fake_llm[0]
    assert prompt.index("first") < prompt.index("second")
    assert "outside the window" not in prompt


def test_only_the_newest_events_go_in_when_over_the_cap(fake_llm, monkeypatch):
    monkeypatch.setattr(summarizer, "MAX_EVENTS_PER_SUMMARY", 2)
    make_event(1, message="event-at-10:01")
    make_event(2, message="event-at-10:02")
    make_event(3, message="event-at-10:03")

    summary = summarizer.summarize_events(WINDOW_START, WINDOW_END)

    # All 3 are counted, but only the 2 newest are in the prompt.
    assert summary.event_count == 3
    prompt = fake_llm[0]
    assert "event-at-10:01" not in prompt
    assert "event-at-10:02" in prompt
    assert "event-at-10:03" in prompt


def test_same_window_is_not_summarized_twice(fake_llm):
    make_event(5)

    summarizer.summarize_events(WINDOW_START, WINDOW_END)
    second_try = summarizer.summarize_events(WINDOW_START, WINDOW_END)

    assert second_try is None
    assert len(fake_llm) == 1  # only one LLM call
    assert Summary.objects.count() == 1


def test_hourly_task_summarizes_the_previous_hour(fake_llm, monkeypatch):
    make_event(5)
    # Pretend it's 11:00:30 - the task should summarize 10:00 to 11:00.
    monkeypatch.setattr(timezone, "now", lambda: datetime(2026, 11, 13, 11, 0, 30, tzinfo=UTC))

    summary_id = tasks.summarize_last_hour()

    summary = Summary.objects.get(id=summary_id)
    assert summary.period_start == WINDOW_START
    assert summary.period_end == WINDOW_END


# ---------------------------------------------------------------------------
# The LLM call (with a fake OpenAI client)
# ---------------------------------------------------------------------------

def make_fake_openai_client(content=None, refusal=None):
    """A fake client whose chat.completions.create() returns one answer."""
    requests = []

    def fake_create(**request):
        requests.append(request)
        message = SimpleNamespace(content=content, refusal=refusal)
        usage = SimpleNamespace(prompt_tokens=500, completion_tokens=120)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    return client, requests


def test_write_summary_sends_instructions_and_prompt():
    client, requests = make_fake_openai_client(content="  All quiet.  ")

    result = llm.write_summary("the events", client=client)

    assert result.text == "All quiet."  # extra spaces removed
    # Token counts are copied from response.usage.
    assert result.input_tokens == 500
    assert result.output_tokens == 120
    sent = requests[0]
    assert sent["model"] == llm.MODEL
    assert sent["messages"] == [
        {"role": "developer", "content": llm.INSTRUCTIONS},
        {"role": "user", "content": "the events"},
    ]


def test_write_summary_raises_on_refusal():
    client, _ = make_fake_openai_client(refusal="I can't help with that.")

    with pytest.raises(llm.SummaryRefused):
        llm.write_summary("the events", client=client)


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

def make_summary(hour, text="A summary"):
    start = datetime(2026, 11, 13, hour, 0, tzinfo=UTC)
    return Summary.objects.create(
        period_start=start,
        period_end=start + timedelta(hours=1),
        event_count=3,
        text=text,
        model="test-model",
        input_tokens=812,
        output_tokens=240,
    )


def test_latest_summary_404_when_empty(client):
    # `client` here is Django's test browser (from pytest-django), not OpenAI's.
    response = client.get("/api/summaries/latest/")

    assert response.status_code == 404


def test_latest_summary_returns_the_newest(client):
    make_summary(9, text="older")
    make_summary(10, text="newer")

    response = client.get("/api/summaries/latest/")

    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "newer"
    assert data["input_tokens"] == 812
    assert data["output_tokens"] == 240


def test_summary_list_is_newest_first(client):
    make_summary(9, text="older")
    make_summary(10, text="newer")

    response = client.get("/api/summaries/")

    texts = [item["text"] for item in response.json()["summaries"]]
    assert texts == ["newer", "older"]


# ---------------------------------------------------------------------------
# Management commands
# ---------------------------------------------------------------------------

def test_seed_events_creates_events():
    call_command("seed_events", "--limit", "20")

    assert Event.objects.count() == 20


def test_seed_events_dry_run_saves_nothing():
    call_command("seed_events", "--limit", "5", "--dry-run")

    assert Event.objects.count() == 0


def test_seed_events_rejects_too_many():
    with pytest.raises(CommandError):
        call_command("seed_events", "--limit", "5000")


def test_summarize_now_uses_recent_events(fake_llm, capsys):
    Event.objects.create(source="auth", level="info", message="just now", created_at=timezone.now())

    call_command("summarize_now", "--minutes", "10")

    assert Summary.objects.count() == 1
    assert "just now" in fake_llm[0]
    # The token counts are printed under the summary.
    assert "Tokens in: 812  |  Tokens out: 240" in capsys.readouterr().out
