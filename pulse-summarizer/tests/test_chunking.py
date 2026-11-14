"""
Tests for `summarize_now --all`: grouping, ranking, chunking and map-reduce.

Like the other tests: SQLite and a fake LLM, never the real API.
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from events import chunking, llm, summarizer
from events.models import Event, Summary

pytestmark = pytest.mark.django_db

START = datetime(2026, 11, 14, 10, 0, tzinfo=ZoneInfo("UTC"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_events(count, message, level="info", source="auth"):
    """Create `count` identical events, one minute apart."""
    events = []
    for minute in range(count):
        created_at = START + timedelta(minutes=minute)
        events.append(Event(source=source, level=level, message=message, created_at=created_at))
    Event.objects.bulk_create(events)


@pytest.fixture
def fake_llm(monkeypatch):
    """
    Replace llm.call_llm with a fake. It records (instructions, prompt) for every
    call and answers "notes N" so tests can see which call produced what.
    """
    calls = []

    def fake_call_llm(instructions, prompt):
        calls.append((instructions, prompt))
        return llm.LLMResult(text=f"notes {len(calls)}", input_tokens=100, output_tokens=10)

    monkeypatch.setattr(llm, "call_llm", fake_call_llm)
    return calls


# ---------------------------------------------------------------------------
# Step 1 - group and rank (no LLM)
# ---------------------------------------------------------------------------

def test_identical_events_become_one_group():
    add_events(37, "Card charge failed", level="error", source="payments")

    groups = chunking.load_ranked_groups(Event.objects.all())

    assert len(groups) == 1
    assert groups[0].message == "Card charge failed"
    assert groups[0].count == 37
    assert groups[0].first_seen == START
    assert groups[0].last_seen == START + timedelta(minutes=36)


def test_groups_are_ranked_errors_then_warnings_then_info():
    add_events(500, "User logged in", level="info")
    add_events(3, "Slow response", level="warning")
    add_events(1, "Card charge failed", level="error")

    groups = chunking.load_ranked_groups(Event.objects.all())

    # Level beats count: 1 error comes before 500 info events.
    assert [g.level for g in groups] == ["error", "warning", "info"]


def test_one_off_info_events_are_dropped_but_counted():
    add_events(1, "Order placed #1")
    add_events(1, "Order placed #2")
    add_events(900, "User logged in")  # repeated info - kept (unusual volume)
    add_events(1, "Card charge failed", level="error")  # one-off error - kept

    groups = chunking.load_ranked_groups(Event.objects.all())
    important, routine_event_count = chunking.pick_important(groups)

    messages = [g.message for g in important]
    assert messages == ["Card charge failed", "User logged in"]
    assert routine_event_count == 2


def test_all_routine_keeps_everything():
    add_events(1, "Order placed #1")
    add_events(1, "Order placed #2")

    groups = chunking.load_ranked_groups(Event.objects.all())
    important, routine_event_count = chunking.pick_important(groups)

    # Nothing important -> keep it all, so the summary can still say something.
    assert len(important) == 2
    assert routine_event_count == 0


# ---------------------------------------------------------------------------
# Step 2 - split into chunks
# ---------------------------------------------------------------------------

def test_split_into_chunks():
    items = list(range(250))

    chunks = chunking.split_into_chunks(items, 100)

    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
    assert chunks[0][0] == 0  # order is kept: most important stays in chunk 1


def test_plan_caps_the_number_of_chunks():
    # 5 different error groups, 1 per chunk, but only 3 chunks allowed.
    for number in range(5):
        add_events(1, f"Error {number}", level="error")

    plan = summarizer.build_all_events_plan(chunk_size=1, max_chunks=3)

    assert len(plan.chunks) == 3
    assert plan.chunks_left_out == 2


# ---------------------------------------------------------------------------
# Steps 3 + 4 - map and reduce (fake LLM)
# ---------------------------------------------------------------------------

def test_no_events_means_no_llm_call(fake_llm):
    assert summarizer.summarize_all_events() is None
    assert fake_llm == []


def test_one_chunk_is_a_single_normal_summary_call(fake_llm):
    add_events(5, "Card charge failed", level="error", source="payments")

    summary = summarizer.summarize_all_events(chunk_size=100)

    # Everything fit in one chunk -> exactly one call, with the normal instructions.
    assert len(fake_llm) == 1
    instructions, prompt = fake_llm[0]
    assert instructions == llm.INSTRUCTIONS
    assert "[error] payments: Card charge failed x5" in prompt
    assert summary.chunk_count == 1
    assert summary.event_count == 5


def test_several_chunks_use_map_then_reduce(fake_llm):
    add_events(2, "Error A", level="error")
    add_events(2, "Error B", level="error")
    add_events(2, "Warning C", level="warning")

    summary = summarizer.summarize_all_events(chunk_size=1)

    # 3 chunks -> 3 "map" calls + 1 "reduce" call.
    assert len(fake_llm) == 4
    for instructions, _ in fake_llm[:3]:
        assert instructions == llm.CHUNK_INSTRUCTIONS
    reduce_instructions, reduce_prompt = fake_llm[3]
    assert reduce_instructions == llm.COMBINE_INSTRUCTIONS
    # The reduce prompt contains the notes from every chunk.
    assert "notes 1" in reduce_prompt
    assert "notes 2" in reduce_prompt
    assert "notes 3" in reduce_prompt

    # The final text is the reduce call's answer, and tokens add up over all 4 calls.
    assert summary.text == "notes 4"
    assert summary.chunk_count == 3
    assert summary.input_tokens == 400
    assert summary.output_tokens == 40


def test_reduce_prompt_warns_about_chunks_left_out(fake_llm):
    for number in range(3):
        add_events(1, f"Error {number}", level="error")

    summarizer.summarize_all_events(chunk_size=1, max_chunks=2)

    _, reduce_prompt = fake_llm[-1]
    assert "1 lower-priority part(s) were not read" in reduce_prompt


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def test_dry_run_calls_no_llm_and_saves_nothing(fake_llm, capsys):
    add_events(3, "Card charge failed", level="error", source="payments")

    call_command("summarize_now", "--all", "--dry-run")

    assert fake_llm == []
    assert Summary.objects.count() == 0
    output = capsys.readouterr().out
    assert "Chunks to send:   1" in output
    assert "[error] payments: Card charge failed x3" in output


def test_all_command_prints_chunks_and_calls(fake_llm, capsys):
    add_events(2, "Error A", level="error")
    add_events(2, "Error B", level="error")

    call_command("summarize_now", "--all", "--chunk-size", "1")

    output = capsys.readouterr().out
    assert "Chunks: 2  |  LLM calls: 3" in output


@pytest.mark.parametrize(
    "argv",
    [
        ["--all", "--minutes", "30"],  # two different windows at once
        ["--dry-run"],  # dry run only exists for --all
        ["--all", "--chunk-size", "0"],
    ],
)
def test_bad_flag_combinations_are_rejected(argv):
    with pytest.raises(CommandError):
        call_command("summarize_now", *argv)
