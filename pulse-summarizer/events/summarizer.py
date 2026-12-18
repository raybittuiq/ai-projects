"""
The summarizing logic: pick the events, build the prompt, save the summary.

This file knows nothing about Celery - the task in tasks.py and the
`summarize_now` command both call summarize_events() from here.
"""

import logging
from dataclasses import dataclass
from datetime import timedelta

from django.db.models import Count, Max, Min
from django.template.loader import render_to_string

from events import chunking, llm
from events.models import Event, Summary

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The most events we put into one prompt. A busy hour could have thousands;
# this keeps the prompt (and the bill) small. We keep the most recent ones.
MAX_EVENTS_PER_SUMMARY = 200


def previous_full_hour(now):
    """
    The last complete hour before `now`.

    Example: now = 11:20  ->  10:00 to 11:00
    """
    # replace() cuts off the minutes and seconds: 11:20:45 -> 11:00:00
    end = now.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=1)
    return start, end


def build_prompt(events, event_count, period_start, period_end):
    """Fill the prompt template (templates/events/summary_prompt.txt) with real events."""
    context = {
        "events": events,
        "event_count": event_count,
        "events_left_out": event_count - len(events),
        "period_start": period_start,
        "period_end": period_end,
    }
    return render_to_string("events/summary_prompt.txt", context)


def summarize_events(period_start, period_end):
    """
    Summarize the events between period_start and period_end and save the summary.

    Returns the new Summary, or None if there was nothing to do.
    """
    # 1. Don't summarize the same window twice (e.g. the job ran twice).
    already_done = Summary.objects.filter(period_start=period_start, period_end=period_end).exists()
    if already_done:
        logger.info("Summary already exists for this window, skipping")
        return None

    # 2. Find the events in the window. "gte" = greater than or equal, "lt" = less than.
    events_in_window = Event.objects.filter(created_at__gte=period_start, created_at__lt=period_end)
    event_count = events_in_window.count()

    # 3. No events -> no LLM call, no summary. Saves money.
    if event_count == 0:
        logger.info("No events in this window, skipping")
        return None

    # 4. Take the most recent events (up to the cap), then flip them to
    #    oldest-first so the prompt reads like a timeline.
    newest_first = events_in_window.order_by("-created_at")[:MAX_EVENTS_PER_SUMMARY]
    events = list(newest_first)
    events.reverse()

    # 5. Build the prompt and ask the LLM.
    prompt = build_prompt(events, event_count, period_start, period_end)
    result = llm.write_summary(prompt)

    # 6. Save the summary, with the token counts.
    summary = Summary.objects.create(
        period_start=period_start,
        period_end=period_end,
        event_count=event_count,
        text=result.text,
        model=llm.MODEL,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
    logger.info(
        "Saved summary %s (%s events, %s tokens in, %s tokens out)",
        summary.id,
        event_count,
        result.input_tokens,
        result.output_tokens,
    )
    return summary


# ---------------------------------------------------------------------------
# Summarizing ALL events, in chunks (summarize_now --all)
# ---------------------------------------------------------------------------
#
# Too many events for one prompt, so we do it like production systems:
#   1. group + rank      (no LLM)  - see chunking.py
#   2. split into chunks (no LLM)
#   3. "map":    one LLM call per chunk -> short notes
#   4. "reduce": one LLM call that combines all the notes -> the final summary
# If everything fits in ONE chunk, steps 3 and 4 become a single normal summary call.


@dataclass
class AllEventsPlan:
    """Everything we know before calling the LLM. `--dry-run` just prints this."""

    event_count: int
    period_start: object
    period_end: object
    group_count: int  # groups loaded from the database
    routine_event_count: int  # one-off info events we won't send
    chunks: list  # the chunks we WILL send (each one a list of EventGroup)
    chunks_left_out: int  # chunks beyond MAX_CHUNKS that we won't send


def build_all_events_plan(chunk_size=chunking.CHUNK_SIZE, max_chunks=chunking.MAX_CHUNKS):
    """Group, rank, filter and chunk every event. Returns None if there are no events."""
    all_events = Event.objects.all()

    # One query for the count and the first/last time.
    stats = all_events.aggregate(total=Count("id"), first=Min("created_at"), last=Max("created_at"))
    event_count = stats["total"]
    if event_count == 0:
        return None

    groups = chunking.load_ranked_groups(all_events)
    important, routine_event_count = chunking.pick_important(groups)
    chunks = chunking.split_into_chunks(important, chunk_size)

    # Respect the cost cap: send at most max_chunks. The ranking means the
    # chunks we drop are the least important ones.
    chunks_left_out = 0
    if len(chunks) > max_chunks:
        chunks_left_out = len(chunks) - max_chunks
        chunks = chunks[:max_chunks]

    return AllEventsPlan(
        event_count=event_count,
        period_start=stats["first"],
        period_end=stats["last"],
        group_count=len(groups),
        routine_event_count=routine_event_count,
        chunks=chunks,
        chunks_left_out=chunks_left_out,
    )


def build_groups_prompt(plan, groups, chunk_number):
    """Fill templates/events/groups_prompt.txt with one chunk of groups."""
    context = {
        "period_start": plan.period_start,
        "period_end": plan.period_end,
        "event_count": plan.event_count,
        "routine_event_count": plan.routine_event_count,
        "groups": groups,
        "chunk_number": chunk_number,
        "chunk_total": len(plan.chunks),
    }
    return render_to_string("events/groups_prompt.txt", context)


def build_combine_prompt(plan, chunk_notes):
    """Fill templates/events/combine_prompt.txt with the notes from every chunk."""
    context = {
        "period_start": plan.period_start,
        "period_end": plan.period_end,
        "event_count": plan.event_count,
        "routine_event_count": plan.routine_event_count,
        "chunks_left_out": plan.chunks_left_out,
        "chunk_notes": chunk_notes,
    }
    return render_to_string("events/combine_prompt.txt", context)


def summarize_all_events(chunk_size=chunking.CHUNK_SIZE, max_chunks=chunking.MAX_CHUNKS):
    """
    Summarize every event in the database using chunks.

    Returns the new Summary, or None if there was nothing to do.
    """
    plan = build_all_events_plan(chunk_size, max_chunks)
    if plan is None:
        logger.info("No events at all, skipping")
        return None

    already_done = Summary.objects.filter(period_start=plan.period_start, period_end=plan.period_end).exists()
    if already_done:
        logger.info("Summary already exists for this window, skipping")
        return None

    # We add up the tokens of every LLM call, so the saved numbers are the real total cost.
    total_input_tokens = 0
    total_output_tokens = 0

    if len(plan.chunks) == 1:
        # Everything fits in one chunk: one normal summary call is enough.
        prompt = build_groups_prompt(plan, plan.chunks[0], chunk_number=1)
        result = llm.call_llm(llm.INSTRUCTIONS, prompt)
        final_text = result.text
        total_input_tokens += result.input_tokens
        total_output_tokens += result.output_tokens
    else:
        # Step 3 - "map": short notes for each chunk.
        chunk_notes = []
        for chunk_number, groups in enumerate(plan.chunks, start=1):
            prompt = build_groups_prompt(plan, groups, chunk_number)
            result = llm.call_llm(llm.CHUNK_INSTRUCTIONS, prompt)
            chunk_notes.append(result.text)
            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens
            logger.info("Chunk %s of %s done", chunk_number, len(plan.chunks))

        # Step 4 - "reduce": combine all the notes into one summary.
        prompt = build_combine_prompt(plan, chunk_notes)
        result = llm.call_llm(llm.COMBINE_INSTRUCTIONS, prompt)
        final_text = result.text
        total_input_tokens += result.input_tokens
        total_output_tokens += result.output_tokens

    summary = Summary.objects.create(
        period_start=plan.period_start,
        period_end=plan.period_end,
        event_count=plan.event_count,
        text=final_text,
        model=llm.MODEL,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        chunk_count=len(plan.chunks),
    )
    logger.info("Saved chunked summary %s (%s chunks)", summary.id, len(plan.chunks))
    return summary
