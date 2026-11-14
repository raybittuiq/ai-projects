"""
The summarizing logic: pick the events, build the prompt, save the summary.

This file knows nothing about Celery - the task in tasks.py and the
`summarize_now` command both call summarize_events() from here.
"""

import logging
from datetime import timedelta

from django.template.loader import render_to_string

from events import llm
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
