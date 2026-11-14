"""
Celery tasks - functions that run in the background worker.

Celery Beat puts `summarize_last_hour` on the queue every hour
(see CELERY_BEAT_SCHEDULE in config/settings.py), and a worker runs it.
"""

import openai
from celery import shared_task
from django.utils import timezone

from events.summarizer import previous_full_hour, summarize_events

# Errors that are usually temporary - worth trying again a bit later.
# (A wrong API key or a bad request won't fix itself, so those aren't here.)
TEMPORARY_ERRORS = (
    openai.APIConnectionError,  # network problem or timeout
    openai.RateLimitError,  # too many requests right now
    openai.InternalServerError,  # OpenAI had a problem on their side
)


@shared_task(
    # If one of these errors happens, Celery runs the task again...
    autoretry_for=TEMPORARY_ERRORS,
    # ...at most 3 more times...
    max_retries=3,
    # ...waiting longer each time (about 1s, 2s, 4s - with some randomness).
    retry_backoff=True,
)
def summarize_last_hour():
    """Summarize the previous full hour. Returns the new summary's id, or None."""
    period_start, period_end = previous_full_hour(timezone.now())
    summary = summarize_events(period_start, period_end)

    # Celery stores what a task returns, so return something small (an id), not the object.
    if summary is None:
        return None
    return summary.id
