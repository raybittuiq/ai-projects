"""
Database tables.

Each class below becomes one table in Postgres. Django creates the tables
from these classes when you run `manage.py migrate`.
"""

from django.db import models


class Event(models.Model):
    """One thing that happened in the system, e.g. "Card charge failed"."""

    # The allowed values for `level`. The first value is stored in the
    # database, the second is the human-readable label (shown in the admin).
    LEVEL_CHOICES = (
        ("info", "Info"),
        ("warning", "Warning"),
        ("error", "Error"),
    )

    # Which part of the system it came from, e.g. "payments" or "auth".
    source = models.CharField(max_length=50)
    level = models.CharField(max_length=10, choices=LEVEL_CHOICES, default="info")
    # What happened, in words.
    message = models.TextField()
    # When it happened. db_index=True makes "events in the last hour" queries fast.
    created_at = models.DateTimeField(db_index=True)

    def __str__(self):
        return f"[{self.level}] {self.source}: {self.message[:60]}"


class Summary(models.Model):
    """One LLM-written digest of the events in a time window."""

    # The time window this summary covers (start included, end not included).
    period_start = models.DateTimeField()
    period_end = models.DateTimeField()
    # How many events were in the window (some may have been left out of the prompt).
    event_count = models.PositiveIntegerField()
    # The summary text the LLM wrote.
    text = models.TextField()
    # Which LLM wrote it, so we can compare models later.
    model = models.CharField(max_length=100)
    # How many tokens the LLM call used - this is what you're billed for.
    # default=0 fills in summaries that were saved before these fields existed.
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    # How many chunks the events were split into (1 = everything fit in one prompt).
    # `summarize_now --all` can use several; the hourly job always uses 1.
    chunk_count = models.PositiveIntegerField(default=1)
    # When the summary was generated. auto_now_add fills it in automatically.
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        # Newest first by default.
        ordering = ("-period_end",)
        verbose_name_plural = "summaries"
        # Never store two summaries for the exact same window
        # (e.g. if the hourly job accidentally runs twice).
        constraints = (
            models.UniqueConstraint(fields=["period_start", "period_end"], name="one_summary_per_window"),
        )

    def __str__(self):
        return f"Summary {self.period_start:%Y-%m-%d %H:%M} - {self.period_end:%H:%M} ({self.event_count} events)"
