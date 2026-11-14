"""
manage.py summarize_now - write a summary right away, without waiting for the hourly job.

    uv run python manage.py summarize_now               # the last 60 minutes
    uv run python manage.py summarize_now --minutes 15

It runs the same summarize_events() the Celery task uses, just directly in
this terminal - so you don't need Redis or a Celery worker running.
"""

from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from events.summarizer import summarize_events


class Command(BaseCommand):
    help = "Summarize the last N minutes of events now."

    def add_arguments(self, parser):
        parser.add_argument("--minutes", type=int, default=60, help="how many minutes back to summarize")

    def handle(self, *args, **options):
        minutes = options["minutes"]
        if minutes < 1:
            raise CommandError("--minutes must be at least 1")

        period_end = timezone.now()
        period_start = period_end - timedelta(minutes=minutes)

        summary = summarize_events(period_start, period_end)

        if summary is None:
            self.stdout.write(f"No events in the last {minutes} minutes - nothing to summarize.")
            return

        self.stdout.write(self.style.SUCCESS(f"Summary of {summary.event_count} events ({summary.model}):"))
        self.stdout.write("")
        self.stdout.write(summary.text)
        self.stdout.write("")
        self.stdout.write(f"Tokens in: {summary.input_tokens}  |  Tokens out: {summary.output_tokens}")
