"""
manage.py summarize_now - write a summary right away, without waiting for the hourly job.

    uv run python manage.py summarize_now                        # the last 60 minutes
    uv run python manage.py summarize_now --minutes 15
    uv run python manage.py summarize_now --all                  # EVERY event, in chunks
    uv run python manage.py summarize_now --all --dry-run        # show the chunk plan, no LLM calls
    uv run python manage.py summarize_now --all --chunk-size 50

It runs the same code the Celery task uses, just directly in this terminal -
so you don't need Redis or a Celery worker running.
"""

from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from events import chunking
from events.summarizer import build_all_events_plan, summarize_all_events, summarize_events

DEFAULT_MINUTES = 60


class Command(BaseCommand):
    help = "Summarize the last N minutes of events now - or every event with --all."

    def add_arguments(self, parser):
        # default=None so we can tell whether you typed --minutes yourself.
        parser.add_argument("--minutes", type=int, default=None, help=f"minutes back to summarize (default {DEFAULT_MINUTES})")
        parser.add_argument("--all", action="store_true", help="summarize every event, split into chunks")
        parser.add_argument(
            "--chunk-size",
            type=int,
            default=chunking.CHUNK_SIZE,
            help=f"with --all: grouped lines per chunk (default {chunking.CHUNK_SIZE})",
        )
        parser.add_argument("--dry-run", action="store_true", help="with --all: show the plan, call no LLM")

    def handle(self, *args, **options):
        if options["all"]:
            if options["minutes"] is not None:
                raise CommandError("use either --all or --minutes, not both")
            if options["chunk_size"] < 1:
                raise CommandError("--chunk-size must be at least 1")
            if options["dry_run"]:
                self.show_plan(options["chunk_size"])
                return
            summary = summarize_all_events(chunk_size=options["chunk_size"])
            self.show_summary(summary, "No events at all - nothing to summarize.")
            return

        if options["dry_run"]:
            raise CommandError("--dry-run only works together with --all")

        minutes = options["minutes"]
        if minutes is None:
            minutes = DEFAULT_MINUTES
        if minutes < 1:
            raise CommandError("--minutes must be at least 1")

        period_end = timezone.now()
        period_start = period_end - timedelta(minutes=minutes)
        summary = summarize_events(period_start, period_end)
        self.show_summary(summary, f"No events in the last {minutes} minutes - nothing to summarize.")

    def show_summary(self, summary, nothing_message):
        """Print a finished summary, or `nothing_message` if there wasn't one."""
        if summary is None:
            self.stdout.write(nothing_message)
            return

        self.stdout.write(self.style.SUCCESS(f"Summary of {summary.event_count} events ({summary.model}):"))
        self.stdout.write("")
        self.stdout.write(summary.text)
        self.stdout.write("")

        # One chunk = 1 LLM call. Several chunks = one call per chunk + 1 combine call.
        llm_calls = 1
        if summary.chunk_count > 1:
            llm_calls = summary.chunk_count + 1
        self.stdout.write(
            f"Chunks: {summary.chunk_count}  |  LLM calls: {llm_calls}  |  "
            f"Tokens in: {summary.input_tokens}  |  Tokens out: {summary.output_tokens}"
        )

    def show_plan(self, chunk_size):
        """--dry-run: print what WOULD be sent, without calling the LLM."""
        plan = build_all_events_plan(chunk_size=chunk_size)
        if plan is None:
            self.stdout.write("No events at all - nothing to summarize.")
            return

        self.stdout.write(f"Events:           {plan.event_count}")
        self.stdout.write(f"Groups:           {plan.group_count}")
        self.stdout.write(f"Routine (skipped): {plan.routine_event_count} one-off info events")
        self.stdout.write(f"Chunks to send:   {len(plan.chunks)} (chunk size {chunk_size}, max {chunking.MAX_CHUNKS})")
        if plan.chunks_left_out:
            self.stdout.write(f"Chunks left out:  {plan.chunks_left_out} (over the MAX_CHUNKS cap)")

        for chunk_number, groups in enumerate(plan.chunks, start=1):
            self.stdout.write("")
            self.stdout.write(f"--- Chunk {chunk_number}: {len(groups)} groups ---")
            for group in groups:
                self.stdout.write(f"  [{group.level}] {group.source}: {group.message} x{group.count}")

        self.stdout.write("")
        self.stdout.write("Dry run: no LLM calls made, nothing saved.")
