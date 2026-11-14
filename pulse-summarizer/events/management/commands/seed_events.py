"""
manage.py seed_events - create fake events so there is something to summarize.

    uv run python manage.py seed_events                 # 50 events in the last 60 minutes
    uv run python manage.py seed_events --limit 200
    uv run python manage.py seed_events --dry-run       # show what would be created, save nothing
"""

import random
from datetime import timedelta

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from events.models import Event

# Never create more than this many events in one run.
MAX_EVENTS = 1000

# Fake events to pick from: (source, level, message).
# A few are related on purpose (a deploy, then slow responses) so the
# summary has something interesting to connect.
FAKE_EVENTS = [
    ("auth", "info", "User logged in"),
    ("auth", "info", "Password reset email sent"),
    ("auth", "warning", "5 failed login attempts for one account"),
    ("payments", "info", "Card charge succeeded"),
    ("payments", "error", "Card charge failed: timeout from bank"),
    ("payments", "warning", "Refund took longer than 10 seconds"),
    ("orders", "info", "Order placed"),
    ("orders", "info", "Order shipped"),
    ("deploys", "info", "api v2.14.0 deployed"),
    ("healthcheck", "warning", "/orders p95 latency 1.8s (normal: 0.4s)"),
    ("healthcheck", "error", "/search returned 500 errors for 2 minutes"),
    ("healthcheck", "info", "All checks passing"),
]


class Command(BaseCommand):
    help = "Create fake events spread over the last N minutes."

    def add_arguments(self, parser):
        parser.add_argument("--limit", type=int, default=50, help=f"how many events to create (max {MAX_EVENTS})")
        parser.add_argument("--minutes", type=int, default=60, help="spread them over the last N minutes")
        parser.add_argument("--dry-run", action="store_true", help="print the events, save nothing")

    def handle(self, *args, **options):
        limit = options["limit"]
        minutes = options["minutes"]

        if limit < 1 or limit > MAX_EVENTS:
            raise CommandError(f"--limit must be between 1 and {MAX_EVENTS}")
        if minutes < 1:
            raise CommandError("--minutes must be at least 1")

        now = timezone.now()

        # Build all the events in memory first (not saved yet).
        events = []
        for _ in range(limit):
            source, level, message = random.choice(FAKE_EVENTS)
            # A random moment within the last `minutes` minutes.
            seconds_ago = random.randint(0, minutes * 60)
            created_at = now - timedelta(seconds=seconds_ago)
            events.append(Event(source=source, level=level, message=message, created_at=created_at))

        if options["dry_run"]:
            for event in sorted(events, key=lambda e: e.created_at):
                self.stdout.write(f"{event.created_at:%H:%M:%S}  {event}")
            self.stdout.write(f"Dry run: would create {len(events)} events.")
            return

        # bulk_create saves them all in one database query instead of one query per event.
        Event.objects.bulk_create(events)
        self.stdout.write(self.style.SUCCESS(f"Created {len(events)} events."))
