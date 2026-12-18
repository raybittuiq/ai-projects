"""
Shrinking and splitting a big pile of events before any LLM sees them.

Used by `summarize_now --all`. No LLM calls in this file - it's plain
database queries and Python, so it is free, fast and predictable.

    50,000 events
      -> group identical events        (SQL GROUP BY)      e.g. 300 groups
      -> rank: errors, warnings, info  (SQL ORDER BY)
      -> drop one-off info events      (Python)            e.g. 180 groups
      -> split into chunks             (Python)            e.g. 2 chunks of 100
"""

from dataclasses import dataclass

from django.db.models import Case, Count, IntegerField, Max, Min, Value, When

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# How many grouped lines go into one chunk (= one LLM call).
# Each line is roughly 20-30 tokens, so 100 lines is about 2,000-3,000 tokens.
CHUNK_SIZE = 100

# The most chunks one run may send to the LLM. This caps the cost of a run:
# at most MAX_CHUNKS calls + 1 combine call. Extra chunks are counted, never silently lost.
MAX_CHUNKS = 10

# The most groups we load from the database. The most important ones come first,
# so if we hit this limit it's the least important info groups that are left out.
MAX_GROUPS = 5000


@dataclass
class EventGroup:
    """Many identical events squashed into one line, e.g. "Card charge failed x37"."""

    source: str
    level: str
    message: str
    # How many events had exactly this source + level + message.
    count: int
    # When the first and the last of them happened.
    first_seen: object
    last_seen: object


def load_ranked_groups(events):
    """
    Group identical events and rank them, most important first.

    `events` is a queryset (e.g. Event.objects.all()). The grouping happens
    inside the database with one query, so we never load 50,000 rows into Python.
    """
    # Turn the level into a number we can sort by: error=0, warning=1, info=2.
    level_rank = Case(
        When(level="error", then=Value(0)),
        When(level="warning", then=Value(1)),
        default=Value(2),
        output_field=IntegerField(),
    )

    rows = (
        events
        # .values(...) + .annotate(...) = SQL "GROUP BY source, level, message"
        .values("source", "level", "message")
        .annotate(
            count=Count("id"),
            first_seen=Min("created_at"),
            last_seen=Max("created_at"),
            level_rank=level_rank,
        )
        # Errors first, then warnings, then info. Inside a level, the most frequent first.
        .order_by("level_rank", "-count")[:MAX_GROUPS]
    )

    groups = []
    for row in rows:
        groups.append(
            EventGroup(
                source=row["source"],
                level=row["level"],
                message=row["message"],
                count=row["count"],
                first_seen=row["first_seen"],
                last_seen=row["last_seen"],
            )
        )
    return groups


def pick_important(groups):
    """
    Keep the groups worth an LLM's attention, drop the routine noise.

    Rules:
    - Every error and warning group is kept.
    - Info groups are kept only if they happened more than once
      (a burst of 9,000 logins is worth mentioning; one "Order placed" isn't).

    Returns (important_groups, routine_event_count).
    """
    important = []
    routine_event_count = 0

    for group in groups:
        is_one_off_info = group.level == "info" and group.count == 1
        if is_one_off_info:
            routine_event_count += group.count
        else:
            important.append(group)

    # If EVERYTHING was routine, there's nothing "important" - keep it all
    # instead, so the summary can still say what happened.
    if not important:
        return groups, 0

    return important, routine_event_count


def split_into_chunks(groups, chunk_size):
    """
    Cut the list into pieces of `chunk_size`.

    Example: 250 groups, chunk_size 100  ->  [100 groups], [100 groups], [50 groups]
    Because the groups are ranked, chunk 1 holds the most important ones.
    """
    chunks = []
    for start in range(0, len(groups), chunk_size):
        chunks.append(groups[start : start + chunk_size])
    return chunks
