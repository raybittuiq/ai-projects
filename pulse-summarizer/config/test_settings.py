"""
Settings used only by the tests (see pyproject.toml).

Same as the normal settings, but with SQLite instead of Postgres,
so `uv run pytest` works without Docker running.
"""

# Start from the normal settings, then change only what the tests need.
from config.settings import *

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}
