# pulse-summarizer

An hourly, LLM-written digest of what happened in a system.

Every hour a background job reads the latest events from Postgres, asks an LLM to
summarize them in plain English, saves the summary back to Postgres, and a small
web endpoint serves it.

> Project 2 in `ai-projects`. Phase 1 of the "Pulse Event Summarizer" brief.

## The idea

Imagine a system called **Pulse** that records events as they happen:

```
10:02  payments    error    Card charge failed for order #4411 (timeout from bank)
10:05  auth        info     212 logins in the last 5 minutes
10:07  payments    error    Card charge failed for order #4419 (timeout from bank)
10:31  deploys     info     api v2.14.0 deployed
10:44  healthcheck warning  /orders p95 latency 1.8s (normal: 0.4s)
...
```

Nobody reads hundreds of raw events. Instead, once an hour the summarizer writes
something like:

> **10:00–11:00:** 2 card payments failed with bank timeouts (orders #4411, #4419).
> api v2.14.0 was deployed at 10:31, and 13 minutes later /orders latency rose to
> 1.8s - worth checking whether the deploy caused it. Logins were normal.

## How it works

```
                    every hour
  Celery Beat  ───────────────────>  Celery worker
  (scheduler)                         │
                                      │ 1. read the last hour's events      (Postgres)
                                      │ 2. fill a prompt template with them (Django template)
                                      │ 3. ask the LLM for a summary        (OpenAI gpt-6-luna)
                                      │ 4. save it as a Summary row         (Postgres)
                                      ▼
  GET /api/summaries/latest/  ──>  returns the newest summary as JSON
```

## The parts

| Part | What it does |
|---|---|
| **Django** | The web app: database tables (models), migrations, admin page, the endpoint |
| **Postgres** | Stores two tables: `Event` (what happened) and `Summary` (the hourly digest) |
| **Celery** | Runs the summary job in the background, outside of any web request |
| **Celery Beat** | Celery's clock - starts the job every hour |
| **Redis** | The queue Celery Beat drops jobs into and the worker picks them up from |
| **OpenAI (`gpt-6-luna`)** | Writes the summary. Kept in one small function so it can be swapped for Claude later |
| **Docker Compose** | Starts Postgres and Redis on your Mac with one command |

### Database tables

**Event** - one thing that happened
- `source` - which part of the system (e.g. `payments`, `auth`, `deploys`)
- `level` - `info`, `warning` or `error`
- `message` - what happened, in words
- `created_at` - when

**Summary** - one hourly digest
- `period_start`, `period_end` - the hour it covers
- `event_count` - how many events went into it
- `text` - the summary the LLM wrote
- `model` - which LLM wrote it
- `created_at` - when it was generated

### Commands and endpoints

| | |
|---|---|
| `manage.py seed_events --limit 50` | Create fake events so there is something to summarize (`--dry-run` to preview) |
| `manage.py summarize_now` | Run the summary job right away instead of waiting for the hour |
| `GET /api/summaries/latest/` | The newest summary as JSON |
| `GET /api/summaries/` | The most recent summaries (capped list) |
| `/admin/` | Browse events and summaries in Django's admin |

## How to run it

You need Docker Desktop running (for Postgres and Redis) and an OpenAI key.

```bash
cd pulse-summarizer
uv sync                                   # install Django, Celery, OpenAI SDK...
docker compose up -d                      # start Postgres + Redis in the background
# put OPENAI_API_KEY in the .env file at the root of ai-projects (see ../.env.example)

uv run python manage.py migrate           # create the tables in Postgres
uv run python manage.py seed_events       # 50 fake events in the last hour
uv run python manage.py summarize_now     # summarize them right now and print it
```

See it through the API and the admin:

```bash
uv run python manage.py createsuperuser   # once, to log in to /admin/
uv run python manage.py runserver         # http://localhost:8000/api/summaries/latest/
```

Run the real hourly job (in a second terminal):

```bash
# -B also starts Celery Beat inside the worker - fine for local development.
uv run celery -A config worker -B --loglevel=info
```

Beat fires `summarize_last_hour` at the top of every hour (10:00, 11:00, ...).

Tests (no Docker or API key needed - they use SQLite and a fake LLM):

```bash
uv run pytest
```

## Summarizing everything: `summarize_now --all`

Too many events for one prompt? `--all` does what production systems do:

```
all events  ->  1. group identical events + rank (errors, warnings, info)   no LLM, one SQL query
            ->  2. drop one-off info events (counted, not sent)             no LLM
            ->  3. split the grouped lines into chunks of CHUNK_SIZE        no LLM
            ->  4. "map": one LLM call per chunk -> short notes
            ->  5. "reduce": one LLM call combines the notes -> the summary
```

If everything fits in one chunk, steps 4 + 5 are a single normal summary call.
At most `MAX_CHUNKS` chunks are sent per run (cost cap); the most important groups
are always in the first chunks. Settings are at the top of `events/chunking.py`.

```bash
uv run python manage.py summarize_now --all --dry-run                 # see the plan, no LLM calls
uv run python manage.py summarize_now --all --dry-run --chunk-size 5  # see it split into chunks
uv run python manage.py summarize_now --all                           # do it
```

## Architecture

Diagrams of how every part interacts, when data goes to the model, and where each
prompt template is used: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Where things are

| File | What's in it |
|---|---|
| `events/models.py` | The `Event` and `Summary` tables |
| `events/templates/events/summary_prompt.txt` | The prompt template, filled with real events |
| `events/llm.py` | The OpenAI call - the only file to change to switch to Claude |
| `events/summarizer.py` | Pick events → build prompt → call LLM → save summary |
| `events/tasks.py` | The Celery task, with retries for temporary API errors |
| `config/settings.py` | Database, Redis, and the hourly schedule (`CELERY_BEAT_SCHEDULE`) |
| `events/views.py` | The two API endpoints |
| `events/management/commands/` | `seed_events` and `summarize_now` |

## What you'll learn

- **Putting an LLM call inside a real codebase** - database in, LLM in the middle,
  database out - instead of a one-off script.
- **Async LLM jobs with Celery** - why slow LLM calls belong in a background worker,
  how Beat schedules them, and retrying when the API hiccups.
- **Prompt templating with real data** - building the prompt from database rows
  with a Django template, and keeping it small (a cap on how many events go in).

## Rules this project follows

- Hourly windows: each run summarizes the previous full hour.
- No events in the hour → no LLM call, no summary (saves money).
- At most `MAX_EVENTS_PER_SUMMARY` events go into one prompt, so the prompt can't
  grow without limit.
- The LLM call has a timeout and a small, fixed number of retries.
- The OpenAI key comes from `OPENAI_API_KEY` in the root `.env` file - never committed.

## Not in Phase 1

- A real event producer (the Go services in `~/repos/pulse` could write events later).
- Authentication on the endpoint.
- A daily roll-up of the hourly summaries.
