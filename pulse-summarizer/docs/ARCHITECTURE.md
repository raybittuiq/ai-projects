# Pulse Summarizer: architecture

How every part talks to the others, the exact moments data is sent to the model,
and where each of the **three** prompt templates is filled in.

## 1. Who talks to whom

Three things can start work: the Celery Beat clock, you in a terminal, and a browser
hitting the API. Every LLM call goes through one function: `llm.call_llm()`.

```mermaid
flowchart LR
    subgraph start["Starts things"]
        beat["Celery Beat<br/>every hour at :00"]
        you["You, in a terminal<br/>uv run python manage.py ..."]
        browser["Browser / curl<br/>GET /api/summaries/..."]
    end

    redis[("Redis<br/>job queue")]
    worker["Celery worker<br/>tasks.summarize_last_hour"]
    commands["Commands<br/>summarize_now / seed_events"]
    web["Django web<br/>views.py / admin"]

    subgraph core["Summarizer (our code)"]
        summarizer["summarizer.py"]
        chunking["chunking.py"]
        templates["3 prompt templates<br/>summary / groups / combine"]
        llm["llm.py<br/>call_llm()"]
    end

    pg[("Postgres<br/>Event / Summary")]
    openai{{"OpenAI API<br/>gpt-6-luna"}}

    beat -- "puts job" --> redis
    redis -- "picks up" --> worker
    worker -- "summarize_events()" --> summarizer
    you --> commands
    commands -- "summarize_events() /<br/>summarize_all_events()" --> summarizer
    commands -- "seed_events: bulk_create" --> pg
    browser --> web
    web -- "reads Summary" --> pg

    summarizer --> chunking
    summarizer -- "fills" --> templates
    summarizer --> llm
    summarizer -- "reads Event,<br/>writes Summary" --> pg
    chunking -- "GROUP BY query" --> pg
    llm -- "prompt" --> openai
    openai -- "text + tokens" --> llm
```

**The same code runs two ways**
- **Hourly, by itself:** Beat → Redis → worker → `summarize_events()`. This needs Redis and a running worker.
- **Right now, by you:** `summarize_now` calls the same functions directly in your terminal. No Redis, no worker.

**These never talk to the LLM:** the API and admin (they only read `Summary`),
`seed_events` (it only writes fake `Event` rows), and `summarize_now --all --dry-run`.

## 2. Path A: the hourly job (and `summarize_now`)

```mermaid
sequenceDiagram
    autonumber
    participant Beat as Celery Beat
    participant Redis
    participant Worker as Celery worker<br/>tasks.py
    participant S as summarizer.py
    participant DB as Postgres
    participant T as summary_prompt.txt
    participant LLM as llm.call_llm()<br/>OpenAI

    Beat->>Redis: 11:00 - put "summarize_last_hour"
    Redis->>Worker: job
    Worker->>S: summarize_events(10:00, 11:00)
    S->>DB: Summary for 10:00-11:00 already?
    Note over S: yes -> stop (no LLM call)
    S->>DB: events from 10:00 up to (not incl.) 11:00
    Note over S: 0 events -> stop (no LLM call)<br/>else newest 200, oldest first
    S->>T: build_prompt() fills the template
    T-->>S: prompt text
    S->>LLM: developer = INSTRUCTIONS, user = prompt
    LLM-->>S: summary text + input/output tokens
    S->>DB: Summary.objects.create(..., chunk_count=1)
```

- **Retries:** if step 10 fails with a network error, a rate limit or a 5xx, Celery retries the whole task, up to 3 times and waiting longer each time.
- **`summarize_now`:** runs steps 3–12 the same way, in your terminal, with the window set to "the last 60 minutes".

## 3. Path B: `summarize_now --all` (chunked)

Steps 1–3 use **no LLM**. They're what `--dry-run` prints.

```mermaid
flowchart TD
    a["All events"] --> g["1. Group + rank in one SQL query<br/>GROUP BY source, level, message<br/>errors, then warnings, then info"]
    g --> p["2. Drop one-off info events<br/>(counted, not sent)"]
    p --> c["3. Split into chunks of CHUNK_SIZE (100)<br/>at most MAX_CHUNKS (10)"]
    c --> q{"How many chunks?"}

    q -- "1" --> one["groups_prompt.txt<br/>+ INSTRUCTIONS<br/><b>1 LLM call</b>"]

    q -- "N > 1" --> m1["chunk 1: groups_prompt.txt<br/>+ CHUNK_INSTRUCTIONS"]
    q -- "N > 1" --> m2["chunk 2: groups_prompt.txt<br/>+ CHUNK_INSTRUCTIONS"]
    q -- "N > 1" --> m3["chunk N: groups_prompt.txt<br/>+ CHUNK_INSTRUCTIONS"]
    m1 --> n1["notes 1"]
    m2 --> n2["notes 2"]
    m3 --> n3["notes N"]
    n1 & n2 & n3 --> r["Reduce: combine_prompt.txt<br/>+ COMBINE_INSTRUCTIONS<br/><b>1 more LLM call</b>"]

    one --> save[("Summary row<br/>chunk_count, tokens summed over all calls")]
    r --> save
```

The map step makes N calls (one per chunk), and the reduce step makes 1 more, so **N + 1 calls in total**.

## 4. The three prompt templates

All three live in `events/templates/events/`. A template only builds the **user** message (the data).
The **developer** message (how to answer) is always one of the instruction constants in `events/llm.py`.

| Template | Used by | Filled by | Paired with | Holds | Calls per run |
|---|---|---|---|---|---|
| `summary_prompt.txt` | hourly job and `summarize_now` | `summarizer.build_prompt()` | `INSTRUCTIONS` | raw events, one per line, oldest first, up to 200 | 1 |
| `groups_prompt.txt` | `summarize_now --all` | `summarizer.build_groups_prompt()` | `INSTRUCTIONS` (1 chunk) or `CHUNK_INSTRUCTIONS` (several chunks) | one chunk of grouped lines, like `x37` | 1 per chunk |
| `combine_prompt.txt` | `--all` with 2+ chunks only | `summarizer.build_combine_prompt()` | `COMBINE_INSTRUCTIONS` | the notes written for every chunk | 1 (the last call) |

What the model receives from each one (shortened):

```text
# summary_prompt.txt
Time window: 2026-11-14 10:00 to 11:00
Total events in this window: 45

Events (oldest first):
- 10:02 [error] payments: Card charge failed: timeout from bank
- 10:31 [info] deploys: api v2.14.0 deployed
```

```text
# groups_prompt.txt (chunk 1 of 3)
Events from 2026-11-13 09:12 to 2026-11-14 11:58
Total events: 500
This is part 1 of 3 - the events are ranked, so part 1 has the most important ones.

Grouped events ("x37" = happened 37 times), most important first:
- [error] payments: Card charge failed: timeout from bank x37 (11-13 09:20 to 11-14 11:41)
- [error] healthcheck: /search returned 500 errors for 2 minutes x28 (...)
```

```text
# combine_prompt.txt
Events from 2026-11-13 09:12 to 2026-11-14 11:58
Total events: 500

--- Notes for part 1 of 3 ---
- 37 bank timeouts on card charges ...
--- Notes for part 2 of 3 ---
- api v2.14.0 deployed 47 times ...
```

## 5. Every time something is sent to the model

| You run | LLM calls | developer message | user message | Skipped when |
|---|---|---|---|---|
| Hourly task (Celery) | 0 or 1 | `INSTRUCTIONS` | `summary_prompt.txt` | window already summarized, or 0 events |
| `summarize_now` | 0 or 1 | `INSTRUCTIONS` | `summary_prompt.txt` | same, with window = last N minutes |
| `summarize_now --all`, 1 chunk | 1 | `INSTRUCTIONS` | `groups_prompt.txt` | no events, or this first-to-last range already summarized |
| `summarize_now --all`, N chunks | N + 1 | `CHUNK_INSTRUCTIONS` × N, then `COMBINE_INSTRUCTIONS` | `groups_prompt.txt` × N, then `combine_prompt.txt` | same |
| `--all --dry-run`, `seed_events`, API, admin | 0 | — | — | always: they never call the model |

All of them go through `events/llm.py → call_llm(instructions, prompt)`, which sends:

```python
client.chat.completions.create(
    model="gpt-6-luna",
    messages=[
        {"role": "developer", "content": <one of the 3 instruction constants>},
        {"role": "user", "content": <one of the 3 filled templates>},
    ],
    max_completion_tokens=4000,
    reasoning_effort="low",
)  # 60 s timeout, SDK retries off (Celery retries instead)
# reads back: choices[0].message.content, usage.prompt_tokens, usage.completion_tokens
```

Switching to Claude later means changing this one function.

## 6. File map

| File | Role | Talks to |
|---|---|---|
| `config/settings.py` | Postgres, Redis, time zone, the hourly schedule | read by Django and Celery |
| `config/celery.py` | creates the Celery app, finds `tasks.py` | Redis |
| `events/tasks.py` | the hourly task and its retry rules | `summarizer.py` |
| `events/summarizer.py` | picks events, fills templates, saves summaries (paths A and B) | Postgres, `chunking.py`, templates, `llm.py` |
| `events/chunking.py` | group, rank, filter, split (no LLM) | Postgres |
| `events/llm.py` | the 3 instruction constants and `call_llm()` | OpenAI |
| `events/templates/events/*.txt` | the 3 prompt templates (the user message) | filled by `summarizer.py` |
| `events/models.py` | the `Event` and `Summary` tables | Postgres |
| `events/views.py` | `/api/summaries/latest/` and `/api/summaries/` (newest 24) | Postgres (read only) |
| `events/management/commands/` | `summarize_now` and `seed_events` | `summarizer.py`, Postgres |
