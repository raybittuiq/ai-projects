# embedings

Turns 10 small documents into embedding vectors with OpenAI
(`text-embedding-3-small`) and saves them in `output/embeddings.json`.

## Setup

```bash
cd embedings
uv sync
# put OPENAI_API_KEY in the .env file at the root of ai-projects
```

## Usage

```bash
uv run main.py
```

Change the documents in `documents.py`.

## How it avoids extra API calls

- A document that is already in the results file is never sent again.
- The same text twice in the list is sent once.
- One run makes at most one API call: there is no loop around it, and automatic retries are off.
- More than `MAX_NEW_DOCUMENTS_PER_RUN` new documents stops the run before anything is sent.
- A broken results file stops the run instead of sending everything again.

Deleting `output/embeddings.json` or changing `MODEL` or `DIMENSIONS` makes the
next run send the documents again.

## Tests

```bash
uv run pytest
```
