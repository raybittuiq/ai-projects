"""
Turn small documents into embedding vectors with OpenAI, and save them in a file.

An "embedding" is a list of numbers that describes the meaning of a text.

Every document is sent to OpenAI only ONCE. The result is saved in
output/embeddings.json, and the next run reads it from there for free.

Run it:
    uv run main.py
"""

import json
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv

from documents import DOCUMENTS

# ---------------------------------------------------------------------------
# Settings - change these to experiment
# ---------------------------------------------------------------------------

# Which OpenAI model makes the vectors. It costs about $0.02 per million tokens.
MODEL = "text-embedding-3-small"

# How many numbers each vector has. 1536 is the full size for this model.
DIMENSIONS = 1536

# Safety limit: if there are more new documents than this, we stop and send nothing.
MAX_NEW_DOCUMENTS_PER_RUN = 20

# Give up on the call after this many seconds instead of waiting forever.
TIMEOUT_SECONDS = 30

# How many numbers of each vector to print. The file always has all of them.
NUMBERS_TO_PRINT = 5

# Where the results are saved.
OUTPUT_FILE = Path(__file__).resolve().parent / "output" / "embeddings.json"

# The .env file at the root of ai-projects, shared by all projects. It holds OPENAI_API_KEY.
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


# ---------------------------------------------------------------------------
# The results file
# ---------------------------------------------------------------------------

def load_saved(output_file):
    """Read the embeddings saved by earlier runs. Returns an empty list the first time."""
    if not output_file.exists():
        return []

    # If the file is broken, json.loads raises an error and the program stops.
    # That is on purpose: treating it as empty would send (and pay for) everything again.
    return json.loads(output_file.read_text())


def save(output_file, saved):
    """Write all embeddings to the results file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first, then swap it in. If the program is stopped
    # halfway through writing, the old results file is still fine.
    temporary_file = output_file.with_suffix(".tmp")
    temporary_file.write_text(json.dumps(saved, indent=2))
    temporary_file.replace(output_file)


def find_saved(saved, text):
    """Return the saved embedding for this text, or None if we don't have it yet."""
    for item in saved:
        # Another model or size gives a different vector, so all three must match.
        if item["text"] == text and item["model"] == MODEL and item["dimensions"] == DIMENSIONS:
            return item
    return None


def find_new_documents(documents, saved):
    """Return only the documents that were never sent, each one once."""
    new_documents = []
    for text in documents:
        if find_saved(saved, text) is not None:
            continue  # sent in an earlier run
        if text in new_documents:
            continue  # the same text is in the list twice
        new_documents.append(text)
    return new_documents


# ---------------------------------------------------------------------------
# Talking to OpenAI
# ---------------------------------------------------------------------------

def embed_documents(client, texts):
    """Send all texts in ONE API call and return one result per text."""
    response = client.embeddings.create(
        model=MODEL,
        input=texts,
        dimensions=DIMENSIONS,
    )

    print(f"Tokens used (this is what you pay for): {response.usage.total_tokens}")

    results = []
    for item in response.data:
        results.append({
            # item.index says which of our texts this vector belongs to.
            "text": texts[item.index],
            "model": MODEL,
            "dimensions": DIMENSIONS,
            "vector": item.embedding,
        })
    return results


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def embed_new_documents(client, documents, output_file):
    """Embed the documents we don't have yet, save them, and return everything saved."""
    saved = load_saved(output_file)
    new_documents = find_new_documents(documents, saved)

    if not new_documents:
        print("Nothing new to send - every document is already saved. No API call made.")
        return saved

    if len(new_documents) > MAX_NEW_DOCUMENTS_PER_RUN:
        raise ValueError(
            f"{len(new_documents)} new documents, but the limit is "
            f"{MAX_NEW_DOCUMENTS_PER_RUN} per run. Nothing was sent."
        )

    print(f"Sending {len(new_documents)} new documents to OpenAI in 1 API call...")
    saved.extend(embed_documents(client, new_documents))

    # Save straight away, so we never pay for these documents again.
    save(output_file, saved)
    return saved


def print_embeddings(documents, saved):
    """Show the start of each document's vector."""
    for text in documents:
        item = find_saved(saved, text)
        first_numbers = []
        for number in item["vector"][:NUMBERS_TO_PRINT]:
            first_numbers.append(f"{number:.4f}")

        print(f"\n{text}")
        print(f"  {len(item['vector'])} numbers: [{', '.join(first_numbers)}, ...]")


def main():
    load_dotenv(ENV_FILE)

    try:
        # max_retries=0: the OpenAI library normally repeats a failed call by itself.
        # We turn that off, so one run can never make more than one call.
        client = openai.OpenAI(timeout=TIMEOUT_SECONDS, max_retries=0)
        saved = embed_new_documents(client, DOCUMENTS, OUTPUT_FILE)
    except json.JSONDecodeError:
        print(f"error: {OUTPUT_FILE} is broken. Fix or delete it. Nothing was sent.", file=sys.stderr)
        return 1
    except (openai.OpenAIError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print_embeddings(DOCUMENTS, saved)
    print(f"\nFull vectors are in {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
