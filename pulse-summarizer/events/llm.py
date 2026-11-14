"""
Talking to the LLM.

Everything provider-specific lives in this one file. To switch from OpenAI
to Claude later, only this file needs to change.
"""

from dataclasses import dataclass

import openai

# ---------------------------------------------------------------------------
# Settings - change these to experiment
# ---------------------------------------------------------------------------

# Which OpenAI model writes the summaries. Cheap and good at short writing.
MODEL = "gpt-6-luna"

# The most tokens (small word-pieces) the model may write, thinking included.
# A summary is a few short paragraphs, so this is plenty.
MAX_TOKENS = 4000

# How hard the model thinks first. Summarizing is easy, so "low" keeps it fast and cheap.
EFFORT = "low"

# Give up on one API call after this many seconds, so a stuck call can't
# block the Celery worker forever. Celery retries the whole job instead.
TIMEOUT_SECONDS = 60

# The instructions - HOW to write the summary. Sent as the "developer" message.
# The events themselves go in the "user" message (see summary_prompt.txt).
INSTRUCTIONS = """You summarize system events for an on-call engineer.

Write a short summary of the events you are given:
- Start with the most important problems (errors first, then warnings).
- Group repeated events together and say how many there were.
- Point out events that might be connected (for example, a deploy followed by errors).
- If nothing notable happened, say so in one sentence.
- Plain text, at most 5 short paragraphs. Do not invent events that are not listed."""

# Used by `summarize_now --all` (see summarizer.summarize_all_events).
# Step "map": each chunk of events gets these instructions. We ask for short
# notes, not a polished summary - another call combines the notes afterwards.
CHUNK_INSTRUCTIONS = """You read one part of a larger list of system events and take notes for an on-call engineer.

The events are grouped: "x37" means the same event happened 37 times.
From this part only, write short bullet-point notes about what matters:
- Every error and warning group, with its count and time range.
- Unusual volume in info events (e.g. thousands of logins).
- Events that might be connected (for example, a deploy followed by errors).
Skip routine events that need no attention. Do not invent events that are not listed.
At most 10 bullet points."""

# Step "reduce": all the chunk notes go into one final call with these instructions.
COMBINE_INSTRUCTIONS = """You combine notes about system events into one summary for an on-call engineer.

The notes were written separately for different parts of the same event list.
Merge them into one short summary:
- Start with the most important problems (errors first, then warnings).
- Merge duplicates that appear in more than one part, and add up their counts.
- Point out events that might be connected.
- Plain text, at most 5 short paragraphs. Only use facts from the notes."""


class SummaryRefused(Exception):
    """The model declined to write the summary."""


@dataclass
class LLMResult:
    """
    What we get back from one LLM call.

    @dataclass writes the boring __init__ for us, so we can do
    LLMResult(text="...", input_tokens=812, output_tokens=240).
    """

    # The summary the model wrote.
    text: str
    # Tokens we SENT: instructions + events. You pay for these.
    input_tokens: int
    # Tokens the model WROTE: the summary plus any hidden thinking. You pay for these too (more per token).
    output_tokens: int


def write_summary(prompt, client=None):
    """Write the hourly summary: the standard INSTRUCTIONS + the events prompt."""
    return call_llm(INSTRUCTIONS, prompt, client=client)


def call_llm(instructions, prompt, client=None):
    """
    Send instructions + prompt to the LLM and return an LLMResult (text + token counts).

    Every LLM call in the project goes through here - only the instructions change.

    `client` is only passed in by the tests (a fake one). Normally we create
    a real OpenAI client, which reads OPENAI_API_KEY from the environment.
    """
    if client is None:
        # max_retries=0: don't retry inside the SDK - the Celery task retries
        # the whole job instead, with a delay in between (see tasks.py).
        client = openai.OpenAI(timeout=TIMEOUT_SECONDS, max_retries=0)

    # No streaming here: nobody is watching the answer appear, it goes straight
    # into the database. So we simply wait for the complete answer.
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "developer", "content": instructions},
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=MAX_TOKENS,
        reasoning_effort=EFFORT,
    )

    # We asked for one answer, so it's choices[0].
    message = response.choices[0].message

    # If the model declines, the reason is in `refusal` instead of `content`.
    if message.refusal:
        raise SummaryRefused(message.refusal)

    # response.usage tells us how many tokens this call used.
    # OpenAI calls them "prompt" (in) and "completion" (out) tokens.
    return LLMResult(
        text=message.content.strip(),
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )
