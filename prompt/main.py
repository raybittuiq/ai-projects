"""
Try a prompt on an OpenAI model.

The prompt lives in a text file, so you can change it without touching the code.

Example:
    uv run main.py "What is a vector database?"
"""

import json
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv

from builder import build_prompt
from multimodal_tester import run_prompt_test
from prompts import PROMPT_PATTERNS
from tests.test_prompt import run_test_suite

# ---------------------------------------------------------------------------
# Settings - change these to experiment
# ---------------------------------------------------------------------------

# The .env file at the root of ai-projects, shared by all projects. It holds OPENAI_API_KEY.
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------


def run_pattern_catalog_demo():
    print("=" * 70)
    print("  PROMPT PATTERN CATALOG")
    print("=" * 70)

    for name, pattern in PROMPT_PATTERNS.items():
        print(f"\n  [{name}] {pattern['name']}")
        print(f"    {pattern['description']}")
        print(f"    Variables: {', '.join(pattern['variables'])}")
        print(f"    Recommended temp: {pattern['temperature']}")


def run_single_prompt_demo():
    print(f"\n{'=' * 70}")
    print("  SINGLE PROMPT BUILD + TEST")
    print("=" * 70)

    prompt = build_prompt("persona", {
        "role": "a senior DevOps engineer at Netflix",
        "experience": "8 years of infrastructure automation",
        "style": "direct and practical",
        "priority": "reliability over speed",
        "task": "Explain why container orchestration matters for microservices.",
    })

    print(f"\n  System message:\n    {prompt['system']}")
    print(f"\n  User message:\n    {prompt['user'][:200]}...")
    print(f"\n  Temperature: {prompt['temperature']}")
    print(f"\n  Pattern metadata: {json.dumps(prompt['metadata'], indent=4)}")

    results = run_prompt_test(prompt)
    for model, result in results.items():
        print(f"\n  [{model}]")
        print(f"    Response: {result['response'][:100]}...")
        print(f"    Tokens: {result['tokens']}")
        print(f"    Latency: {result['api_latency_ms']}ms")


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():

    load_dotenv(ENV_FILE)
    run_pattern_catalog_demo()
    run_single_prompt_demo()
    run_test_suite()
    return 0


if __name__ == "__main__":
    sys.exit(main())