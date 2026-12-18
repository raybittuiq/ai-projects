"""
The API endpoints. Each function takes a request and returns a JSON response.
"""

from django.http import JsonResponse

from events.models import Summary

# The most summaries the list endpoint returns - 24 = the last day of hourly summaries.
MAX_SUMMARIES_IN_LIST = 24


def summary_to_dict(summary):
    """Turn a Summary row into a plain dict that can be sent as JSON."""
    return {
        "id": summary.id,
        "period_start": summary.period_start.isoformat(),
        "period_end": summary.period_end.isoformat(),
        "event_count": summary.event_count,
        "text": summary.text,
        "model": summary.model,
        "input_tokens": summary.input_tokens,
        "output_tokens": summary.output_tokens,
        "chunk_count": summary.chunk_count,
        "created_at": summary.created_at.isoformat(),
    }


def latest_summary(request):
    """GET /api/summaries/latest/ - the newest summary."""
    # Summaries are ordered newest-first (see Meta.ordering), so first() is the newest.
    summary = Summary.objects.first()

    if summary is None:
        return JsonResponse({"error": "no summaries yet"}, status=404)

    return JsonResponse(summary_to_dict(summary))


def summary_list(request):
    """GET /api/summaries/ - the most recent summaries, newest first."""
    summaries = Summary.objects.all()[:MAX_SUMMARIES_IN_LIST]

    results = []
    for summary in summaries:
        results.append(summary_to_dict(summary))

    return JsonResponse({"summaries": results})
