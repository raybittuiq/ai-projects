"""
The Celery app.

Celery runs functions ("tasks") in a separate worker process, outside of any
web request. Celery Beat is its clock: it puts a task on the queue on a schedule.
"""

import os

from celery import Celery

# Celery needs Django's settings too (database, API keys, the schedule).
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

app = Celery("pulse_summarizer")

# Read every Django setting that starts with "CELERY_" (e.g. CELERY_BROKER_URL).
app.config_from_object("django.conf:settings", namespace="CELERY")

# Find tasks.py in every installed Django app (here: events/tasks.py).
app.autodiscover_tasks()
