"""
Django settings for pulse-summarizer.

Anything secret or machine-specific (passwords, API keys, hosts) is read from
environment variables. The defaults match docker-compose.yml, so local
development works without setting anything except OPENAI_API_KEY.
"""

import os
from pathlib import Path

from celery.schedules import crontab
from dotenv import load_dotenv

# The folder that holds manage.py.
BASE_DIR = Path(__file__).resolve().parent.parent

# Copy the values from the .env file at the root of ai-projects (shared by all
# projects, holds OPENAI_API_KEY) into the environment. This must run before the
# os.environ.get(...) lines below. Values already set in your shell win.
load_dotenv(BASE_DIR.parent / ".env")


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

# Django signs cookies and sessions with this. The default is only for local use.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-not-secret")

# DEBUG shows detailed error pages. Never turn it on in production.
DEBUG = os.environ.get("DJANGO_DEBUG", "true") == "true"

ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    # Our app: events, summaries, the hourly task and the API.
    "events",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        # Look for templates inside each app's "templates" folder
        # (that's where our prompt template lives).
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# ---------------------------------------------------------------------------
# Database - Postgres (started by docker-compose.yml)
# ---------------------------------------------------------------------------

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ.get("POSTGRES_DB", "pulse"),
        "USER": os.environ.get("POSTGRES_USER", "pulse"),
        "PASSWORD": os.environ.get("POSTGRES_PASSWORD", "pulse"),
        "HOST": os.environ.get("POSTGRES_HOST", "localhost"),
        "PORT": os.environ.get("POSTGRES_PORT", "5432"),
    }
}


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

# Store every time in UTC in the database, show it in Indian time.
USE_TZ = True
TIME_ZONE = "Asia/Kolkata"


# ---------------------------------------------------------------------------
# Celery - background jobs
# ---------------------------------------------------------------------------

# The "broker" is the queue between Celery Beat (puts jobs in) and the
# worker (takes jobs out). We use Redis, started by docker-compose.yml.
CELERY_BROKER_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# Run the schedule in the same time zone as Django.
CELERY_TIMEZONE = TIME_ZONE

# The schedule Celery Beat follows.
# crontab(minute=0) means "at minute 0 of every hour" - 10:00, 11:00, 12:00 ...
CELERY_BEAT_SCHEDULE = {
    "summarize-every-hour": {
        "task": "events.tasks.summarize_last_hour",
        "schedule": crontab(minute=0),
    },
}
