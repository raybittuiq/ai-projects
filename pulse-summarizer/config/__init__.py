# Load the Celery app whenever Django starts, so @shared_task functions
# know which Celery app they belong to.
from config.celery import app as celery_app

__all__ = ["celery_app"]
