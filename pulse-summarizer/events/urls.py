"""URLs for the events app. They all start with /api/ (see config/urls.py)."""

from django.urls import path

from events import views

urlpatterns = [
    path("summaries/", views.summary_list, name="summary-list"),
    path("summaries/latest/", views.latest_summary, name="summary-latest"),
]
