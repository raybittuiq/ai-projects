"""Which URL goes to which view."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    # Django's built-in admin pages - browse events and summaries.
    path("admin/", admin.site.urls),
    # Our API - see events/urls.py.
    path("api/", include("events.urls")),
]
