"""Show events and summaries in Django's admin pages (/admin/)."""

from django.contrib import admin

from events.models import Event, Summary


@admin.register(Event)
class EventAdmin(admin.ModelAdmin):
    # Columns shown in the list of events.
    list_display = ("created_at", "level", "source", "message")
    # Filters in the right-hand sidebar.
    list_filter = ("level", "source")
    search_fields = ("message",)


@admin.register(Summary)
class SummaryAdmin(admin.ModelAdmin):
    list_display = ("period_start", "period_end", "event_count", "model", "input_tokens", "output_tokens", "chunk_count", "created_at")
