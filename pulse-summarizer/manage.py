#!/usr/bin/env python
"""Django's command-line tool: runserver, migrate, and our own commands."""

import os
import sys


def main():
    # Tell Django where our settings live.
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
