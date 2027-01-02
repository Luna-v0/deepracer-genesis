"""Copy this to ``database.py`` beside it, which git ignores, and fill in the real address."""

from __future__ import annotations

# For one computer: a file. For several, with the database and the tunnel of services.py:
# "postgresql+psycopg://campaign:<a long password>@127.0.0.1:5433/campaign" on each of them.
DATABASE = "sqlite:///runs/question_1.sqlite"
