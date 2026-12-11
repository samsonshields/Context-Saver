"""Write a small folder of synthetic notes for testing search_notes.

Usage: uv run python bench/make_notes.py samples/notes

Planted answers (the "known correct answer" for benchmarks):
  - "Which database did we choose and why?" -> meeting-2026-10-16.md, section "Database"
  - "Where will staging be hosted?"         -> meeting-2026-11-06.md, section "Hosting"
MongoDB and AWS are also mentioned elsewhere as distractors.
"""

import sys
from pathlib import Path

NOTES = {
    "meeting-2026-10-02.md": """# Kickoff meeting, 2 Oct

## Goals
Ship an MVP of the ordering app by January. Three people: Sam (backend), Priya (frontend), Leo (design).

## Open questions
- Database: we might use MongoDB because Leo has used it before. To be decided next meeting.
- Hosting: no decision yet; AWS credits are available.
""",
    "meeting-2026-10-16.md": """# Planning meeting, 16 Oct

## Database
Decision: we will use PostgreSQL, not MongoDB. Orders, customers and payments are
relational and we need transactions when an order and its payment are written together.
MongoDB was rejected because we would end up re-implementing joins in application code.

## Frontend
Priya will use React with TypeScript. Component library still open.
""",
    "meeting-2026-11-06.md": """# Planning meeting, 6 Nov

## Hosting
Decision: staging goes on Fly.io because deploys take one command and it is cheap.
Production may move to AWS later if we need the credits.

## Authentication
Magic-link email login for the MVP. Passwords and OAuth can come later.
""",
    "reading-list.md": """# Reading list

- Designing Data-Intensive Applications (Kleppmann)
- The Pragmatic Programmer
- Database Internals (Petrov), maybe after DDIA
""",
    "ideas.md": """# Feature ideas

## Reorder button
Let customers repeat a previous order in one tap.

## Delivery tracking
Show the courier on a map. Needs a maps API; check pricing.
""",
    "recipes.txt": """Weeknight pasta
Boil pasta. Fry garlic in olive oil, add chili flakes and lemon zest.
Toss with the pasta, a splash of pasta water and parmesan.
""",
    "interview-prep.md": """# Interview prep

## Context Saver talking points
- Why MCP instead of a custom plugin
- How tool descriptions steer the agent
- Security: path guard, deny list, read-only design
""",
}


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in NOTES.items():
        (folder / name).write_text(text)
    print(f"wrote {len(NOTES)} notes to {folder}")


if __name__ == "__main__":
    main()
