# searchIT

Product search system (Python 3.11, managed with uv).

## Commands
- `uv sync` — install deps
- `uv run pytest` — run tests
- `uv run ruff check` — lint

## Layout
- `src/searchit/` — package code
- `tests/`, `scripts/`, `notebooks/`, `docs/`, `plans/`
- `data/` — gitignored, never commit

## Rules
- Never write code in src/searchit/eval/ or notebooks/ — the user writes those himself.
