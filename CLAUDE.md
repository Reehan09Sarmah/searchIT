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
- The user does not write code. Every notebook and module must explain WHY in plain language: a markdown cell before each code cell (what and why) and after it (what we found). Keep explanations simple.

## Phase workflow
Every phase (e.g. BM25 index, embeddings, RRF, NER, ranker, reranker) has two steps:
1. LEARN first: before any code, write docs/learn/<phase>.md explaining how it works:
   - the idea in simple words
   - a tiny worked example by hand (e.g. 3 products, 1 query, compute the scores)
   - a simple diagram (ASCII is fine)
   - why we use it here, and its weakness
   - the knobs we will tune and what each one changes
   Stop and wait for the user to say "build" before implementing.
2. BUILD: implement it.

## Code style
- Code files are minimal: short functions, clear names, very few comments.
- All explanation lives in docs/learn/ and notebooks, not in code comments.
- Notebooks still get markdown cells explaining what and why.
