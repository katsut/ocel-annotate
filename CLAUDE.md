# CLAUDE.md — ocel-annotate

Model-assisted interpretation that never mutates the log: the annotation
cascade writes label **attributes** (with per-stage provenance) onto events;
`ocel-aliases` proposes identity merges a human must approve. Concepts in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Build, test, verify

```sh
cargo test
cargo clippy --all-targets -- -D warnings && cargo fmt --check
OCEL_LLM_MODEL=bge-m3 cargo run --release --bin ocel-annotate -- \
  --in <log> --task <task.json> --out <log>
cargo run --release --bin ocel-aliases -- propose --in <log> --type user --out p.json
```

After changing either binary: `cargo install --path .` (the studio and
recipes resolve them from PATH). Live E2E needs Ollama
(`http://localhost:11434/v1`; `ollama pull bge-m3` for embeddings).

## Map

- `src/task.rs` — declarative task: `stages` cascade (rules / embedding /
  chat), `patterns`, `examples`, `minSimilarity`, `writeAttr`
- `src/annotate.rs` — the pass: cache → each stage takes what earlier stages
  left → attributes written through the ocel-etl staging gate; per-stage
  provenance (`rules` / `embedding:<model>` / `llm:<model>`)
- `src/client.rs` — OpenAI-compatible chat + embeddings client behind a
  testable `HttpPost` transport (tests script it; no network)
- `src/aliases.rs` + `src/bin/ocel-aliases.rs` — identity proposals
  (token-key equality, Jaro-Winkler, optional embedding cosine; union-find
  groups; `to_recipe` emits a `mapObjectIds` recipe from approved rows)

## Invariants and traps

- **Unlabeled stays safe**: off-label/unparseable answers leave events
  without the attribute; the remainder is the human's queue. Never coerce.
- **No invented confidence** — labels plus provenance only.
- Cache is content-addressed over the whole cascade config; changing any
  stage invalidates precisely. Cache lives next to the task file (inside
  the workspace it would be listed as a log).
- Rules stage: a text matching two different labels is ambiguous and falls
  through — precision first, full-match patterns (substring gratitude
  matching has burned both regex and LLM labeling).
- `ocel-aliases` never merges: only `approved: true` rows reach the recipe,
  and false-positive proposals are the review working as designed.

## Conventions

Issue → branch → PR → CI green → squash-merge. Unpublished (PATH binaries).
Design docs (ADR 0006) live in the private ocel-workspace.
