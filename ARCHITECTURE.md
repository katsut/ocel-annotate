# Architecture

How ocel-annotate adds interpretation without touching the record.

## Annotation writes attributes, never events

The pass classifies target texts and writes `<writeAttr>` plus
`<writeAttr>By` onto matching events — nothing is added, dropped, or
rewritten. Acting on labels (e.g. deleting social comments) belongs to the
deterministic recipe layer downstream, which keeps every model-assisted
decision reviewable in the log itself before it has any effect.

## The cascade

`stages` is an ordered list; each stage classifies only what earlier stages
left unlabeled. Curated regex rules catch the high-precision bulk for free,
embedding similarity labels the remainder cheaply (nearest labeled example;
correcting a mistake means adding the text as an example — the fix is data),
chat handles the tail, and whatever survives is the human's review queue.
Provenance is per text: the report and the attributes say which stage
decided every event.

## Local first, honest about cost

The endpoint is OpenAI-compatible and defaults to local Ollama; the CLI
always prints where text is sent. A content-addressed cache
(model + full cascade config + text) makes re-runs and incremental syncs pay
only for new texts. No self-reported confidence numbers — labels and
provenance only.

## Identity resolution is a handoff, not an action

`ocel-aliases propose` surfaces "these ids probably name the same entity"
groups with evidence (token-normalized equality, name similarity, optional
embedding cosine) and `approved: false`. A human edits the file; `table`
turns approved rows into an ocel-transform `mapObjectIds` recipe. The
proposer never merges anything — surfacing a pair for a human to reject is
the mechanism working, not failing.
