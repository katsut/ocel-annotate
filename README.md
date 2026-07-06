# ocel-annotate

LLM-assisted annotation for [OCEL 2.0](https://www.ocel-standard.org/) event
logs: classify events and write the label — with provenance — as event
attributes. Annotation never adds, drops, or rewrites events; the
deterministic recipe layer ([ocel-transform](https://github.com/katsut/ocel-transform))
acts on the attributes like on any other.

```sh
# local by default: event text goes to your Ollama, not to a cloud
OCEL_LLM_MODEL=gemma3:12b \
ocel-annotate --in fd.sqlite --task substance.json --out fd.annotated.sqlite
```

A task is declarative data:

```json
{
  "name": "comment-substance",
  "target": { "eventType": "comment", "attr": "body" },
  "labels": ["substantive", "social"],
  "instruction": "'social' means only thanks/acknowledgement/emoji; anything with technical content is 'substantive'.",
  "writeAttr": "substance"
}
```

Classified events get `substance: "social"` and `substanceBy: "llm:gemma3:12b"`;
a recipe step like `{"dropEventsWhere": {"eventType": "comment", "attr":
"substance", "equals": "social"}}` then removes them — same filter mechanics
as any hand-written rule, so swapping rules for a model changes nothing
downstream.

## The cascade

`stages` is an ordered list; each stage classifies only what every earlier
stage left unlabeled, and whatever survives the last stage stays unlabeled —
that remainder is the human's review queue.

```json
"stages": ["rules", "embedding"],
"patterns": { "social": ["(?i)^thanks[!. ]*$"] },
"examples": { "social": ["thanks a lot"], "substantive": ["here is a stack trace"] }
```

- **`"rules"`**: curated regexes per label — exact, local, free. A text
  matching patterns of two different labels is ambiguous and falls through
  to the next stage instead of guessing.
- **`"chat"`** (the default single stage): prompted batches against a chat
  model. Flexible, but every batch costs a full generation — fine for
  thousands of texts, not for bulk runs. Needs `instruction`.
- **`"embedding"`**: nearest labeled example by embedding similarity.
  Provide `examples` (a few prototype texts per label) and an optional
  `minSimilarity` (default 0.7); texts below the threshold stay unlabeled.
  One cheap vector call per batch — hundreds of texts classify in seconds,
  and **correcting a mistake means adding the misclassified text as an
  example of the right label**: the fix is data, not a prompt tweak.
  Any embedding model served by the endpoint works (e.g. `bge-m3` on Ollama
  for multilingual text).

`<writeAttr>By` records which stage decided each event (`rules` /
`embedding:<model>` / `llm:<model>`), and the report counts per stage — you
always see how much the cheap stages actually covered.

## Identity resolution: `ocel-aliases`

A second binary proposes "these object ids probably name the same entity"
groups — and never merges anything itself:

```sh
ocel-aliases propose --in fd.sqlite --type user --out user-aliases.json
# review the file: set "approved": true, adjust "canonical", delete bad groups
ocel-aliases table --in user-aliases.json --out apply-aliases.json
ocel-transform --in fd.sqlite --recipe apply-aliases.json --out fd.merged.sqlite
```

Candidates come from token-normalized id equality (`renovate[bot]` ≡
`bot:renovate`), Jaro-Winkler name similarity, and — with `--embed` and an
embedding model — cosine similarity of the ids. Every group carries its
evidence, the canonical id is pre-filled with the busiest member, and only
human-approved groups reach the `mapObjectIds` recipe. Expect false
positives by design: surfacing `@AlexChalk ~ @alexchandel` for a human to
reject is the review working, not failing.

## Design rules

- **Local first**: the endpoint is OpenAI-compatible and defaults to
  `http://localhost:11434/v1` (Ollama). Pointing `OCEL_LLM_BASE_URL` at a
  cloud provider is an explicit choice; the CLI always prints where text is
  sent.
- **No invented numbers**: no self-reported "confidence" attribute — labels
  only, with the model recorded as provenance.
- **Unlabeled stays safe**: unparseable or off-label answers leave events
  without the attribute (counted in the report), so recipes that drop on an
  explicit label never delete unreviewed events.
- **Content-hash cache**: `sha256(model, task context, text) → label +
  deciding stage` next to the task file; re-runs and incremental syncs only
  pay for new texts, and editing any stage's config invalidates precisely.
- Temperature 0, batched requests, one retry per batch.

Env: `OCEL_LLM_MODEL` (required) · `OCEL_LLM_BASE_URL` (optional) ·
`OCEL_LLM_API_KEY` (optional).

## The ocel family

| Layer | Repo | License |
|---|---|---|
| Core model, I/O, validation | [ocel-rs](https://github.com/katsut/ocel-rs) (crates.io: [`ocel`](https://crates.io/crates/ocel)) | MIT |
| ETL engine (StagingLog → OCEL) | [ocel-etl](https://github.com/katsut/ocel-etl) | MIT |
| Backlog connector | [ocel-etl-backlog](https://github.com/katsut/ocel-etl-backlog) | MIT |
| GitHub connector | [ocel-etl-github](https://github.com/katsut/ocel-etl-github) | MIT |
| CSV importer | [ocel-etl-csv](https://github.com/katsut/ocel-etl-csv) | MIT |
| Log transformation | [ocel-transform](https://github.com/katsut/ocel-transform) (crates.io: [`ocel-transform`](https://crates.io/crates/ocel-transform)) | MIT |
| **LLM annotation (this repo)** | ocel-annotate | MIT |
| Analysis library | [ocel-mine](https://github.com/katsut/ocel-mine) (crates.io: [`ocel-mine`](https://crates.io/crates/ocel-mine)) | MIT |
| Studio — UI + data sources | [ocel-studio](https://github.com/katsut/ocel-studio) | ELv2 |

## License

MIT
