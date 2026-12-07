# llm-story-graph

![CI](https://github.com/membrana2030/llm-story-graph/actions/workflows/ci.yml/badge.svg)

Turns a story into a **knowledge graph that changes over time**. Claude reads the text one passage at a
time and proposes entities and relations. Plain Python code then checks every proposal before it goes
into the graph. The result shows who lives where, who works for whom and who owns what, and in which
passage each fact started and stopped being true.

![Viewer](docs/viewer.png)

*The HTML viewer. Drag the slider to step through the story; hover an edge to see the quote that supports it.
This screenshot shows the hand-labeled example graph.*

## Why it is built this way

LLM extraction fails in quiet ways: an invented fact, a duplicate entity under a new name, a relation
that "ended" without the text saying so. The design rule is **the model proposes, the code decides**:

| Problem | What the code does |
|---|---|
| Hallucinated facts | Every relation must carry a **verbatim quote** from the passage. The quote is matched after normalizing case, accents, curly quotes and whitespace. If there is no quote, there is no fact. |
| Free-form output | **Structured outputs** with a Pydantic schema (`client.beta.messages.parse`), so the response always parses. A **closed set of predicates** (`lives_in`, `works_for`, `owns`, `family_of`, ...) keeps the graph queryable. |
| Duplicate entities | **Entity resolution**: the model gets the known entities and is asked to reuse their ids. The code also merges by alias, and by partial name for characters ("Tobias" → "Tobias Reed") when exactly one candidate fits. |
| Facts that change | Each relation has a **validity interval** `[valid_from, valid_to)` in passage numbers. An end is accepted only for a relation that is currently active, with its own quote. |
| Unchecked output | Rejected proposals are **kept with a reason** (`unknown entity`, `evidence is not a quote`, ...) in `graph.json`. |
| Cost and repeatability | Every response is cached by a hash of the model, effort, prompt and schema. `--replay` rebuilds the graph from the cache without an API key, and that is how CI runs it. |
| Refusals, truncation | `stop_reason` is checked (`refusal`, `max_tokens`). Server-side model fallback is enabled. |

## Evaluation

`examples/lighthouse.txt` is a short original story with a hand-labeled gold file:

- 10 entities and 16 relations;
- 4 of the relations end partway through the story;
- optional facts that are neither required nor penalized.

`--gold` scores the graph on:

- entity and relation precision, recall and F1;
- whether each fact **starts** and **ends** in the right passage;
- relations the model wrongly ended.

The output is `eval.md`.

## Usage

```bash
pip install -e ".[dev]"
ant auth login            # or set ANTHROPIC_API_KEY

storygraph build examples/lighthouse.txt --out out --max-chars 0 \
    --gold examples/lighthouse.gold.json
```

Outputs in `out/`:

| File | Contents |
|---|---|
| `graph.json` | entities, relations with intervals and evidence, rejections, per-passage snapshots |
| `graph.cypher` | idempotent `MERGE` script for Neo4j (`cypher-shell < graph.cypher`) |
| `graph.html` | standalone viewer (vis-network) with a timeline slider |
| `eval.md` | scores against the gold file (with `--gold`) |

Options:

- `--model` (default `claude-opus-5-5`) and `--effort low|medium|high|xhigh|max` choose the model and its effort level.
- `--max-chars` sets the passage size; `0` means one passage per paragraph.
- `--cache DIR` and `--replay` control the response cache.

## Layout

```
storygraph/
  schema.py     Pydantic models: what the model may return
  prompt.py     system prompt + per-passage message (known entities, active relations, passage)
  extract.py    Claude call, structured output, response cache, replay, usage accounting
  graph.py      validation, entity resolution, validity intervals, rejections
  evaluate.py   scoring against gold labels
  export.py     Cypher and HTML exports
  cli.py        storygraph build ...
tests/          20 tests, no network: scripted extractor + fake API client
```

## Tests

```bash
pytest
ruff check .
```

The tests never call the API. A scripted extractor checks the graph logic and the scoring. A perfect
extraction scores F1 1.0, and bad quotes, unknown entities and invalid ends are rejected. A fake client
checks caching, replay, cache misses and refusals.

## License

MIT
