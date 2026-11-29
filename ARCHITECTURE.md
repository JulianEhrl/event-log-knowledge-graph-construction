# Architecture

This file is for developers who want to change the tool. It explains how the
parts fit together, what each module promises the next one, and the few
mechanics that are easy to break. For using the tool, read the
[README](README.md). For setup, tests and conventions, read
[CONTRIBUTING.md](CONTRIBUTING.md).

The tool is everything under `elkg/` plus `app.py`. `tests/` checks it,
`assets/` holds the pictures of the README, `static/` the fonts and the logo of
the interface, `examples/` a small made-up log for trying the tool.

**Where to start reading.** One log follows this path through the code:

1. `elkg/preprocessing/pipeline.py`, `preprocess`: loads and cleans the log.
2. `elkg/mapping/yarrrml.py`, `generate_default_mapping`: writes the YARRRML
   document for the cleaned table and the chosen building blocks.
3. `elkg/mapping/table.py`, `build_table`: adds the columns RML cannot
   compute (position in the case, successors, literal forms).
4. `elkg/mapping/rml.py`, `map_log`: runs yarrrml-parser and RMLMapper block
   by block and reads the result into one graph.
5. `elkg/export/pipeline.py`, `export_graph`: writes the file and the
   companion files.
6. `app.py` and `elkg/gui/state.py`: how the interface drives these steps.
   `elkg/cli.py` does the same without the interface.

Each module starts with a docstring that says what it is for. Each public
function says what it takes and returns.

## 1. Overview

```mermaid
flowchart LR
    F["XES / CSV / ZIP"] --> P["elkg.preprocessing<br/>preprocess()"]
    P -->|PreprocessingResult| G["elkg.mapping<br/>generate_default_mapping()"]
    G -->|YARRRML document| M["elkg.mapping<br/>map_log() or stream_log()"]
    M -->|MappingResult / StreamResult| E["elkg.export<br/>export_graph() / export_streamed()"]
    E --> O[".ttl / .nt / .nt.gz<br/>+ CSV, vocab.ttl, report"]
```

Three modules do the work, in this order. Two front ends drive them:

| Front end | Entry | What it adds |
|---|---|---|
| Interface | `app.py` → `elkg/gui` | a four-step wizard (Load, Preprocess, Map, Export) in Streamlit |
| Command line | `python -m elkg` → `elkg/cli.py` | `setup`, `run`, `inspect`; guesses the column roles, since nobody is there to confirm them |

Both call the same public functions. Nothing the interface shows is computed
in a second way: the figures, the preview and the report all come from the
modules below.

The objects that travel between the steps:

| Object | Made by | Holds |
|---|---|---|
| `PreprocessingResult` | `preprocessing.preprocess` | the cleaned `DataFrame`, quality reports before and after, `actions_log`, `warnings`, `renamed_columns` |
| YARRRML document | `mapping.generate_default_mapping` | a plain `dict`, written with `dump_yarrrml`, read with `load_yarrrml` |
| `MappingResult` | `mapping.map_log` | the `rdflib.Graph`, triple counts, empty cells per column, durations per phase, `actions_log` |
| `StreamResult` | `mapping.stream_log` | the same without the graph: the triples went straight into a file |
| `ExportResult` | `export.export_graph` / `export_streamed` | path, format, triple count, file size, `actions_log` |

### The data model in between

The cleaned log is a `pandas.DataFrame` with the pm4py standard columns
`case:concept:name`, `concept:name`, `time:timestamp` and, if present,
`org:resource`. Every other column is an attribute; a `case:` prefix marks a
case attribute. Code downstream of preprocessing relies on these names
(`schema.CASE_COLUMN`, `ACTIVITY_COLUMN`, `TIMESTAMP_COLUMN`,
`RESOURCE_COLUMN`). Timestamps are always timezone-aware.

## 2. Preprocessing (`elkg/preprocessing`)

Five files, one job each:

| File | Job |
|---|---|
| `loader.py` | read XES (pm4py), CSV (separator and encoding detected), ZIP with one log; keep numbers as the file writes them |
| `schema.py` | column roles (detection and renaming), data types, timestamps, time zones, day and month order |
| `cleaning.py` | empty and missing values, placeholders, duplicates, filters, label variants, sorting |
| `quality.py` | `DataQualityReport`: figures per column and the predicates the warnings use (`is_flat`, `is_sparse`, `resources_outnumber_cases`, ...) |
| `pipeline.py` | `preprocess(source, config)`: runs the steps in order and writes down what happened |

`preprocess` runs, in this order:

1. load (or take a given `DataFrame`), drop rows without any value;
2. strip and de-duplicate column names, apply the role mapping
   (`schema.plan_renames` moves a column that already has a standard name
   aside as `<name> (original)`), check that case, activity and timestamp
   exist;
3. decide the timestamp reading (`_resolve_timestamp_unit`,
   `_resolve_dayfirst`), convert types (`schema.coerce_types`), refuse a
   timestamp column that holds no dates (`_check_timestamp_column`). A
   column that mixes values with and without an offset reads the ones
   without in `assume_tz`, the zone of the others, and warns
   (`schema._to_datetime`). Read as UTC, they would shift against the rest
   and change the order of events;
4. clean: blank values, resource placeholders, events without a mandatory
   value;
5. filter: lifecycle, activity prefixes or a regular expression for the
   activities (`cleaning.filter_activity_pattern`, matched against the name
   with single blanks, since the blank variants are merged only after it);
   merge activity name variants;
6. duplicates, optional variant filter, sort by case and timestamp;
7. profile again and return the result.

Every cleaning function returns `(df, count)`, so the pipeline can say how
many rows each step touched.

**Three channels.** What the pipeline did goes into `actions_log` (plain
sentences). Where it may have read the data wrong but still produced a usable
log, it adds a `warning`. Where it cannot go on, it raises `LoaderError` or
`SchemaError` with a message a user can act on. A clean log produces no
warning; tests keep it that way, otherwise the channel would be worthless.

**What it decides itself.** Only what the data proves. Day before month is
decided when some value has a day above 12; an epoch unit when exactly one unit
puts the values between 1990 and 2100; a separator when it splits every sample
line into the same number of fields. What the data leaves open becomes an
option of `PreprocessingConfig` with the default `None` ("decide, and warn if
undecidable"); the interface asks only for those.

## 3. Mapping (`elkg/mapping`)

The mapping is not interpreted by this tool. The tool writes a standard
YARRRML document, yarrrml-parser turns it into RML, and RMLMapper executes it.
What this module adds is everything RML cannot express and everything
RMLMapper needs help with.

| File | Job |
|---|---|
| `yarrrml.py` | `generate_default_mapping(df, options=...)`: the YARRRML document; `check_document` |
| `options.py` | `GraphOptions` (the building blocks), `LEVELS`, `PRESETS` |
| `table.py` | `build_table`: the CSV that RMLMapper reads, with order and literal forms worked out |
| `rml.py` | `map_log`: table → yarrrml-parser → RMLMapper per block → one `rdflib.Graph` |
| `stream.py` | `stream_log`: the same up to RMLMapper, then sort and merge into one N-Triples file |
| `tools.py` | find and install RMLMapper, yarrrml-parser and Graphviz (WebAssembly) under `tools/` |
| `preview.py` | typical cases, the preview graph of one case, the Turtle lines shown under each choice |
| `estimate.py` | expected triples, upper bounds for memory and disk |
| `vocabulary.py`, `vocab.ttl` | the ELKG vocabulary |
| `provenance.py` | optional PROV-O / Dublin Core description of a run |

### The generated document

One source (`log.csv`, the table below), fixed prefixes (`elkg`, `xsd`,
`rdfs`, `base` for instances, `attr` for attribute literals) and one mapping
per part of the graph: `case`, `event`, `activity`, `resource`, `timestamp`,
`attribute_<column>`, `value_<column>`, and one per chain
(`directly_follows`, `<level>_directly_follows`, `case_follows`). Joins
within a row are templates, never `rr:joinCondition`: RMLMapper runs joins
as nested loops over all rows.

The names of the mappings are keys of one YAML dictionary, so a second
mapping under the same name would silently replace the first. Value mappings
get a free name per column (`_value_local`). A chain whose name is already
taken by a column (`x_directly_follows` beside `x`) takes the next free one
(`_free_name`, `..._2`).

Column names inside `$(...)` are simplified by `table.safe_name`
(`case:concept:name` → `case_concept_name`). This is required, not cosmetic:
yarrrml-parser reads a colon as a prefix and silently produces wrong IRIs.

### Building blocks

`GraphOptions` decides which parts the document contains. Each kind of value
(activity, resource, timestamp, attributes) has a level:

| Level | Meaning |
|---|---|
| `literal` | a literal on the event (`elkg:activityValue`, `elkg:resourceValue`, `elkg:timestampValue`, `attr:<column>`) |
| `node` | one node per distinct value, shared by all events with that value |
| `chain` | as `node`, plus `elkg:directlyFollows` between the values of consecutive events |
| `event` | one node per event |
| `event_chain` | as `event`, plus `elkg:directlyFollows` between those nodes |

Attributes have no `event_chain`, every other kind of value takes all five forms. The booleans
`event_chain`, `case_back_edge`, `case_order` and `chains_across_cases`
switch the trace, `elkg:hasCase`, `elkg:caseFollows` and chains that continue
into the next case. `PRESETS` (`minimal`, `standard`, `full`) are only
starting points; the interface and the command line can change every switch.
A new structure is always a change of the generated document, never of the
executor.

### The table

RML maps one row at a time and knows no "next row". `table.build_table`
therefore adds, as text columns, everything that depends on order, and only
what the document references:

| Column | Content |
|---|---|
| `__seq__` | position of the event in its case (stable sort by timestamp; ties keep the file order) |
| `__next_seq__` | position of the next event of the same case |
| `__next__<col>` | value of `<col>` in the next event of the case **that has one** (gaps are bridged) |
| `__next_case__` | the case that starts next (only on one row per case) |
| `__lex__<col>` | canonical literal form (ISO 8601, `12.5`, `true`), because RMLMapper copies cells verbatim |
| `__seq_of__<col>`, `__case_of__<col>` | position or case only where `<col>` has a value, for nodes per event |
| `__next_seq_of__<col>` | position of the next event with a value in `<col>` |
| `__next_across__<col>`, `__next_seq_across__`, `__next_across_*_of__<col>` | the same, continuing into the case that starts next |

After this step every row is self-contained, which is what lets the mapping
run in blocks. Literal types are decided per column (`literal_datatype`,
`date_text`): all-or-nothing, because RMLMapper drops a triple whose value
does not fit its declared type.

### Running RMLMapper

`map_log` checks the document, builds the table, converts YARRRML to RML once,
then cuts the table into blocks of whole cases (`plan_blocks`, at most
`BLOCK_ADDITIONS` triple attempts each) and starts RMLMapper per block. Three
properties of RMLMapper 8.1.0 shape this code:

- It keeps its whole output in memory (about 2 KB per triple). Without blocks,
  BPI 2012 runs out of memory even with a 6 GB heap. A block that still runs
  out is halved and retried (`RMLMapperMemoryError`, `halve`).
- Without `--strict` it drops invalid IRIs silently, so it always runs strict.
- It writes `xsd:string` literals without their type. `rml._Sink` puts the
  type back while reading.

The main path reads all blocks into one `rdflib.Graph` (set semantics merge
duplicates across blocks). The **file mode** (`stream.stream_log`, CLI
`--stream`) uses the same chain, but turns every block into N-Triples lines
with rdflib's own serialiser function, sorts them, and merges the sorted
blocks with `heapq.merge`, writing each line once. The result is
byte-identical to `sort -u` of the main path's N-Triples export. It needs
memory for one block, not for the graph.

### Preview and estimate

`preview.preview_graph` sends a few rows of one case through the same chain
with the document generated from the whole log; the table's types come from
the whole log too (`types_from=`). With chains across cases, the table gets
the cases the preview cuts short (`cut_cases=`): a chain does not leave such a
case or pass over it, because its next value may be in an event left out;
chains out of cases shown in full keep their edge into the next case. Every
triple of the preview is a triple of the full graph (tested). `estimate.expected_triples` predicts the size from
distinct values per column (within a few per cent on the logs it was measured
on); `estimate_triples` gives an upper bound and the number of blocks.

## 4. Vocabulary

`elkg/mapping/vocab.ttl` is the T-Box: classes (`elkg:Case`, `elkg:Event`,
`elkg:Activity`, `elkg:Resource`, `elkg:Timestamp`, `elkg:AttributeValue`,
`elkg:Attribute`) and properties with labels, comments and, where it makes
sense, domain and range. It is the same for every log and every building
block: both the node form and the literal form of a value are defined, the
options only choose which one is instantiated. Attribute columns are data,
not vocabulary: a column becomes an `elkg:Attribute` instance, its values
`elkg:AttributeValue` nodes linked with `elkg:hasAttributeValue` and
`elkg:attributeType`.

The vocabulary is written next to the graph on request (`export_ontology`),
never into it: `owl:Class` and `rdfs:domain` would become hub nodes with
hundreds of thousands of edges.

## 5. Export (`elkg/export`)

| File | Job |
|---|---|
| `pipeline.py` | `export_graph`, `export_streamed`, `export_log` (companion CSV), `export_report`, `export_ontology`; resolve path and format |
| `targets.py` | the writers; `_write_atomically` writes to `<name>.part` and renames, so an aborted run never destroys the previous file; `_ShortTurtle` writes short IRIs (prefixes such as `case:`, the rest relative to `@base`, each checked to resolve back) |
| `model.py` | `ExportConfig`, `ExportResult`, formats and suffixes |
| `report.py` | the Markdown report, `graph_checks` (graph against the log), and the drawings: `schema_dot` (graph schema), `case_graph_dot` (preview), `forms_dot`, `connections_dot` |

All export errors become `ExportError`. The report can include the
preprocessing (`preprocessing_report`), the check against the log and the
command line that repeats the run.

Every writer replaces an existing file. `targets.clashing_files` therefore
checks, before anything is written, that no two files of a run are the same
file: the log that is read, the graph and each companion file. It compares
resolved paths without regard to case, because macOS and Windows treat
`Log.csv` and `log.csv` as one file. The command line refuses such a run
before preprocessing (`cli._clash_problem`, exit code 1), and step 4 of the
interface shows an error and locks the button (`logic.companion_clash`).

## 6. Interface (`elkg/gui`, `app.py`)

| File | Job |
|---|---|
| `app.py` | draws one run of the page: title, current step, navigation, sidebar |
| `gui/state.py` | the session-state schema and the step logic, pure (works on any `MutableMapping`) |
| `gui/logic.py` | everything without Streamlit: config from widget values, findings, labels, fingerprints, paths |
| `gui/steps/upload.py`, `preprocessing.py`, `mapping.py`, `export.py` | one module per step; `render_*` is the entry, one function per section |
| `gui/steps/widgets.py` | shared widget helpers (`_seed*`, sections, result lines, tables) |
| `gui/steps/chrome.py` | page style (CSS), step bar, sidebar, navigation, scrolling |

Only the files under `steps/` and `app.py` import Streamlit. Logic that can be
tested without a browser belongs in `logic.py` or `state.py`.

### Mechanics to know before changing the interface

- **Session-state keys.** `elkg_*` holds results and caches (schema in
  `state.py`), `w_*` are widget values, `btn_*` are buttons. Streamlit forgets
  the value of a widget that was not drawn in a run, so `app.py` re-assigns
  every `w_*` key on each run to keep it. Buttons must therefore never carry a
  `w_` key. Defaults are set with the `_seed*` helpers in `widgets.py`, not
  with `value=`; `_seed_multi` remembers the options it seeded for, so a
  second log does not inherit the first log's column choice.
- **Steps are derived, not stored.** `state.allowed_steps` unlocks a step
  when the result of the previous one exists. Navigating never changes a
  result.
- **Fingerprints instead of `st.cache_data`.** Large frames and graphs are not
  hashed. Each step stores a fingerprint of its inputs
  (`logic.fingerprint`): preprocessing = source + `repr(config)`, mapping =
  that + the YARRRML document and the output mode, export = that + target and
  the files chosen beside the graph. Same fingerprint: the
  result is current. Different: the page says the settings changed. A new
  run invalidates the steps after it (`invalidate_from`,
  `invalidate_results_from`). Steps 2 and 3 also store the fingerprint of
  their settings each time they are drawn (`elkg_prep_seen_fp`,
  `elkg_map_seen_fp`). `state.stale_steps` compares it with the fingerprint
  of the last run, so steps 3 and 4 can warn that they would work on an old
  result (`widgets.stale_warnings`), and the sidebar says so too.
- **Caches keyed by source and column.** Findings of step 2 (timestamps,
  filters, labels, duplicates) are computed once per log and column and
  stored with that key; the answers of a section are forgotten when its
  finding changes.
- **Background work.** The mapping preview runs in one worker thread; the
  page shows the previous drawing faded until a polling fragment sees the new
  one. The mapping run itself runs in a thread of its own; the page redraws
  the progress bar from its messages and can stop it (`elkg_map_run`). The
  preview drawing is laid out with Graphviz as WebAssembly in the worker and
  shown as an SVG image; redrawing it in the browser took seconds on wide
  logs.
- **The DOM.** `chrome.py` is the only file that depends on Streamlit's
  page structure (`data-testid` selectors in CSS, and three small page
  scripts that only move the scroll position: a new step opens at the top, a
  fresh result and an opened expander come into view). If a Streamlit update
  moves them, only the look and the scrolling change. Functionality uses
  Streamlit elements only.

## 7. Command line and start scripts

`elkg/cli.py` builds the same `PreprocessingConfig` and `GraphOptions` from
arguments (`--variant` plus per-switch overrides). `command_tokens` does the
reverse: it turns the settings of an interface run into the arguments of
`python -m elkg run`, parses them again and gives up rather than print a
command that would do something else. Warnings go to stderr, results to
stdout; exit code 0 for success, 1 for a known error, 2 for wrong arguments.

`start.command` / `start.sh` / `start.bat` only find a suitable Python and
call `elkg/launcher.py` (standard library only, because it runs before any
package is installed). It checks Java 21+ and Node.js, creates `.venv`,
installs `requirements.txt` when its hash changed, runs `setup` when a tool is
missing, and starts Streamlit. `elkg/environment.py` compares the installed
package versions with the pinned ones; the interface and the command line
warn on a mismatch.

## 8. Reference figures

These numbers must reproduce after any change that is not meant to change the
graph (BPI Challenge 2012 XES, preset `full`, default settings):

| Figure | Value |
|---|---:|
| Events / cases | 262,200 / 13,087 |
| Triples | 2,918,958 |
| Trace edges (`directlyFollows` between events) | 249,113 = events − cases |
| Activity directly-follows edges | 125 |
| `caseFollows` | 13,086 = cases − 1 |
| `hasCase` | 262,200 |
| N-Triples export | 446,267,480 bytes |

The same run produces no warning. In the tests, `STRESS_LOG_TRIPLES` in
`tests/mapping/test_rml.py` pins the triple counts of the synthetic stress log
per preset, with the derivation of every difference as a comment.
