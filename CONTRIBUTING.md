# Contributing

How to set up the tool for development, run the tests, and extend it without
breaking what it promises. Read [ARCHITECTURE.md](ARCHITECTURE.md) first for
how the parts fit together.

## Setup

You need Python 3.10 or newer (developed and measured on 3.12), Java 21 or
newer and Node.js.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # pulls in requirements.txt
python -m elkg setup                  # RMLMapper, yarrrml-parser, Graphviz into tools/
```

`requirements.txt` pins exact versions on purpose: the measured figures and
the test suite depend on them (pandas 3 parses out-of-range dates differently,
newer Streamlit resolves AppTest paths differently). Change a pin only
together with a full test run.

Existing installations of the external tools can be named instead of
`setup`: `ELKG_RMLMAPPER_JAR`, `ELKG_YARRRML_PARSER` (path to `bin/parser.js`),
`ELKG_JAVA`, `ELKG_NODE`; more Java memory with `ELKG_JAVA_OPTS=-Xmx4g`.

## Running

```bash
streamlit run app.py                        # interface on http://localhost:8501
python -m elkg run log.xes --out graph.ttl  # whole pipeline on the command line
python -m elkg inspect log.csv              # load and profile only
```

Streamlit started with `--server.fileWatcherType none` (as the start scripts
do) does not reload changed Python files: restart it after editing code.
Changes to `.streamlit/config.toml` take effect on reload.

Put event logs into `data/` (not under version control); the interface lists
everything there.

## Tests

```bash
pytest -q                 # everything (about 6 minutes with the tools)
pytest -q -m "not rml"    # without RMLMapper (seconds)
pytest -q tests/gui       # one area
```

- **Layout.** `tests/preprocessing`, `tests/mapping`, `tests/export` and
  `tests/gui` mirror the packages; `tests/test_cli.py`, `test_launcher.py`,
  `test_environment.py` and `test_language.py` cover the rest.
- **Only synthetic data.** Fixtures in `tests/conftest.py` build small logs;
  no test needs a real log. `make_stress_log()` is the log with the awkward
  cases (special characters, `~`, timestamp ties, gaps, cases `9` and `10`).
- **Marker `rml`.** Every test that starts RMLMapper carries it and is
  skipped when the tools are missing.
- **`mapped(df, doc)`** is a session fixture that caches RMLMapper runs per
  input, because each run starts a JVM. Don't modify the graph it returns.
- **Interface tests** use Streamlit's `AppTest` (fixture `app` in
  `tests/gui/test_app_smoke.py`). They are more reliable than browser
  automation. Buttons are found by their `btn_*` key, widgets by their `w_*`
  key; a `st.html` element is read as `.proto.body`, a Graphviz chart as
  `.proto.spec`.
- **Pinned figures.** Some tests hold exact triple counts
  (`STRESS_LOG_TRIPLES` in `tests/mapping/test_rml.py`). If a change is meant
  to alter the graph, update the number and the derivation in the comment
  next to it; if it is not, a changed count is a bug.

For a change that should not touch the graph, also compare a real run before
and after: the files written by `python -m elkg run <log> --log-csv --ontology`
must be byte-identical.

## Conventions

- **Code, comments and docstrings in English.** A module docstring says what
  the module is for; a function docstring says what it returns and why it
  exists where that is not obvious. Plain prose, reST double backticks for
  code. Comments explain the current code and its reasons; history belongs in
  git.
- **Everything a user reads is English** too: interface, messages, reports,
  command line. Numbers and dates go through `elkg/text.py` (`count`,
  `decimal`, `percent`, `plural`, `date_words`, ...).
  `tests/test_language.py` fails on German in any string constant; the
  role-detection hints (`*_HINTS`) are exempt because they match German
  column names.
- **Errors a user can act on** are raised as `LoaderError`, `SchemaError`,
  `MappingError` or `ExportError` with a complete sentence; the interface and
  the command line show them as they are. Anything else is a bug and shows up
  as one ("Technical details").
- **Cleaning functions return `(df, count)`**, and the pipeline writes one
  `actions_log` line per step that changed something.
- **Decide only what is certain.** Where the data does not prove an answer,
  add a `PreprocessingConfig` option that defaults to `None` (decide if
  possible, otherwise warn), and let the interface ask only in that case.
- **Keep the interface thin.** Logic that does not need Streamlit goes into
  `elkg/gui/logic.py` or `state.py`, where it can be tested with plain dicts.

## Extending the tool

**A preprocessing check.** Add the function to `cleaning.py` (or `schema.py`
for types and roles), returning `(df, count)`. Call it from
`pipeline.preprocess` at the right place in the order, log the action, and add
a warning only for a real doubt. If the user has to answer, add a config
option (default `None`), a finding in `gui/logic.py` and a tab in
`gui/steps/preprocessing.py`; list the widget keys in the section's
`*_ANSWERS` tuple so `_once_per_column` forgets them for the next log. Add the
CLI flag in `cli.py` and its way back in `_preprocessing_tokens`.

**A building block or level.** Add the field to `GraphOptions` (and to the
presets if needed), the mappings to `yarrrml.generate_default_mapping`, any
new derived column to `table.py`, the vocabulary term to `vocab.ttl`, the
drawing to `report.schema_dot`, the check to `report.graph_checks` and the
estimate to `estimate.expected_triples`. Every new switch needs its CLI option
and an entry in `cli.command_tokens`: the command parses its own output back
and returns no command if a setting is lost
(`test_the_command_says_what_was_set_and_parses_back` in `tests/test_cli.py`).

**A command-line option.** Add it in `cli.py`, map it in
`_preprocessing_config` or `_graph_options`, and teach `command_tokens` to
write it back. `test_the_reported_command_writes_the_same_files` checks that
the command in the report reproduces an interface run byte for byte.

**A widget.** Give it a `w_*` key (kept alive by `app.py`) and set its default
with the `_seed*` helpers in `widgets.py`, never with `value=`. Buttons get a
`btn_*` key and use `on_click` callbacks instead of `st.rerun()`. If the value
affects a result, make sure it ends up in that step's fingerprint.

## Known pitfalls

- `pm4py.discover_dfg` adds a column to the `DataFrame` it gets. Pass it a
  copy.
- `st.html` sanitises its input and drops a whole `<style>` block that
  contains tag-like text (a `<` followed by a letter), even inside a CSS
  comment. `test_no_style_block_holds_a_tag_like_text` guards the page style.
- rdflib's `URIRef.startswith` does not accept a tuple; use
  `str.startswith` on `str(uri)`.
- yarrrml-parser reports an unknown prefix but exits with code 0;
  `rml.convert_rules` treats "was not found" as an error.
- RMLMapper encodes `~` as `%7E` in IRIs, Python's `quote` does not. The
  tool's own IRI code follows RMLMapper.
- Streamlit drops a widget's state when it is not drawn; see the keep-alive in
  `app.py` before adding widgets that are only shown sometimes.
- The mappings of a YARRRML document are keys of one dictionary. A new mapping
  whose name a column can also produce (`value_<column>`,
  `<name>_directly_follows`) must take a free name (`yarrrml._value_local`,
  `_free_name`), or one silently replaces the other.
- Every writer replaces an existing file. A new file that a run writes must
  be added to the clash check (`cli._clash_problem` and
  `logic.companion_clash`), or it can replace the loaded log.
