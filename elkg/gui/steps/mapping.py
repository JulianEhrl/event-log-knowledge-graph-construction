"""Step 3: assemble the graph from building blocks, see it, then build it.

The YARRRML is regenerated on every rerun from the base IRI, the selected
columns and the switches. Nobody has to read or write it: what the switches do
is drawn twice instead, as the structure itself (instantly, without RMLMapper)
and on an example case mapped by the same chain as the full run. The YARRRML
stays viewable and downloadable, but not editable. Before the run the step
estimates the triple count and the memory or disk it needs. During the run it
shows a progress line in words with the time left, and a button that stops the
run. Afterwards it shows the figures of the run, a check of the graph against
the log and the missing values per column. The Turtle lines of each choice
are shown under the choice and under the preview.

The user also chooses where the graph goes: into memory (the
default; step 4 then writes Turtle) or straight into an N-Triples file, for
logs whose graph does not fit into memory. In file mode the run is the CLI's
``--stream`` (``export_streamed``) and step 4 only adds the companion files.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import functools
import shutil
import threading
import time
from pathlib import Path

import streamlit as st
from elkg.export import (
    ExportError,
    SchemaCounts,
    case_graph_dot,
    connections_dot,
    export_streamed,
    forms_dot,
    sample_case_turtle,
    schema_dot,
)
from elkg.export.report import CHECKS_NOTE, absent_parts, changed_parts, graph_checks, turtle_html
from elkg.mapping.preview import case_node, forms_example, shown_cases, value_lines
from elkg.mapping import (
    DEFAULT_BASE,
    DEFAULT_OPTIONS,
    DEFAULT_PREVIEW_EVENTS,
    GRAPH_VARIANTS,
    PRESETS,
    GraphOptions,
    MappingError,
    dump_yarrrml,
    estimate_triples,
    map_log,
    preview_graph,
    safe_name,
    tools_available,
    typical_cases,
)
from elkg.mapping.estimate import LogFigures, event_node_additions_per_row, expected_triples, machine_memory
from elkg.mapping.rml import MISSING_VALUES_NOTE
from elkg.mapping.tools import dot_to_svg
from elkg.preprocessing import CASE_COLUMN, RESOURCE_COLUMN, ColumnKind
from elkg.text import about, about_short, listing, memory_size, plural
from .. import logic
from .. import state as state_mod
from ..state import State

from .widgets import (
    FORM_LABELS,
    request_scroll,
    LONG_VALUE_CHARS,
    PRESET_LABELS,
    _MEMORY_HINT,
    _column_option_label,
    _fmt_decimal,
    _fmt_int,
    _seed,
    _seed_multi,
    _seed_select,
    actions,
    drawing_legend,
    stale_warnings,
    RESULT_MARK,
    mark,
    part,
    plain_table,
    result_line,
    section,
    show_unexpected,
)


_PRESET_HELP = (
    "Sets everything below at once. Afterwards each setting can be changed on "
    "its own, and the preset then shows “Custom”.\n\n"
    + "\n".join(f"- **{PRESET_LABELS[name]}**: {text}" for name, text in logic.PRESET_CONTENTS.items())
)

#: The sentence under the title of a part of the step, where the title alone
#: does not say what can be done there.
_COLUMNS_HINT = (
    "The columns besides case, activity, timestamp and resource. Click one to "
    "take it in or leave it out."
)
_PRESET_HINT = (
    "A shortcut for the settings below. One is already set."
)
#: Under a part's title only what the title does not say already, so the two
#: questions of the building blocks carry no sentence that would only repeat
#: them.
_PREVIEW_HINT = (
    "It changes with your settings. Choose another case for a different path "
    "through the process."
)

#: The two questions of the building blocks, each with its explanation:
#: a lead line, a picture, and one paragraph per point.
_FORMS_TITLE = "How each value is stored"
_FORMS_LEAD = "Two events, both done by Ben, in each of the three forms:"
_FORMS_EXPLAINED = (
    "**Literal:** the value is written directly on the event, as text, a number "
    "or a date (here \"Ben\" twice). It is not a node: nothing else points to "
    "it and no edge leaves it, so no directly-follows edge can link it. For "
    "the activity, this means the graph has no process map.",
    "**Per value:** one node for each different value, shared by every event "
    "that has it. Events meet there, and the directly-follows edges between "
    "such nodes add up to a map of the whole log.",
    "**Per event:** every event gets a node of its own holding its value, and "
    "nothing is shared. Also called instance-based. For activity, resource and "
    "timestamp, directly-follows can link these nodes too, from event to event.",
)

_CONNECTIONS_TITLE = "Which edges are made"
_CONNECTIONS_LEAD = "Two cases, each with its trace. The dashed edge between them is the setting “Across cases”:"
_CONNECTIONS_EXPLAINED = (
    "**Trace:** elkg:directlyFollows from each event to the next event of its "
    "case, in the order of time: the sequence of events of one case.",
    "**Directly-follows:** the same edge between values. It links the node of an "
    "event's activity, resource, time or attribute to the node of the next event "
    "in the case. On shared nodes the edges add up: between activities they form "
    "the directly-follows graph (process map) of the whole log. With values "
    "“Per event” it links each event's own node to the one of the next event "
    "instead, and nothing adds up.",
    "**Across cases:** without the setting “Across cases”, the "
    "trace and every directly-follows edge end with the last event of a case. "
    "With it, they go on to the first event of the case that starts next "
    "(violet). Cases overlap in time, so such an edge can point back in time.",
)

_SCHEMA_LEGEND = (
    "**What it shows:** only what the graph will have. What is turned off is "
    "not drawn, and the line below the schema names it.",
    "**Colours:** blue is case and event. Each kind of value has a colour of its "
    "own, shared by its box, its lines, their labels and its controls on the left.",
    "**Boxes:** filled = one node per event (or case), outlined = one node per "
    "value, dashed = a literal on the event.",
    "**Loops:** ↻ is directly-follows, the loop from a box back to itself (on "
    "the event box: the trace). Its dashes move in its direction. Violet means "
    "it also runs into the next case.",
    "**Changes:** what your last change changed fades in.",
)

_PREVIEW_LEGEND = (
    "**Boxes:** solid boxes are nodes. Filled ones belong to one event or case, "
    "outlined ones are shared by every event with that value. Dashed boxes are "
    "literals.",
    "**Frames:** a dashed frame, numbered in the order the cases start, holds a "
    "case's events and what exists once for one of them. The case stands right "
    "above it. Boxes outside the frames are shared. A frame “next case …, first "
    "event” holds the event the trace runs into after the last case shown.",
    "**Rows:** on the left of each row stands the relation by which the events "
    "reach it, in the colour of its edges. “→ elkg:directlyFollows” means the row "
    "has directly-follows edges of its own, the arrows within the row (in the "
    "row of the events: the trace).",
    "**Directly-follows:** the edges end at the last event shown, or, with "
    "traces connected across cases and the whole case shown, the trace goes on "
    "into the next case (violet). The directly-follows edges of activity, "
    "resource, timestamp and attributes cross into the next case in the graph "
    "too, but the preview leaves them out to stay readable.",
)


_MISSING_NOTE = (
    "These events stay in the graph with their case, activity, timestamp and "
    "all other values. Only what the column would add is missing for them."
)


def _missing_line(missing) -> str:
    """One line on the missing values: where, and that no event is lost."""
    columns = listing([f"{name} ({n})" for name, n, _ in missing])
    return f"Missing values in {columns}. The events stay in the graph, only these values are missing."

#: Above this estimate the run is worth a warning rather than just a caption.
_LARGE_GRAPH_TRIPLES = 5_000_000

#: How the phases of a run are called in the UI.
_PHASE_LABELS = {
    "starting": "preparing",
    "table": "table",
    "yarrrml-parser": "yarrrml-parser",
    "RMLMapper": "RMLMapper",
    "reading": "reading",
    "sorting": "sorting",
    "merging": "merging",
}

#: The two answers to "where does the graph go?", as the radio shows them.
_OUTPUT_LABELS = {
    logic.OUTPUT_MEMORY: "Graph in memory",
    logic.OUTPUT_FILE: "Straight into a file",
}
_OUTPUT_CAPTIONS = [
    "The default. The export step then writes Turtle (.ttl). The whole graph "
    "sits in memory meanwhile.",
    "For large logs. The mapping writes the triples straight into an N-Triples "
    "file (.nt), and only one part of the graph is in memory at a time. The "
    "same triples as the default, one line per triple, so about twice the "
    "size of Turtle.",
]

#: What the page says after a run was stopped, and in memory mode where a
#: large log runs better.
_STOPPED_NOTE = "The run was stopped, nothing was kept."
_STOPPED_HINT = (
    "For a large log, “Straight into a file” under “Where the graph goes” "
    "needs far less memory and is a little faster."
)

#: Preview drawings kept per session, so switching back to a combination of
#: blocks shown before does not start RMLMapper again.
_PREVIEW_CACHE_SIZE = 12

#: The event counts the preview offers. The structure repeats with every
#: event, so more of them mostly make the drawing wider.
_PREVIEW_MAX_EVENTS = 10
#: Cases the preview can show side by side, and how many it starts with: one.
#: With two, a node shared between cases shows at once, but the edges to the
#: second case cross the whole drawing and run out of it on the right; the
#: field still offers two and three.
_PREVIEW_MAX_CASES = 3
DEFAULT_PREVIEW_CASES = 1


# Step 3: Mapping
# ---------------------------------------------------------------------------
class _Stopped(Exception):
    """Raised in a run whose page went away, at its next step."""


def _stop_orphaned_run(state: State) -> None:
    """Stop a run whose page was replaced by a click, and remember to say so."""
    run = state.get("elkg_map_run")
    if run is not None:
        run[1].set()
        state["elkg_map_run"] = None
        state["elkg_map_stopped"] = True


def _run_with_progress(state: State, work, mode: str):
    """Run ``work(progress)`` beside the page, with a progress bar and a stop button.

    The bar's text names the phase in words and the time left.

    The mapping reports only between its steps, and an RMLMapper block takes
    seconds to minutes; run in the script itself, the bar would stand still in
    between. Here the run has a thread of its own and the script redraws the
    bar twice a second from what the run reported so far
    (:func:`logic.run_progress`).

    Any click reruns the page, the stop button included. Streamlit starts the
    new page at once and stops this script at its next redraw, in either
    order; so the run stays in ``elkg_map_run`` until it ends on its page, and
    a page that finds it there stops it (:func:`_stop_orphaned_run`). It stops
    at its next step (the RMLMapper block under way still ends). A new run
    waits for a stopped one, so that two never hold a graph at once.
    """
    marks: list[tuple[str, int, int, float]] = []
    outcome: dict = {}
    stop = threading.Event()
    started = time.monotonic()

    def progress(done: int, total: int, label: str) -> None:
        """Pass the run's step messages to the progress bar; honour a stop."""
        if stop.is_set():
            raise _Stopped()
        marks.append((label, done, total, time.monotonic() - started))

    def run() -> None:
        """Run ``work`` on the worker thread and keep its result or its error."""
        try:
            outcome["value"] = work(progress)
        except BaseException as exc:  # noqa: BLE001 - handed to the script below
            outcome["error"] = exc

    holder = st.empty()
    with holder.container():
        bar = st.progress(0.0, text="Preparing the log")
        st.button("Stop the run", key="btn_map_stop", icon=":material/stop_circle:")
    try:
        previous = state.get("elkg_map_worker")
        while previous is not None and previous.is_alive():
            bar.progress(0.0, text="Waiting for the stopped run to end its last part")
            previous.join(0.5)
        worker = threading.Thread(target=run, name="elkg-mapping", daemon=True)
        state["elkg_map_worker"] = worker
        state["elkg_map_run"] = (worker, stop)
        state["elkg_map_stopped"] = False
        started = time.monotonic()
        shown = 0.0
        worker.start()
        while worker.is_alive():
            worker.join(0.5)
            fraction, text = logic.run_progress(list(marks), time.monotonic() - started, mode)
            shown = max(shown, fraction)
            bar.progress(shown, text=text)
        state["elkg_map_run"] = None
    finally:
        stop.set()
        holder.empty()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


# ---------------------------------------------------------------------------
# Where the graph goes: in memory, or straight into a file
# ---------------------------------------------------------------------------
def _seed_stream_path(state: State) -> None:
    """Default the file of file mode to the loaded log, once per log (as in the export step)."""
    seeded_for = "w_map_file_path__seeded_for"
    token = state["elkg_upload_token"]
    if state.get(seeded_for) != token:
        state["w_map_file_path"] = logic.default_stream_path(state["elkg_source_name"])
        state[seeded_for] = token


def _output_block(state: State) -> tuple[str, str]:
    """Where the graph goes. Returns the mode and, in file mode, the file to write.

    Always on the page, not in an expander: the choice decides whether a large
    log fits at all. Memory stays the default; nothing switches by itself.
    """
    _seed("w_map_output", logic.OUTPUT_MEMORY)
    mode = st.radio(
        "Where should the graph go?",
        list(_OUTPUT_LABELS),
        format_func=_OUTPUT_LABELS.get,
        captions=_OUTPUT_CAPTIONS,
        key="w_map_output",
        label_visibility="collapsed",
    )
    if mode != logic.OUTPUT_FILE:
        return mode, ""
    _seed_stream_path(state)
    path_text = st.text_input(
        "File path (.nt)",
        key="w_map_file_path",
        help=(
            "A path that starts with neither / nor ~ lies in the tool's folder, "
            "~/Downloads/… in your Downloads folder. Missing folders are created, "
            "an existing file is replaced."
        ),
    )
    compress = st.checkbox(
        "Compress with gzip (.nt.gz)",
        key="w_map_gzip",
        help=(
            "The file is compressed while it is written, to about a twentieth "
            "(BPI 2012: 18.7 instead of 446.3 MB). Many RDF tools read .nt.gz "
            "directly. Otherwise unpack it first (gunzip)."
        ),
    )
    problem = logic.stream_path_problem(path_text)
    if problem:
        st.error(problem)
        return mode, ""
    target = logic.stream_target(path_text, compress)
    st.caption(f"Will be written to `{logic.written_to(target)}`")
    return mode, target


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def _base_input() -> str:
    """The instance base IRI. Only affects instance IRIs, never the vocabulary."""
    _seed("w_map_base", DEFAULT_BASE)
    return st.text_input(
        "Base IRI for instances",
        key="w_map_base",
        help="Must end in / or #. Only affects the instance IRIs. The ELKG vocabulary stays fixed.",
    )


#: Tooltip of the short IRIs.
SHORT_IRIS_HELP = (
    "Writes case:1001 instead of the full IRI under the base, and events and "
    "attribute values relative to it (@base). Any RDF tool reads the same graph "
    "with full IRIs, so nothing changes for an analysis; only the file gets smaller "
    "and easier to read (BPI 2012, Full: 155 MB instead of 222 MB). Takes effect "
    "when the graph is exported in step 4."
)


def _short_iris_input() -> None:
    """Draw the checkbox for short IRIs in the Turtle file.

    It is not part of the mapping: the graph stays the same, so changing it
    never asks for another run. A file written straight from the mapping is
    N-Triples, which has full IRIs only, so the checkbox is locked there.
    """
    _seed("w_map_short_iris", False)
    to_file = st.session_state.get("w_map_output") == logic.OUTPUT_FILE
    st.checkbox(
        "Short IRIs in the Turtle file (prefixes and @base)",
        key="w_map_short_iris",
        disabled=to_file,
        help=SHORT_IRIS_HELP,
    )
    if to_file:
        st.caption(
            "Only for Turtle. Written straight into a file, the graph is N-Triples, "
            "which writes every IRI in full."
        )


#: Why a column adds little to the graph, by its kind, in the order the
#: second group lists them. Every other column is an ordinary one.
_LITTLE_KINDS = {
    ColumnKind.CONSTANT: "constant",
    ColumnKind.NEAR_UNIQUE: "unique",
    ColumnKind.EMPTY: "empty",
}


def _attribute_selection(prep, df) -> tuple[list[str], list[str]]:
    """Draw the attribute column choice and return the columns that go in.

    Every column of the log stays in view as a button that is on or off. The
    ordinary columns come first, without a heading; those that add little
    follow in one group, each with its reason.

    Returns the included columns and the full option list, so the caller can
    derive the excluded ones. ``w_map_attrs`` holds the choice; each group's
    buttons only show and change their part of it, so a column left out by
    mistake is one click away from coming back.
    """
    options = [str(c) for c in df.columns if str(c) not in set(logic.ROLE_COLUMNS)]
    cardinality = prep.report_after.column_cardinality
    lengths = prep.report_after.column_max_length
    kinds = prep.report_after.column_kinds()
    reasons = {c: _LITTLE_KINDS.get(kinds.get(c), "values") for c in options}
    ordinary = [c for c in options if reasons[c] == "values"]
    order = list(_LITTLE_KINDS.values())
    little = sorted(
        (c for c in options if reasons[c] != "values"), key=lambda c: order.index(reasons[c])
    )
    _seed_multi("w_map_attrs", options, [c for c in options if reasons[c] != "empty"])
    included = [c for c in options if c in set(st.session_state["w_map_attrs"])]

    if not options:
        st.caption("The log has no further columns.")
        return [], []

    def label(column: str) -> str:
        """The option label of a column: its name and what it adds."""
        return _column_option_label(column, reasons[column], cardinality, lengths)

    if ordinary:
        with st.container(key="attrs-values"):
            _column_buttons("values", ordinary, included, options, label)
    if little:
        with st.container(key="attrs-little"):
            st.markdown(
                f"**Add little to the graph** ({len(little)})  \n"
                "They cost triples but say nothing about the process."
            )
            _column_buttons("little", little, included, options, label)
            chosen = [c for c in little if c in included]
            n = len(little)
            if chosen:
                text, icon = (f"Leave all {n} out" if n > 1 else "Leave it out"), ":material/remove_done:"
            else:
                text, icon = (f"Take all {n} in" if n > 1 else "Take it in"), ":material/done_all:"
            st.button(
                text, key="btn_attrs_little", type="tertiary", icon=icon,
                on_click=_set_columns, args=(little, not chosen, options),
            )
    verb = "goes" if len(included) == 1 else "go"
    st.caption(f"{_fmt_int(len(included))} of {plural(len(options), 'column')} {verb} into the graph.")
    long_columns = [c for c in included if lengths.get(c, 0) >= LONG_VALUE_CHARS]
    if long_columns:
        st.caption(
            "Long values in "
            + ", ".join(f"**{logic.markdown_escape(c)}**" for c in long_columns)
            + ": each value becomes an IRI this long, which makes the file large."
        )
    return included, options


def _column_buttons(key, columns, included, options, label) -> None:
    """A group's columns as buttons, on for those that go into the graph."""
    pick = f"pick_attrs_{key}"
    st.session_state[pick] = [c for c in columns if c in included]
    st.pills(
        "Attribute columns",
        columns,
        selection_mode="multi",
        key=pick,
        format_func=label,
        label_visibility="collapsed",
        on_change=_take_pick,
        args=(pick, columns, options),
    )


def _take_pick(pick: str, columns: list[str], options: list[str]) -> None:
    """Pills callback: the group's buttons decide for its columns, the rest of
    the choice stays."""
    _set_selection(options, columns, set(st.session_state.get(pick) or []))


def _set_columns(columns: list[str], take: bool, options: list[str]) -> None:
    """Button callback: take every column of a group in, or leave all out."""
    _set_selection(options, columns, set(columns) if take else set())


def _set_selection(options: list[str], columns: list[str], chosen: set) -> None:
    """Write ``w_map_attrs`` for one group of columns.

    Each of ``columns`` is in if it is in ``chosen``. Every other column keeps
    its state.
    """
    current = set(st.session_state.get("w_map_attrs") or [])
    group = set(columns)
    st.session_state["w_map_attrs"] = [
        c for c in options if (c in chosen if c in group else c in current)
    ]


def _apply_preset() -> None:
    """Preset radio callback: write the preset's values into the switches.

    Runs before the script reruns, so the switch widgets are not instantiated
    yet and their keys may be written. "Custom" changes nothing.
    """
    name = st.session_state.get("w_map_preset")
    if name in PRESETS:
        st.session_state.update(logic.widget_values(PRESETS[name]))


def _building_blocks(
    prep, included: list[str], base: str, excluded: list[str], counts: SchemaCounts
) -> GraphOptions:
    """Draw the settings that assemble the graph and return them as :class:`GraphOptions`.

    They form three parts of the step, with the structure drawn beside them.

    First the presets, then how each kind of value is stored (literal, one node
    per value, one node per event), then which connections are made (the
    chains, the back edge, the order of the cases). The last two have a small
    picture each; the graph schema on the right shows what the switches produce
    on this log.

    The preset radio never holds a state of its own: before it is drawn, it
    is set to whichever preset the switches currently equal, so flipping one
    switch shows "Custom" without a callback on every switch.
    """
    for key, field in logic.MAP_SWITCH_KEYS.items():
        _seed(key, getattr(DEFAULT_OPTIONS, field))
    for field, (form_key, chain_key) in logic.MAP_FORM_KEYS.items():
        form, chain = logic.form_and_chain(getattr(DEFAULT_OPTIONS, field))
        _seed_select(form_key, list(logic.FORMS), form)
        _seed(chain_key, chain)
    st.session_state["w_map_preset"] = logic.preset_for_widgets(st.session_state)

    sizes = _preset_sizes(prep.df, base, excluded)
    with part("preset", "How detailed the graph is", _PRESET_HINT):
        st.radio(
            _preset_label(sizes.values()),
            [*GRAPH_VARIANTS, logic.CUSTOM_PRESET],
            key="w_map_preset",
            format_func=lambda name: (
                f"{PRESET_LABELS[name]} ({about_short(sizes[name])})" if name in sizes else PRESET_LABELS[name]
            ),
            horizontal=True,
            on_change=_apply_preset,
            help=_PRESET_HELP,
        )
        with st.container(key="preset-note"):
            st.markdown(logic.preset_note(st.session_state["w_map_preset"], sizes))
    # The schema gets two thirds: it shrinks to its column, and its text only
    # reads at about 11 px from this width on (at 2/5 it would be smaller).
    switches, drawing = st.container(key="blocks").columns([1, 2])
    with switches:
        with part("values", _FORMS_TITLE):
            example = _forms_example()
            _explanation(
                "forms", "What Literal, Per value and Per event mean", _FORMS_LEAD, forms_dot(),
                tuple(zip(_FORMS_EXPLAINED, (example["literal"], example["node"], example["event"]))),
            )
            case, lines = _value_lines(prep.df, base, excluded, logic.options_from_widgets(st.session_state))
            note = f"The first event of case {case}, the preview's. IRIs relative to {base}"
            _form_switches(counts, included, lines, base, note)
        with part("edges", _CONNECTIONS_TITLE):
            _explanation(
                "connections", "What traces, directly-follows and case order mean", _CONNECTIONS_LEAD,
                connections_dot(bool(st.session_state.get("w_map_across_cases"))),
                tuple((point, None) for point in _CONNECTIONS_EXPLAINED),
            )
            _connection_switches(counts, included)
    options = logic.options_from_widgets(st.session_state)
    before, flash = _remember_options(options)
    changed = changed_parts(before, options) if before is not None else frozenset()
    with drawing, st.container(key="blueprint"):
        mark("Graph schema: shows every change at once")
        st.graphviz_chart(schema_dot(options, counts, changed, flash), width="stretch")
        drawing_legend(logic.schema_legend(options, counts))
        absent = absent_parts(options, counts)
        if absent:
            st.caption("Not in this graph: " + ", ".join(absent) + ".")
        _explanation("schema", "How to read the graph schema", points=tuple((p, None) for p in _SCHEMA_LEGEND))
    return options


def _remember_options(options: GraphOptions) -> tuple[Optional[GraphOptions], int]:
    """The options before the last change, for the same preprocessing result,
    and how many changes there were.

    Kept as (prep_fp, before, after, changes): a change makes after the new
    before and counts one up (the graph schema alternates its highlight by
    it); a new log starts over.
    """
    state = st.session_state
    fp = state.get("elkg_prep_fp")
    memo = state.get("elkg_blueprint_options")
    if memo is None or memo[0] != fp:
        memo = (fp, None, options, 0)
    elif memo[2] != options:
        memo = (fp, memo[2], options, memo[3] + 1)
    state["elkg_blueprint_options"] = memo
    return memo[1], memo[3]


def _explanation(
    name: str,
    title: str,
    lead: Optional[str] = None,
    picture: Optional[str] = None,
    points: tuple[tuple[str, Optional[list[str]]], ...] = (),
) -> None:
    """Draw an explanation that is folded away but marked so it is not overlooked.

    The CSS on the key ``explain-<name>`` sets it apart. It holds a lead line
    and a picture where there are some, then each point in a paragraph of its
    own, with the Turtle it stands for where there is some.
    """
    with st.container(key=f"explain-{name}"):
        with st.expander(title):
            if lead:
                st.markdown(lead)
            if picture:
                st.graphviz_chart(picture)
            for point, turtle in points:
                st.markdown(point)
                if turtle:
                    st.html(turtle_html("\n".join(turtle), DEFAULT_BASE))


@functools.lru_cache(maxsize=1)
def _forms_example() -> dict[str, list[str]]:
    """The Turtle of Ben's two events in each form; the same for every log."""
    return forms_example()


def _form_switches(counts, included: list[str], lines: dict, base: str, note: str) -> None:
    """Draw the form of each kind of value: literal, one node per value or one per event.

    Each choice comes with the Turtle lines it writes (``lines``), and each
    kind stands in a container of its own that a hairline closes off.
    """
    with st.container(key="kind-activity"):
        _activity_form(counts, lines, base, note)
    with st.container(key="kind-resource"):
        _resource_form(counts, lines, base, note)
    with st.container(key="kind-timestamp"):
        _timestamp_form(counts, lines, base, note)
    with st.container(key="kind-attributes"):
        _attributes_form(counts, included, lines, base, note)


def _activity_form(counts, lines: dict, base: str, note: str) -> None:
    """The radio for the activity form, with its Turtle lines."""
    st.radio(
        f"Activity :gray[({_counted(counts.activities, counts.events)})]",
        list(logic.FORMS),
        key="w_map_activity",
        format_func=FORM_LABELS.get,
        horizontal=True,
        help=(
            "What an event did. As a literal, the name stands on the event and "
            "the graph has no process map. Per value, all events with the same "
            "activity share one node, and their directly-follows edges make "
            "the process map. Per event, each event has its own."
        ),
    )
    _turtle_lines(lines.get("activity"), base, note)


def _resource_form(counts, lines: dict, base: str, note: str) -> None:
    """The radio for the resource form, locked when the log has no resource column."""
    no_resource = counts.resources is None
    st.radio(
        "Resource :gray[(no column in the log)]"
        if no_resource
        else f"Resource :gray[({_counted(counts.resources, counts.resource_events)})]",
        list(logic.FORMS),
        key="w_map_resource",
        format_func=FORM_LABELS.get,
        horizontal=True,
        disabled=no_resource,
        help="Who executed an event, e.g. a person, a team or a system.",
    )
    _turtle_lines(lines.get("resource"), base, note)


def _timestamp_form(counts, lines: dict, base: str, note: str) -> None:
    """The radio for the timestamp form, with its Turtle lines."""
    st.radio(
        f"Timestamp :gray[({_counted(counts.timestamps, counts.events)})]",
        list(logic.FORMS),
        key="w_map_timestamp",
        format_func=FORM_LABELS.get,
        horizontal=True,
        help=(
            "When an event took place. Almost every timestamp is unique, so on "
            "large logs its nodes are the biggest item."
        ),
    )
    _turtle_lines(lines.get("timestamp"), base, note)


def _attributes_form(counts, included: list[str], lines: dict, base: str, note: str) -> None:
    """The radio for the attributes' form, with the note on case attributes."""
    n_columns = len(included)
    st.radio(
        "Attributes :gray[(no column chosen)]"
        if not included
        else f"Attributes :gray[({plural(n_columns, 'column')}, "
        f"{_counted(counts.attribute_values, counts.attribute_occurrences, "cell")})]",
        list(logic.FORMS),
        key="w_map_attributes",
        format_func=FORM_LABELS.get,
        horizontal=True,
        disabled=not included,
        help=(
            "Every column chosen above, on the event and on the case. As a node, "
            "a value names its column via attributeType, and a case attribute per "
            "event means one node per case. As a literal, the value stands on "
            "the event or case with one predicate per column."
        ),
    )
    n_case = counts.case_attribute_columns if included else 0
    if n_case:
        columns = f"Case attributes ({plural(n_case, 'column')})"
        st.caption({
            "literal": f"{columns} stand on the case, as attr:<column>.",
            "node": f"{columns} share a node per value like event attributes, "
                    "but never get directly-follows: a case has one value per column.",
            "event": f"{columns} get one node per case, not per event: "
                     "the value belongs to the case.",
        }.get(st.session_state.get("w_map_attributes"), ""))
    if included:
        _turtle_lines(lines.get("attributes"), base, note, case_lines=lines.get("case_attributes"))


def _counted(different: Optional[int], total: Optional[int], unit: str = "event") -> str:
    """How many values a kind has, told apart: the different ones (the nodes
    of "Per value") and where they occur (the nodes of "Per event"), e.g.
    ``24 different values in 262,200 events``. Attributes count cells, since
    their values are summed over the columns."""
    text = plural(different or 0, "different value")
    return f"{text} in {plural(total, unit)}" if total is not None else text


def _switch_label(name: str, detail: str) -> str:
    """A switch's name, and under it in grey what it adds and how much.

    The line break is Markdown's (two spaces, newline), the grey Streamlit's
    ``:gray[...]``; ``chrome.py`` only sets the second line a size smaller.
    """
    return f"{name}  \n:gray[{detail}]"


def _value_chain(field: str, name: str, detail: str, help_text: str,
                 locked: Optional[tuple[str, str]]) -> None:
    """The chain of one kind of value: a switch where the form allows it.

    ``locked`` is ``None`` when the form can have a chain, otherwise why it
    cannot, as a short line under the name and a tooltip that says how to
    unlock it. The locked switch is a disabled stand-in with a key of its
    own (``off_<key>``, styled as locked in ``chrome.py``), so the stored
    choice is kept and switching back to a form with a chain brings it back.
    """
    _, chain_key = logic.MAP_FORM_KEYS[field]
    if locked is None:
        st.checkbox(_switch_label(name, detail), key=chain_key, width="stretch", help=help_text)
    else:  # the reason in place of what it would add, visible without the tooltip
        reason, unlock = locked
        st.checkbox(_switch_label(name, reason), value=False, disabled=True, width="stretch",
                    help=f"{unlock}\n\n{help_text}", key=f"off_{chain_key}")


def _connection_switches(counts, included: list[str]) -> None:
    """The chains, the back edge and the order of the cases."""
    state = st.session_state

    def usable(field: str, name: str) -> Optional[tuple[str, str]]:
        """Why a directly-follows setting is locked and how to unlock it, or
        ``None`` if it can be set."""
        form = state.get(logic.MAP_FORM_KEYS[field][0])
        if logic.chain_possible(field, form):
            return None
        if form == "event":
            return (
                "Not available with “Per event”: it would add an edge per event and column",
                f"Locked while {name.lower()} are stored “Per event”. To turn it on, "
                "choose “Per value” under “How each value is stored”.",
            )
        return (
            "Not available with “Literal”: a literal cannot be linked",
            f"Locked while {name.lower()} are stored as “Literal”: a literal is a plain "
            "value on the event, not a node, so no edge can lead from it. To turn it "
            "on, choose “Per value” or “Per event” under “How each value is stored”.",
        )

    def per_event(field: str, shared: str, own: str) -> str:
        """``own`` if the field's form is per event, else ``shared``."""
        return own if state.get(logic.MAP_FORM_KEYS[field][0]) == "event" else shared

    def edges(n: int, bound: bool = True) -> str:
        """The count part of the grey line: ``up to N edges`` or ``N edges``."""
        return ("up to " if bound else "") + plural(n, "edge")

    def line(source: str, target: str, n: int, bound: bool = True) -> str:
        """The grey line under every switch: ``source → target, up to N edges``."""
        return f"{source} → {target}, {edges(n, bound)}"

    def value_line(field: str, noun: str, n: int) -> str:
        """The grey line of a value chain: to the next value, or per event to
        the value of the next event."""
        return line(noun, per_event(field, f"next {noun}", f"{noun} of the next event"), n)

    def value_help(field: str, noun: str, shared: str) -> str:
        """The tooltip of a value chain, in the form every switch's tooltip
        has: the edge, what it gives, what is missing without it."""
        return per_event(
            field,
            f"elkg:directlyFollows from each {noun} to the {noun} of the next event "
            f"in the case. {shared} Without it, the {noun} nodes have no edges "
            "between them.",
            f"elkg:directlyFollows from each event's own {noun} node to the one of "
            "the next event in the case. Each event has its own node, so the edges "
            f"do not add up. Without it, the {noun} nodes have no edges between them.",
        )

    bound = counts.chain_bound
    st.checkbox(
        _switch_label("Trace", line("event", "next event", bound)),
        key="w_map_event_chain",
        width="stretch",
        help=(
            "elkg:directlyFollows from each event to the next event of its case, in "
            "the order of time. This is the control flow of the case. Without it, the "
            "events only hang on their case."
        ),
    )
    _value_chain(
        "activity", "Activities", value_line("activity", "activity", bound),
        value_help("activity", "activity",
                   "Equal activities share a node, so the edges add up to the process "
                   "map of the whole log."),
        usable("activity", "Activities"),
    )
    _value_chain(
        "resource", "Resources", value_line("resource", "resource", counts.bound_for("resource")),
        value_help("resource", "resource",
                   "Equal resources share a node, so the edges show who worked after "
                   "whom (the handover). Events without a resource are passed over."),
        (
            ("Not available: the log has no resource column",
             "Locked because no column of the log is the resource. To turn it on, "
             "choose one under “Which column is which” in step 2, Preprocessing.")
            if counts.resources is None else usable("resource", "Resources")
        ),
    )
    _value_chain(
        "timestamp", "Timestamps", value_line("timestamp", "timestamp", bound),
        value_help("timestamp", "timestamp",
                   "Equal timestamps share a node, so the edges link each point in "
                   "time to the next one."),
        usable("timestamp", "Timestamps"),
    )
    _value_chain(
        "attributes", "Attributes",
        line("value", "next value", bound * counts.event_attribute_columns),
        "elkg:directlyFollows from each attribute value to the value of the next "
        "event in the same column. Each event column has edges of its own, case "
        "attributes get none, since a case has one value per column. Without it, "
        "the value nodes have no edges between them.",
        (
            ("Not available: no attribute column goes into the graph",
             "Locked because no attribute column is chosen. To turn it on, choose "
             "one under “Which columns go into the graph”.")
            if not included else usable("attributes", "Attributes")
        ),
    )
    st.checkbox(
        _switch_label(
            "Across cases",
            line("end of a case", "start of the next case", max(counts.cases - 1, 0))
            + " for each setting above",
        ),
        key="w_map_across_cases",
        width="stretch",
        help=(
            "elkg:directlyFollows from the end of each case to the start of the case "
            "that starts next, in the trace and in every directly-follows switched on "
            "above: last event to first event, last activity to first activity, and so "
            "on for resources, timestamps and attributes. The process map then also "
            "links the end of one case to the start of the next. Without it, all of "
            "these edges end with the last event of a case."
        ),
    )
    n_cases = max(counts.cases - 1, 0)
    st.checkbox(
        _switch_label("Link back to case", line("event", "its case", counts.events, bound=False)),
        key="w_map_back_edge",
        width="stretch",
        help=(
            "elkg:hasCase from each event to its case, the inverse of elkg:contains. "
            "A query can then go from an event to its case directly. Without it, "
            "tools that add inverse edges themselves lose nothing."
        ),
    )
    st.checkbox(
        _switch_label("Case order", line("case", "next case", n_cases, bound=False)),
        key="w_map_case_order",
        width="stretch",
        help=(
            "elkg:caseFollows from each case to the case that starts next. This is the "
            "order of the cases in time, kept apart from the control flow within a "
            "case. Without it, the cases have no order in the graph."
        ),
    )


#: Generated mappings kept per setting, so that going back costs nothing.
_MAPPING_CACHE_SIZE = 16


def _generate_mapping(df, base: str, excluded: list[str], options: GraphOptions):
    """The mapping the settings describe, or ``None`` (with the error shown)."""
    try:
        return _mapping_for(df, base, excluded, options)
    except MappingError as exc:
        st.error(str(exc))
        return None


def _log_figures(df) -> LogFigures:
    """What the size estimates read from the preprocessed log, once per
    result: each column is counted on first use and kept."""
    state = st.session_state
    cached = state.get("elkg_log_figures")
    if cached is None or cached[0] != state.get("elkg_prep_fp"):
        cached = (state.get("elkg_prep_fp"), LogFigures(df))
        state["elkg_log_figures"] = cached
    return cached[1]


def _preset_sizes(df, base: str, excluded: list[str]) -> dict[str, int]:
    """About how many triples each preset gives on this log, for the preset bar.

    Empty where the settings describe no mapping (an invalid base).
    """
    try:
        return {
            name: expected_triples(df, _mapping_for(df, base, excluded, GraphOptions.preset(name)), _log_figures(df))
            for name in GRAPH_VARIANTS
        }
    except MappingError:
        return {}


def _mapping_for(df, base: str, excluded: list[str], options: GraphOptions):
    """The mapping the settings describe; raises :class:`MappingError`.

    Kept per preprocessing result and setting: generating reads the datatype
    of every column from the data, 0.4 s on BPI 2012 and more on larger logs,
    and that on every click of the page. The key holds everything the mapping
    depends on, so a cached one never falls out of step with the widgets.
    """
    state = st.session_state
    key = logic.fingerprint(state.get("elkg_prep_fp"), base, repr(sorted(excluded)), repr(options))
    cache = state.get("elkg_generated_docs") or {}
    if key not in cache:
        document = logic.build_auto_mapping(df, base, excluded, options)
        kept = list(cache.items())[-(_MAPPING_CACHE_SIZE - 1):]
        cache = {**dict(kept), key: document}
        state["elkg_generated_docs"] = cache
    return cache[key]


def _value_lines(df, base: str, excluded: list[str], options: GraphOptions) -> tuple[object, dict]:
    """The example case and, per kind of value, the Turtle lines its first
    event gets with these settings (:func:`elkg.mapping.preview.value_lines`).

    The case is the one the preview below shows. Kept per setting and case;
    nothing to show where the settings describe no mapping.
    """
    state = st.session_state
    cases = _typical_cases(state, df)
    if not cases:
        return None, {}
    ranks = [example.rank for example in cases]
    rank = state.get("w_map_preview_case")
    case = cases[(rank if rank in ranks else ranks[0]) - 1].case
    key = logic.fingerprint(
        state.get("elkg_prep_fp"), base, repr(sorted(excluded)), repr(options), repr(case)
    )
    cache = state.get("elkg_value_lines") or {}
    if key not in cache:
        try:
            lines = value_lines(df, _mapping_for(df, base, excluded, options), case)
        except MappingError:
            lines = {}
        cache = {**dict(list(cache.items())[-(_MAPPING_CACHE_SIZE - 1):]), key: lines}
        state["elkg_value_lines"] = cache
    return case, cache[key]


def _turtle_lines(
    lines: Optional[list[str]], base: str, note: str, *, case_lines: Optional[list[str]] = None
) -> None:
    """Show the Turtle lines a choice writes, folded under the choice.

    The lines use the colours of the graph schema and stand under a grey line
    (``note``) saying which event they are for. Attributes show an event's and
    the case's lines, each under a title of its own.
    """
    blocks = [("On the event", lines), ("On the case", case_lines)] if case_lines else [(None, lines)]
    blocks = [(title, shown) for title, shown in blocks if shown]
    if blocks:
        with st.expander("In the Turtle file"):
            st.caption(note)
            for title, shown in blocks:
                if title:
                    st.caption(title)
                st.html(turtle_html("\n".join(shown), base))


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------
def _typical_cases(state: State, df) -> list:
    """The example cases of the current log, worked out once per preprocessing result."""
    cached = state["elkg_preview_cases"]
    if cached is None or cached[0] != state["elkg_prep_fp"]:
        try:
            cases = typical_cases(df)
        except (TypeError, ValueError):  # e.g. activity labels pandas cannot hash
            cases = []
        cached = (state["elkg_prep_fp"], cases)
        state["elkg_preview_cases"] = cached
    return cached[1]


def _case_option_label(example) -> str:
    """``Case 173688, variant 1 (42% of the cases, 3 events)``."""
    percent = example.share * 100
    share = "below 1%" if percent < 1 else f"{percent:.0f}%"
    events = plural(example.n_events, "event")
    return f"Case {example.case}, variant {example.rank} ({share} of the cases, {events})"


def _preview_block(state: State, df, mapping, yaml_text: str, legend) -> None:
    """One example case drawn as the graph the current settings produce.

    Runs by itself whenever a setting changes. The drawing is cached per
    setting, so only a combination not seen before costs a RMLMapper run of a
    few seconds. ``legend`` is the line under the drawing, shown under the
    faded picture as well, so nothing jumps while a new one is drawn.
    """
    cases = _typical_cases(state, df)
    if not cases:
        st.caption("No preview possible: no case has a timestamp.")
        return
    ranks = [example.rank for example in cases]
    _seed_select("w_map_preview_case", ranks, ranks[0])
    _seed("w_map_preview_events", DEFAULT_PREVIEW_EVENTS)
    _seed("w_map_preview_cases", DEFAULT_PREVIEW_CASES)
    case_column, events_column, cases_column = st.columns([3, 1, 1])
    rank = case_column.selectbox(
        "Example case",
        ranks,
        key="w_map_preview_case",
        format_func=lambda r: _case_option_label(cases[r - 1]),
        help=(
            "Sorted by frequency: variant 1 is the sequence of activities most "
            "cases take. Shown is the case that starts first with this sequence."
        ),
    )
    # The field goes no higher than the longest case shown: beyond it, the
    # counter went up and the drawing stayed the same (BPI 2012, variant 1:
    # case 173697 has 3 events).
    shown = _shown_sizes(state, df, cases[rank - 1].case, st.session_state["w_map_preview_cases"])
    most = max(1, min(_PREVIEW_MAX_EVENTS, max(size for _, size in shown)))
    if st.session_state["w_map_preview_events"] > most:
        st.session_state["w_map_preview_events"] = most
    n_events = events_column.number_input(
        "Events",
        min_value=1,
        max_value=most,
        step=1,
        key="w_map_preview_events",
        help=(
            "How many events of each case the preview shows, at most as many as "
            "the longest case shown has."
        ),
    )
    n_cases = cases_column.number_input(
        "Cases",
        min_value=1,
        max_value=_PREVIEW_MAX_CASES,
        step=1,
        key="w_map_preview_cases",
        help=(
            "The example case and the cases that start right after it. With two "
            "or more, “Per value” shows one node shared by the events of all of "
            "them, “Per event” a node of its own for each event."
        ),
    )
    if most < _PREVIEW_MAX_EVENTS:
        st.caption(_longest_note(shown, most))
    if mapping is None:
        return
    if not tools_available():
        st.info(
            "RMLMapper and yarrrml-parser are not installed. Without them there is "
            "neither a preview nor a mapping. Starting with start.command (Mac), "
            "start.sh (Linux) or start.bat (Windows) installs them: close the "
            "tool's terminal window and start again. If that does not work, the "
            "reason is in the terminal window. Without a start script: "
            "`python -m elkg setup`"
        )
        return

    example = cases[rank - 1]
    fp = logic.fingerprint(
        state["elkg_prep_fp"], yaml_text, repr(example.case), str(n_events), str(n_cases)
    )
    drawings = state["elkg_preview_graphs"] or {}
    if fp not in drawings:
        drawn = _preview_job(state, fp, df, mapping, example.case, int(n_events), int(n_cases))
        if drawn is None:  # still running: the last picture, faded, until it is done
            last = state.get("elkg_preview_last")
            if last and last[0] == "dot":
                with st.container(key="preview-stale"):
                    _preview_chart(last)
                drawing_legend(legend)
            _await_preview(fp)
            return
        kept = list(drawings.items())[-(_PREVIEW_CACHE_SIZE - 1) :]
        drawings = {**dict(kept), fp: drawn}
        state["elkg_preview_graphs"] = drawings

    state["elkg_preview_last"] = drawings[fp]
    if drawings[fp][0] == "error":
        st.error(f"The preview failed: {drawings[fp][1]}")
        return
    _, _, turtle, shown, _ = drawings[fp]
    with st.container(key="preview-chart"):
        _preview_chart(drawings[fp])
    drawing_legend(legend)
    full, short = turtle
    short_iris = bool(st.session_state.get("w_map_short_iris")) and short is not None
    shown_turtle = short if short_iris else full
    if shown_turtle:
        with st.expander("What the Turtle file looks like"):
            written = " with short IRIs" if short_iris else ""
            st.caption(
                f"Case {example.case} as Turtle: the triples the preview above draws "
                f"for it, as they will stand in the exported file{written}."
            )
            st.html(turtle_html(shown_turtle, mapping["prefixes"]["base"]))
    names = listing([str(case) for case, _ in shown])
    which = (
        f"case {names}" if len(shown) == 1
        else f"{plural(len(shown), 'case')} that start one after another ({names})"
    )
    st.caption(
        f"The first events of {which}, sent with the settings above through the same "
        "steps as the whole log later (table, yarrrml-parser, RMLMapper). Drawn "
        "at its natural size: scroll sideways for the rest, or open it full "
        "screen with the symbol at its top right."
    )
    _explanation("preview", "How to read the preview", points=tuple((p, None) for p in _PREVIEW_LEGEND))
    cut = [(case, total) for case, total in shown if int(n_events) < total]
    if st.session_state.get("w_map_across_cases") and cut:
        st.info(_cut_case_note(*cut[0], _PREVIEW_MAX_EVENTS, several=len(shown) > 1))


#: One worker: previews run one after another, outside the script, so that
#: a click redraws the page at once and the preview follows when RMLMapper is
#: done (a run takes 1.5 to 2 s, most of it starting Java).
_PREVIEW_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="elkg-preview")


def _preview_chart(drawn: tuple) -> None:
    """The preview as the picture Graphviz drew in the worker, or, where
    Graphviz is not installed, as Streamlit's chart of the DOT text.

    Streamlit's chart lays out in the browser and turns a drawing it has shown
    into the next one node by node. On the BPI 2018 extract (62 attributes,
    200 boxes) that took 13 to 18 s per change, during which the page froze
    and parts of it were not shown; the finished picture takes no time there.
    """
    _, dot, _, _, svg = drawn
    if svg:  # as an image: st.html would strip the SVG
        st.image(svg)
    else:
        st.graphviz_chart(dot)


def _draw_preview(df, mapping, case, n_events: int, n_cases: int = 1) -> tuple:
    """Draw the preview in the worker, or return the mapping's error.

    The result is a tuple of the drawing (DOT), the first case as Turtle (a
    pair: full IRIs and short IRIs, so the checkbox for short IRIs needs no
    new run), the cases shown with their number of events and the picture laid out by
    Graphviz (``None`` without it).
    """
    try:
        graph, case_iri = preview_graph(df, mapping, case, n_events, n_cases=n_cases)
        cases = shown_cases(df, case, n_cases)
        more = [case_node(graph, other) for other in cases[1:]]
    except MappingError as exc:
        return ("error", str(exc))
    sizes = df[CASE_COLUMN].value_counts()
    dot = case_graph_dot(graph, case_iri, max_events=n_events, more_cases=more)
    return (
        "dot",
        dot,
        (
            sample_case_turtle(graph, case=case_iri, max_events=n_events),
            sample_case_turtle(
                graph, case=case_iri, max_events=n_events, short_iris=mapping["prefixes"]["base"]
            ),
        ),
        [(other, int(sizes.get(other, 0))) for other in cases],
        dot_to_svg(dot),
    )


def _preview_job(state: State, fp: str, df, mapping, case, n_events: int, n_cases: int = 1) -> Optional[tuple]:
    """The finished preview for ``fp``, or ``None`` while it is being drawn.

    One job at a time is kept: a newer setting cancels an older job that has
    not started yet. An error that is not the mapping's is shown here, in the
    script, where Streamlit can.
    """
    jobs = state.get("elkg_preview_jobs") or {}
    job = jobs.get(fp)
    if job is None:
        for other in jobs.values():
            other.cancel()
        job = _PREVIEW_POOL.submit(_draw_preview, df, mapping, case, n_events, n_cases)
        state["elkg_preview_jobs"] = {fp: job}
    if not job.done():
        return None
    state["elkg_preview_jobs"] = {}
    try:
        return job.result()
    except Exception as exc:
        show_unexpected(exc, "while drawing the preview")
        return ("error", "see the technical details above")


@st.fragment(run_every=0.4)
def _await_preview(fp: str) -> None:
    """Asks every 0.4 s whether the preview is done; then redraws the page."""
    job = (st.session_state.get("elkg_preview_jobs") or {}).get(fp)
    if job is None or job.done():
        st.rerun()
    st.caption("Updating the preview: yarrrml-parser and RMLMapper run on the rows of this case …")


def _shown_sizes(state: State, df, case, n_cases) -> list[tuple[object, int]]:
    """The cases the preview shows with their number of events, kept for the
    same preprocessing result, case and number of cases."""
    key = (state["elkg_prep_fp"], repr(case), int(n_cases))
    memo = state.get("elkg_preview_shown")
    if memo is not None and memo[0] == key:
        return memo[1]
    sizes = df[CASE_COLUMN].value_counts()
    shown = [(other, int(sizes.get(other, 0))) for other in shown_cases(df, case, int(n_cases))]
    state["elkg_preview_shown"] = (key, shown)
    return shown


def _longest_note(shown: list[tuple[object, int]], most: int) -> str:
    """Why the events field stops where it does."""
    if len(shown) == 1:
        return (
            f"Case {shown[0][0]} has {plural(most, 'event')}, so the preview shows "
            "no more. A longer case: another variant above."
        )
    return (
        f"The longest of these {len(shown)} cases has {plural(most, 'event')}, so "
        "the preview shows no more. Longer cases: another variant above."
    )


def _cut_case_note(case, n_events: int, most: int, *, several: bool = False) -> str:
    """Why a cut case shows no chain into the next case, and how to see one."""
    others = " The cases shown in full link into the next case." if several else ""
    if n_events <= most:
        return (
            f"Case {case} is cut short here, so its edges stay within the case.{others} "
            f"Show all {n_events} events of it to see its edges run into the next case."
        )
    return (
        f"Case {case} has {n_events} events, more than the preview shows, so its edges "
        f"stay within the case here.{others} A case with fewer events shows where "
        "they run into the next case."
    )


def _yarrrml_block(state: State, yaml_text: str, options: GraphOptions) -> None:
    """The generated YARRRML, to read and to download, not to edit."""
    with st.expander("Show the generated YARRRML"):
        st.caption(
            "The mapping RMLMapper runs. It is made from the settings above and so "
            "cannot be edited: the settings and the column choice change "
            "the graph. The source `log.csv` is the table the tool prepares, not "
            "the loaded file. In it, the column names are simplified "
            "(`case:concept:name` → `case_concept_name`), and the successor and "
            "position columns (`__next__…`, `__seq__`) are computed in advance."
        )
        st.code(yaml_text, language="yaml")
        st.download_button(
            "Download the YARRRML",
            data=yaml_text,
            file_name=logic.yarrrml_file_name(state["elkg_source_name"], options),
            mime="application/x-yaml",
            key="dl_map_yarrrml",
            on_click="ignore",
        )


# ---------------------------------------------------------------------------
# Run and results
# ---------------------------------------------------------------------------
def _estimate(df, mapping, mode: str, target: str) -> Optional[str]:
    """A warning before the run when the log is large for this computer.

    A log that needs twelve minutes and several gigabytes should say so while
    the user can still switch parts of the graph off, not after a MemoryError.
    In file mode only one part of the graph is in memory at a time, so the
    warning is about the disk instead. A run that fits says nothing: most
    logs do, and the preset bar already names the size of the graph.
    """
    if mapping is None:
        return None
    estimate = estimate_triples(df, mapping, figures=_log_figures(df))
    expected = estimate.expected_triples or 0
    per_event = event_node_additions_per_row(mapping) > 0
    if mode == logic.OUTPUT_FILE:
        compress = target.lower().endswith(".gz")
        # The same bound as the command line.
        need = estimate.disk_bound(compress)
        free = _free_bytes(target)
        if free is not None and free < need:
            return (
                f"{_fmt_decimal(free / 1e9)} GB are free on the disk, and the upper "
                f"bound is ~{_fmt_decimal(need / 1e9)} GB. Mostly far less is "
                "enough, and gzip saves half of the bound."
            )
        return None
    memory = machine_memory()
    needed = _fmt_decimal(estimate.approx_bytes / 1e9)
    smaller = (
        "Or make the graph smaller: "
        + ("store values “Per value” instead of “Per event”, " if per_event else "")
        + "turn parts of the graph off (timestamps as literals save the most), "
        "leave out attribute columns, or shorten the log in the tab “Filters” "
        "of the preprocessing, where the log offers something."
    )
    if estimate.tight_for(memory):
        return (
            f"The graph can need up to ~{needed} GB of memory, more than this "
            f"computer ({memory_size(memory)}) can safely spare besides "
            "the system and other programs. Choose “Straight into a file” under "
            "“Where the graph goes” above: then only one part of the graph is in "
            "memory at a time. "
            + smaller
        )
    if expected < _LARGE_GRAPH_TRIPLES:
        return None
    return (
        f"This run produces about {about(expected)} triples and takes several "
        "minutes. It is faster with “Straight into a file” under “Where the "
        "graph goes” above. " + smaller
    )


def _free_bytes(target: str) -> Optional[int]:
    """Free space on the volume ``target`` will land on, ``None`` if unknown."""
    probe = Path(target).expanduser().absolute()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _run_block(
    state: State,
    df,
    mapping,
    yaml_text: str,
    options: GraphOptions,
    mode: str,
    target: str,
    attributes: tuple[list[str], list[str]] = ([], []),
) -> None:
    """The run button, a warning above it when the log is large, guarded by the
    fingerprint check."""
    to_file = mode == logic.OUTPUT_FILE
    # The file belongs to the result: another path or packing is another run.
    fp = (
        logic.fingerprint(state["elkg_prep_fp"], yaml_text, mode, target)
        if to_file
        else logic.fingerprint(state["elkg_prep_fp"], yaml_text)
    )
    state["elkg_map_seen_fp"] = fp
    warning = _estimate(df, mapping, mode, target)
    if warning:
        st.warning(warning)
    if state["elkg_map_result"] is not None and state["elkg_map_fp"] != fp:
        st.warning("Settings changed. The result below is out of date. Please run again.")
    # What the click starts (progress, messages) appears below the button.
    clicked = st.button(
        "Run the mapping and write the file" if to_file else "Run the mapping",
        key="btn_map_run",
        type="primary",
        disabled=mapping is None or (to_file and not target),
    )
    _stop_orphaned_run(state)
    if state["elkg_map_stopped"] and not clicked:
        st.info(_STOPPED_NOTE if to_file else _STOPPED_NOTE + " " + _STOPPED_HINT)
    if not clicked:
        return
    if fp == state["elkg_map_fp"] and state["elkg_map_result"] is not None:
        st.info("The result is up to date, nothing to do.")
        return
    written = checks = None
    figures = _log_figures(df)

    def in_memory(progress):
        """Map in memory and check the graph against the log."""
        result = map_log(df, mapping, progress=progress)
        return result, _graph_checks(result.graph, options, figures, attributes[0])

    try:
        if to_file:
            result, written = _run_with_progress(
                state, lambda progress: export_streamed(df, mapping, target, progress=progress), mode
            )
        else:
            result, checks = _run_with_progress(state, in_memory, mode)
    except MappingError as exc:
        st.error(f"The mapping failed: {exc}")
    except ExportError as exc:
        st.error(f"The file could not be written: {exc}")
    except MemoryError:
        st.error(_MEMORY_HINT)
    except Exception as exc:
        show_unexpected(exc, "during the mapping")
    else:
        state["elkg_map_result"] = result
        state["elkg_map_checks"] = checks
        state["elkg_map_file"] = written
        state["elkg_map_fp"] = fp
        state["elkg_map_options"] = options
        state["elkg_map_settings"] = {
            "base": mapping["prefixes"]["base"],
            "dropped": tuple(attributes[1]),
        }
        state_mod.invalidate_results_from(state, state_mod.STEP_EXPORT)
        request_scroll(state, "result")
        st.rerun()


def _graph_checks(graph, options: GraphOptions, figures: LogFigures, included: list[str]):
    """The check of the graph against the log, or ``None`` if counting fails.

    A failed check must never cost the run itself.
    """
    try:
        return graph_checks(graph, options, figures, included)
    except Exception:  # noqa: BLE001 - a missing check is no failed run
        return None


def _preset_label(sizes) -> str:
    """The label of the preset bar: what its figures mean, with the units they use.

    Just the name where there are no figures (the settings describe no mapping).
    """
    sizes = list(sizes)
    if not sizes:
        return "Preset"
    units = []
    if any(1_000 <= size < 1_000_000 for size in sizes):  # about_short writes "41 k"
        units.append("k = thousand")
    if any(size >= 1_000_000 for size in sizes):  # and "2.9 M"
        units.append("M = million")
    label = "Preset, with about how many triples on this log"
    return label + (f" ({', '.join(units)})" if units else "")


def _check_line(checks) -> None:
    """Say in one line whether the graph holds against the log.

    The figures behind it hold almost nothing new, their worth is that they
    agree, so they are folded (:func:`_check_details`) unless one fails.
    """
    failed = [check for check in checks if not check.ok]
    if failed:
        st.warning(
            f"{plural(len(failed), 'figure')} of the graph differ from the log. "
            "Please keep the log and the settings and report it: the graph may "
            "be incomplete."
        )
    else:
        result_line("checks", "check_circle", "The graph matches the preprocessed log: "
                    f"all {len(checks)} figures agree.")


def _check_details(checks) -> None:
    """The figures of the check against the log, open when one fails."""
    failed = any(not check.ok for check in checks)
    with st.expander(f"Check against the log: the {len(checks)} figures", expanded=failed):
        st.caption(CHECKS_NOTE)
        plain_table(
            [
                (f"{'✓' if check.ok else '✗'} {check.name}", _fmt_int(check.found),
                 _fmt_int(check.expected), check.reason)
                for check in checks
            ],
            ("Figure", "In the graph", "From the log", "Because"),
            numeric=(1, 2),
        )


def _phase_note(phase: str, seconds: float, n_blocks: int) -> str:
    """``RMLMapper 95.0 s in 10 parts``: a phase and its time, RMLMapper with its parts."""
    note = f"{_PHASE_LABELS.get(phase, phase)} {_fmt_decimal(seconds)} s"
    if phase == "RMLMapper" and n_blocks > 1:
        note += f" in {_fmt_int(n_blocks)} parts"
    return note


def _render_results(state: State) -> None:
    """The result of a run: figures, check against the log, missing values, actions.

    The number of RMLMapper blocks is no key figure of its own: it says how the
    run was split to keep RMLMapper within memory, not what came out of it, so
    it stands with the time of that phase. Missing values are named as such,
    not as "empty cells": an event without a role loses only that one triple,
    which read as if events had been left out.
    """
    result = state["elkg_map_result"]
    if result is None:
        return
    with section("result", RESULT_MARK):
        m1, m2, m3 = st.columns(3)
        m1.metric("Triples", _fmt_int(result.n_triples))
        m2.metric(
            "Duration",
            f"{_fmt_decimal(sum(result.durations.values()))} s" if result.durations else "–",
        )
        m3.metric(
            "Missing values",
            _fmt_int(sum(result.empty_cells.values())),
            help="Values the log does not have, summed over the columns. Each one "
            "costs only what that value would add to the graph, never an event.",
        )
        written = state["elkg_map_file"]
        if written is not None:
            result_line("file", "check_circle", f"Graph written to `{written.path}` "
                        f"({logic.human_size(written.file_size_bytes)}), one line per triple.")
        # The count is per column of RMLMapper's table (org_role); the user
        # knows the columns by their names in the file (org:role, or resource
        # where the preprocessing gave the column its standard name).
        prep = state["elkg_prep_result"]
        in_file = {new: old for old, new in prep.renamed_columns.items()}
        names = {safe_name(c): str(c) for c in prep.df.columns}
        options = state["elkg_map_options"]
        missing = logic.missing_rows(result.empty_cells, names, options, in_file)
        # One line per finding first, everything to look up folded below.
        checks = state.get("elkg_map_checks")
        if checks:
            _check_line(checks)
        if missing:
            result_line("missing", "info", _missing_line(missing))
        if checks:
            _check_details(checks)
        if missing:
            with st.expander("Missing values per column"):
                st.caption(_MISSING_NOTE)
                plain_table(missing, ("Column", "Events without a value", "What the graph lacks for them"),
                            numeric=(1,))
        with st.expander("Run details: time per phase and actions"):
            if result.durations:
                st.caption(
                    "Time per phase: "
                    + ", ".join(
                        _phase_note(phase, seconds, result.n_blocks)
                        for phase, seconds in result.durations.items()
                    )
                )
            # The missing values stand above, by their names in the file.
            actions = [a for a in result.actions_log if not a.startswith(MISSING_VALUES_NOTE)]
            st.markdown("\n".join(f"- {logic.markdown_escape(a)}" for a in actions))
            st.caption(
                f"{_fmt_int(result.n_written)} triples written by RMLMapper, "
                f"{_fmt_int(result.n_triples)} unique triples in the graph."
            )


# ---------------------------------------------------------------------------
# Step 3: Mapping
# ---------------------------------------------------------------------------
def render_mapping(state: State) -> None:
    """Step 3: choose columns and building blocks, preview, run the mapping."""
    prep = state["elkg_prep_result"]
    df = prep.df
    stale_warnings(state, below=state_mod.STEP_MAPPING)

    with part("columns", "Which columns go into the graph", _COLUMNS_HINT):
        included, columns = _attribute_selection(prep, df)
        unusable = not str(st.session_state.get("w_map_base", DEFAULT_BASE)).endswith(("/", "#"))
        with st.expander("Advanced: base IRI for the instances", expanded=unusable):
            base = _base_input()
            _short_iris_input()
    excluded = [c for c in columns if c not in included]
    # Cases with a resource bound the resource chain (it passes over events
    # without one); the log's figures are counted once per preprocessing.
    resource_cases = None
    if RESOURCE_COLUMN in df.columns:
        resource_cases = _log_figures(df).column(safe_name(RESOURCE_COLUMN))[2]
    counts = logic.schema_counts(prep.report_after, included, resource_cases)
    with st.container(key="building-blocks"):
        options = _building_blocks(prep, included, base, excluded, counts)
        mapping = _generate_mapping(df, base, excluded, options)
    yaml_text = dump_yarrrml(mapping) if mapping is not None else ""

    with part("preview", "What a case looks like in the graph", _PREVIEW_HINT):
        _preview_block(state, df, mapping, yaml_text, logic.preview_legend(options, counts))
        if mapping is not None:
            _yarrrml_block(state, yaml_text, options)
    with part("output", "Where the graph goes"):
        mode, target = _output_block(state)
    with actions():
        _run_block(
            state, df, mapping, yaml_text, options, mode, target, (included, excluded)
        )
    _render_results(state)
