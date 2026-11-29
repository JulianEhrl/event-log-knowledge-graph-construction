"""Step 2: column roles, checks and settings, quality reports.

The column roles always in view, then one tab per check of the data, its icon
saying whether there is something to decide; each check returns exactly the
arguments it contributes to the preprocessing config, so the widget wiring
sits next to the option it configures. Afterwards the step shows the figures of
the log as it now is and what the run did to it: warnings stand before the
action list, because they change how the numbers should be read; the action
list, the full before/after table and a preview of the data wait in
expanders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import streamlit as st

from elkg.preprocessing import (
    EPOCH_UNITS,
    LoaderError,
    SchemaError,
    activity_pattern_problem,
    auto_detect_columns,
    preprocess,
    role_candidates,
    tie_note,
)
from elkg.text import plural

from .. import logic
from .. import state as state_mod
from ..state import State
from .widgets import (
    RESULT_MARK,
    request_scroll,
    findings_legend,
    PLEASE_SELECT,
    _fmt_int,
    _role_or_none,
    _seed,
    _seed_multi,
    _seed_select,
    actions,
    check_tabs,
    finding_block,
    plain_table,
    result_line,
    row_note,
    part,
    section,
    show_unexpected,
    status_label,
)

# ---------------------------------------------------------------------------
# Option blocks: the roles, then one tab per check, each returning its config arguments
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Check:
    """One check of the log, shown as a tab.

    ``status`` says what it asks of the user: ``"done"`` (checked, nothing to
    decide), ``"choice"`` (an optional setting), ``"answer"`` (the log cannot
    be read without an answer), ``None`` while a column role it needs is
    missing. ``body`` draws its sentences and controls into the tab and
    returns its arguments for the preprocessing config.
    """

    name: str
    status: Optional[str]
    body: Callable[[], dict]


def _column_roles(df) -> tuple[dict, list[str]]:
    """Pick the four role columns; returns the config arguments and any errors.

    Always in view, two by two: everything after it depends on these four, so
    they are not folded away like the checks below. Each label carries the
    icon of the checks: decided, optional (no resource, or other timestamp
    columns that would do) or a question (no column, or one column in two
    roles). The values are read from the state
    before the boxes are drawn, because the icon stands above each box. The
    errors are returned rather than raised because they gate the run button.
    An incomplete assignment should disable the run, not stop the render.
    """
    detected = auto_detect_columns(df)
    columns = [str(c) for c in df.columns]
    role_options = [PLEASE_SELECT] + columns
    resource_options = [logic.NO_RESOURCE_OPTION] + columns
    _seed_select("w_prep_case", role_options, detected.case or PLEASE_SELECT)
    _seed_select("w_prep_activity", role_options, detected.activity or PLEASE_SELECT)
    _seed_select("w_prep_timestamp", role_options, detected.timestamp or PLEASE_SELECT)
    _seed_select(
        "w_prep_resource", resource_options, detected.resource or logic.NO_RESOURCE_OPTION
    )
    state = st.session_state
    roles = {
        "case": _role_or_none(state["w_prep_case"]),
        "activity": _role_or_none(state["w_prep_activity"]),
        "timestamp": _role_or_none(state["w_prep_timestamp"]),
        "resource": state["w_prep_resource"],
    }

    # Several equally plausible columns for one role: say so instead of letting
    # column order decide. For the timestamp this is not cosmetic: start vs.
    # complete reverses the event order and with it every directly-follows edge.
    timestamp_sel = state["w_prep_timestamp"]
    candidates = [other for other in role_candidates(df).get("timestamp", []) if other != timestamp_sel]
    # A column constant within every case (a case attribute such as BPI 2012's
    # case:REG_DATE) cannot order the events of a case: no alternative.
    alternatives = _once_per_column(
        state, "elkg_ts_alternatives", f"{roles['case']}|{timestamp_sel}",
        lambda: [c for c in candidates if logic.varies_within_cases(df, roles["case"], c)], (),
    ) if candidates and roles["case"] else []
    statuses = logic.role_statuses(
        **roles, timestamp_alternatives=bool(alternatives and roles["timestamp"])
    )

    case_column, activity_column = st.columns(2)
    _role_box(case_column, "case", "Case ID column", role_options, statuses["case"])
    _role_box(activity_column, "activity", "Activity column", role_options, statuses["activity"])
    timestamp_column, resource_column = st.columns(2)
    _role_box(timestamp_column, "timestamp", "Timestamp column", role_options, statuses["timestamp"])
    _role_box(
        resource_column, "resource", "Resource column (optional)", resource_options, statuses["resource"]
    )

    errors = logic.mapping_errors(
        roles["case"], roles["activity"], roles["timestamp"], roles["resource"]
    )
    # Only a column in two roles is an error. A role without a column is a
    # question its box already shows; the run button says what is missing.
    for message in logic.role_conflicts(
        roles["case"], roles["activity"], roles["timestamp"], roles["resource"]
    ):
        st.error(message)
    if alternatives and roles["timestamp"]:
        st.info(
            f"The log has several timestamp columns. **{timestamp_sel}** is used. "
            "These would also do: "
            + ", ".join(f"`{c}`" for c in alternatives)
            + ". With start/end pairs this choice decides the order of the events, "
            "and with it every directly-follows edge. The usual one is the completion "
            "timestamp."
        )
    return roles, errors


def _role_box(cell, role: str, name: str, options: list[str], status: str) -> None:
    """One column role: its name led by the icon of its status as a line of
    text, the box under it.

    The icon stays out of the box's own label: Streamlit also makes that the
    accessible name of the box, and a screen reader would read the icon's
    code (":material/help:") aloud. CSS on ``rolebox-`` sets the line like a
    label; without it the line is body text, nothing else changes. The
    container keeps its usual gap: Streamlit pulls a Markdown block up by the
    same amount, so the line ends 4 px above the box, as a label does.
    """
    with cell.container(key=f"rolebox-{role}"):
        st.markdown(status_label(name, status))
        st.selectbox(name, options, key=f"w_prep_{role}", label_visibility="collapsed")


def _once_per_column(state: State, cache_key: str, column: str, compute, answers: tuple[str, ...]):
    """``compute()`` once per source and column, kept under ``cache_key``.

    A new source or column also forgets the ``answers`` given in that section:
    a time zone or a lifecycle choice made for one log must not carry over,
    unseen in a closed section, to the next.
    """
    cached = state[cache_key]
    token = state["elkg_upload_token"]
    if cached is not None and cached[0] == token and cached[1] == column:
        return cached[2]
    for key in [k for k in state if isinstance(k, str) and k.split("__")[0] in answers]:
        state.pop(key, None)
    value = compute()
    state[cache_key] = (token, column, value)
    return value


#: Widget keys of the timestamp section, reset for every new column.
_TIMESTAMP_ANSWERS = ("w_prep_dayfirst", "w_prep_epoch_unit", "w_prep_assume_tz")

#: Widget keys of the filter section, reset for every new activity column.
_FILTER_ANSWERS = (
    "w_prep_lifecycle_complete",
    "w_prep_prefixes",
    "w_prep_prefixes__seeded_for",
    "w_prep_act_pattern",
)

#: The checkbox of the i-th case variant is ``w_prep_merge_case__<i>``.
_CASE_MERGE_KEY = "w_prep_merge_case"

#: Widget keys of the label section, reset for every new activity column
#: (with the ``__<i>`` keys, one per case variant).
_LABEL_ANSWERS = (_CASE_MERGE_KEY,)


def _timestamp_reading(state: State, df, column: Optional[str]):
    """How the chosen timestamp column reads, computed once per source and column."""
    if column is None or column not in df.columns:
        return None
    return _once_per_column(
        state,
        "elkg_ts_reading",
        column,
        lambda: logic.read_timestamp_column(df[column]),
        _TIMESTAMP_ANSWERS,
    )


def _timestamp_check(state: State, df, column: Optional[str]) -> _Check:
    """What the timestamp column is and how it will be read.

    The tab says what the tool recognised, with the value that proves it, and
    offers a control only where the values leave a question: the order of
    day and month when no value decides it, the unit of numbers no unit fits,
    and the time zone of clock times that carry none. Where the tool has to
    ask before it can read the column, this is the tab shown first. The time
    zone has a sound default (UTC) and only shifts the clock times, so it
    alone does not mark the check as a choice.
    """
    reading = _timestamp_reading(state, df, column)
    status = None if reading is None else ("answer" if reading.needs_answer else "done")

    def body() -> dict:
        """The timestamp controls; returns their config arguments."""
        dayfirst = None
        epoch_unit = logic.AUTO_EPOCH_UNIT
        assume_tz = "UTC"
        if reading is None:
            st.caption("First choose a timestamp column.")
            return {"dayfirst": dayfirst, "epoch_unit": epoch_unit, "assume_tz": assume_tz}
        with finding_block("ts-reading", status, logic.timestamp_heading(reading)):
            row_note(logic.timestamp_note(reading))
            if reading.kind == "ask":
                _seed("w_prep_dayfirst", True)
                dayfirst = st.radio(
                    "Order of day and month",
                    [True, False],
                    key="w_prep_dayfirst",
                    format_func=lambda first: logic.order_choice_label(reading, first),
                    help=logic.timestamp_help(reading),
                )
            elif reading.needs_answer:  # numbers no unit fits
                _seed_select("w_prep_epoch_unit", list(EPOCH_UNITS), "s")
                epoch_unit = st.selectbox(
                    "Unit",
                    list(EPOCH_UNITS),
                    key="w_prep_epoch_unit",
                    format_func=lambda u: logic.EPOCH_UNIT_WORDS.get(u, u),
                    help=logic.timestamp_help(reading),
                )
        if reading.naive:
            # Decided like a column role: UTC is assumed, and the box can change it.
            with finding_block("ts-zone", "done", "Time zone"):
                zones = list(logic.timezone_options())
                _seed_select("w_prep_assume_tz", zones, "UTC")
                assume_tz = st.selectbox(
                    "Time zone of the clock times",
                    zones,
                    key="w_prep_assume_tz",
                    format_func=lambda zone: logic.TIMEZONE_LABELS.get(zone, zone),
                    help=logic.TIMEZONE_HELP,
                )
        return {"dayfirst": dayfirst, "epoch_unit": epoch_unit, "assume_tz": assume_tz}

    return _Check(logic.CHECK_NAMES["timestamps"], status, body)


def _lifecycle_loops(state: State, df, roles: dict, complete_value: str):
    """The loops the lifecycle filter removes, once per source and role columns.

    Its own cache without answers: choosing another case or timestamp column
    must not reset the filter choices.
    """
    columns = f"{roles['case']}|{roles['activity']}|{roles['timestamp']}"
    return _once_per_column(
        state,
        "elkg_lifecycle_loops",
        columns,
        lambda: logic.lifecycle_loops(
            df, roles["case"], roles["activity"], roles["timestamp"], complete_value
        ),
        (),
    )


def _filter_check(state: State, df, roles: dict) -> _Check:
    """The lifecycle and subprocess filters, each offered only where the log has it.

    Most logs have neither, and then the tab says so instead of showing
    controls that would do nothing. There are no variant filters here: on most
    real logs nearly every case has a variant of its own, so they would delete
    most of the log.
    """
    activity_column = roles["activity"]
    if activity_column is None or activity_column not in df.columns:

        def missing() -> dict:
            """The filters' controls without an activity column."""
            st.caption("First choose an activity column.")
            return {"lifecycle_keep": (), "activity_prefixes": [], "activity_pattern": ""}

        return _Check(logic.CHECK_NAMES["filters"], None, missing)
    finding = _once_per_column(
        state,
        "elkg_filter_finding",
        activity_column,
        lambda: logic.read_filter_options(df, activity_column),
        _FILTER_ANSWERS,
    )
    # A pattern typed in is a choice made; merely offering one changes nothing.
    typed = bool(str(st.session_state.get("w_prep_act_pattern") or "").strip())
    status = "choice" if finding.lifecycle is not None or finding.prefixes or typed else "done"

    def body() -> dict:
        """The filter controls; returns their config arguments."""
        lifecycle_keep: tuple[str, ...] = ()
        prefixes: list[str] = []
        loops = (
            _lifecycle_loops(state, df, roles, finding.lifecycle.complete_value)
            if finding.lifecycle is not None
            else None
        )
        if finding.empty and not typed:
            with finding_block("filter-none", "done", "Nothing to filter"):
                row_note(logic.filter_note(finding, typed))
        else:
            row_note(logic.filter_note(finding, typed))
        if finding.lifecycle is not None:
            with finding_block("filter-lifecycle", "choice", "Lifecycle"):
                _seed("w_prep_lifecycle_complete", False)
                if st.checkbox(
                    logic.lifecycle_label(finding.lifecycle),
                    key="w_prep_lifecycle_complete",
                    help=logic.lifecycle_help(finding.lifecycle, loops),
                ):
                    lifecycle_keep = (finding.lifecycle.complete_value,)
        if finding.prefixes:
            with finding_block("filter-prefixes", "choice", "Subprocesses"):
                options = [group.prefix for group in finding.prefixes]
                labels = {group.prefix: logic.prefix_option_label(group) for group in finding.prefixes}
                _seed_multi("w_prep_prefixes", options, [])
                prefixes = st.multiselect(
                    "Keep only these subprocesses",
                    options,
                    key="w_prep_prefixes",
                    format_func=labels.get,
                    placeholder="all subprocesses",
                    help=logic.PREFIX_HELP,
                    disabled=typed,
                )
                if typed:
                    st.caption("The regular expression below replaces this choice.")
        pattern = _pattern_input(finding, typed)
        if pattern:
            prefixes = []  # the pattern replaces them
        return {
            "lifecycle_keep": lifecycle_keep,
            "activity_prefixes": prefixes,
            "activity_pattern": pattern,
        }

    return _Check(logic.CHECK_NAMES["filters"], status, body)


def _pattern_input(finding, typed: bool) -> str:
    """The regular expression for activities, folded away unless one is typed.

    A further, optional way to choose a sub-log besides the subprocesses the
    tool found, for every log. Under the field: which activities it keeps,
    by the rule the run applies. Returns the pattern, ``""`` for none.
    """
    title = (
        "Or choose activities by a regular expression (optional)"
        if finding.prefixes
        else "Choose activities by a regular expression (optional)"
    )
    with st.expander(title, expanded=typed):
        _seed("w_prep_act_pattern", "")
        pattern = st.text_input(
            "Keep only activities whose whole name matches",
            key="w_prep_act_pattern",
            placeholder="A_.*",
            help=logic.PATTERN_HELP,
        )
        if not pattern.strip():
            return ""
        kind, text = logic.pattern_note(finding.activities, pattern)
        {"error": st.error, "warning": st.warning, "ok": st.caption}[kind](text)
    return pattern


def _label_check(state: State, df, activity_column: Optional[str]) -> _Check:
    """Spellings of one activity: blank variants merged, case variants asked.

    Nothing to show in most logs. Blank variants are one activity for certain
    and are only reported; case variants may be two, so the user decides, with
    every pair in view.
    """
    if activity_column is None or activity_column not in df.columns:

        def missing() -> dict:
            """The activity-name controls without an activity column."""
            st.caption("First choose an activity column.")
            return {"merge_case_variants": None}

        return _Check(logic.CHECK_NAMES["labels"], None, missing)
    finding = _once_per_column(
        state,
        "elkg_label_finding",
        activity_column,
        lambda: logic.read_label_variants(df, activity_column),
        _LABEL_ANSWERS,
    )

    def body() -> dict:
        """The activity-name controls; returns their config arguments."""
        merge_case = None
        if finding.empty:
            with finding_block("labels-none", "done", "Nothing to merge"):
                row_note(logic.NO_LABEL_VARIANTS)
        if finding.whitespace:
            with finding_block("labels-blanks", "done", "Merged without asking"):
                row_note(logic.whitespace_note(finding))
        if finding.case:
            with finding_block("labels-case", "choice", "Upper and lower case"):
                row_note(logic.case_note(finding))
                ticked = []
                for i, variant in enumerate(finding.case):
                    key = f"{_CASE_MERGE_KEY}__{i}"
                    _seed(key, False)
                    ticked.append(
                        st.checkbox(
                            logic.markdown_escape(logic.case_merge_label(variant)),
                            key=key,
                        )
                    )
                merge_case = logic.case_merge_choice(finding.case, ticked)
        return {"merge_case_variants": merge_case}

    return _Check(logic.CHECK_NAMES["labels"], "choice" if finding.case else "done", body)


#: Widget keys of the check on duplicates and gaps, reset for new columns.
_CLEANING_ANSWERS = ("w_prep_dropdups", "w_prep_resource_placeholders")

#: Name of that check: its tab, and where the backend's warnings point to.
_CLEANING_NAME = logic.CHECK_NAMES["cleaning"]


def _cleaning_check(state: State, df, roles: dict) -> _Check:
    """Duplicates, resource placeholders and gaps, each shown only where the log has it.

    Duplicates are asked and kept by default, because nearly all are real
    repetitions behind coarse timestamps. Placeholders are looked for in the resource
    column only and treated as missing by default. Events without case,
    activity or timestamp are removed and empty rows skipped without asking.
    """
    defaults = {"drop_duplicate_events": False, "resource_placeholders_as_missing": True}
    mandatory = (roles["case"], roles["activity"], roles["timestamp"])
    if not all(column is not None and column in df.columns for column in mandatory):

        def missing() -> dict:
            """The controls without the mandatory columns."""
            st.caption("First choose the columns for case ID, activity and timestamp.")
            return defaults

        return _Check(_CLEANING_NAME, None, missing)
    resource = roles["resource"] if roles["resource"] in df.columns else None
    finding = _once_per_column(
        state,
        "elkg_cleaning_finding",
        (*mandatory, resource),
        lambda: logic.read_cleaning_findings(
            df, case=mandatory[0], activity=mandatory[1], timestamp=mandatory[2], resource=resource
        ),
        _CLEANING_ANSWERS,
    )

    def body() -> dict:
        """One block per finding: what is removed anyway, then each choice."""
        arguments = dict(defaults)
        note = logic.cleaning_note(finding)
        if note:
            title = "Nothing to remove" if finding.empty else "Removed without asking"
            with finding_block("cleaning-removed", "done", title):
                row_note(note)
        if finding.duplicates.n:
            with finding_block("cleaning-duplicates", "choice", "Duplicate events"):
                row_note(logic.duplicates_note(finding))
                _seed("w_prep_dropdups", False)
                arguments["drop_duplicate_events"] = st.checkbox(
                    logic.DUPLICATES_LABEL, key="w_prep_dropdups", help=logic.duplicates_help(finding)
                )
        if finding.placeholders:
            with finding_block("cleaning-placeholders", "choice", "Placeholders as the resource"):
                row_note(logic.placeholder_note(finding))
                _seed("w_prep_resource_placeholders", True)
                arguments["resource_placeholders_as_missing"] = st.checkbox(
                    logic.PLACEHOLDERS_LABEL,
                    key="w_prep_resource_placeholders",
                    help=logic.placeholder_help(finding),
                )
        return arguments

    status = "choice" if finding.duplicates.n or finding.placeholders else "done"
    return _Check(_CLEANING_NAME, status, body)


def _checks(state: State, df, roles: dict) -> dict:
    """The four checks of the log as tabs; returns their config arguments.

    One check in view at a time: with a row per check, all of them could be
    open at once, which is too much on one screen. Every tab is drawn, only
    one is shown, so each control still returns its value on every run.
    """
    checks = [
        _timestamp_check(state, df, roles["timestamp"]),
        _filter_check(state, df, roles),
        _label_check(state, df, roles["activity"]),
        _cleaning_check(state, df, roles),
    ]
    arguments: dict = {}
    for tab, check in zip(check_tabs([(c.name, c.status) for c in checks]), checks):
        with tab:
            arguments.update(check.body())
    return arguments


# ---------------------------------------------------------------------------
# Run and results
# ---------------------------------------------------------------------------
def _run_block(state: State, df, config, role_errors: list[str]) -> None:
    """The run button, guarded by the fingerprint check."""
    fp = logic.fingerprint(state["elkg_upload_token"], repr(config))
    state["elkg_prep_seen_fp"] = fp
    if state["elkg_prep_result"] is not None and state["elkg_prep_fp"] != fp:
        st.warning(
            "Settings changed. The result below is out of date. Please run again."
        )
    if st.button(
        "Run preprocessing",
        key="btn_prep_run",
        type="primary",
        disabled=bool(role_errors),
    ):
        if fp == state["elkg_prep_fp"] and state["elkg_prep_result"] is not None:
            st.info("The result is up to date, nothing to do.")
        else:
            try:
                with st.spinner("Preprocessing …"):
                    result = preprocess(df, config)
            except (LoaderError, SchemaError) as exc:
                st.error(f"The preprocessing failed: {exc}")
            except Exception as exc:
                show_unexpected(exc, "during the preprocessing")
            else:
                state["elkg_prep_result"] = result
                state["elkg_prep_config"] = config
                state["elkg_prep_fp"] = fp
                state_mod.invalidate_from(state, state_mod.STEP_MAPPING)
                request_scroll(state, "result")
                st.rerun()


def _decimal(value: float) -> str:
    """Two decimals: ``1.33``."""
    return f"{value:.2f}"


def _quality_messages(before, after, warnings: list[str]) -> None:
    """Everything that changes how the reports below should be read."""
    if after.n_events == 0:
        st.error(
            f"The preprocessing discarded all {_fmt_int(before.n_events)} events, "
            "so no graph can be built. A common cause: a wrongly assigned column, "
            "such as a case ID or activity column that is empty in every row. The "
            "list “What the preprocessing did” below shows which step removed how "
            "many events."
        )
    elif after.is_flat():
        st.warning(
            f"Only {_decimal(after.avg_events_per_case)} events per case. This table "
            "holds practically no sequences. Mostly the wrong column is then chosen "
            "as the case ID, or it is a table of master data instead of events. The "
            "graph would have no directly-follows edges."
        )
    elif after.is_sparse():
        st.warning(
            f"Only {_decimal(after.avg_events_per_case)} events per case, so very little "
            "sequence for very many cases. The graph gets large (every case brings "
            "nodes of its own), but the process model behind it stays thin. Worth "
            "a second look at the choice of the case ID column."
        )
    elif after.activities_look_like_ids():
        st.warning(
            f"{_fmt_int(after.n_activities)} different activities in "
            f"{_fmt_int(after.n_events)} events. That looks like a number or an "
            "identifier, not like tasks: every activity would get a node of its "
            "own, and the directly-follows edges between activities would describe "
            "no process. Please choose the column with the tasks under “Which "
            "column is which”."
        )
    elif after.resources_outnumber_cases():
        st.warning(
            f"{_fmt_int(after.n_resources)} different resources, but only "
            f"{_fmt_int(after.n_cases)} cases. Usually it is the other way round: "
            "few people handle many cases. Case ID and resource are probably "
            "swapped. Please check the columns under “Which column is which”."
        )
    elif after.is_long():
        st.warning(
            f"{_fmt_int(round(after.avg_events_per_case))} events per case on "
            "average. Sequences that long are rare. Mostly the case ID column lumps "
            "many cases together (a person, a system, a site). Worth a second "
            "look at the choice of the case ID column."
        )
    # Things that went through but may be a misreading. Shown before the
    # reports, because each one changes how the numbers should be read.
    for warning in warnings:
        st.warning(warning)


def _delta(after: int, before: int):
    """Metric delta with a comma between thousands, or none if unchanged."""
    change = after - before
    return f"{change:+,}" if change else None


def _metric(column, label: str, after: int, before: int) -> None:
    """One figure of the result with its change, in grey: fewer events after
    a filter is what the user asked for, not an alarm, and the lines under the
    figures say where each change comes from."""
    column.metric(label, _fmt_int(after), delta=_delta(after, before), delta_color="off")


def _case_shape(state: State, df) -> Optional[logic.CaseShape]:
    """How the cases begin, end and how long they are, once per preprocessing result."""
    cached = state["elkg_case_shape"]
    if cached is None or cached[0] != state["elkg_prep_fp"]:
        cached = (state["elkg_prep_fp"], logic.case_shape(df))
        state["elkg_case_shape"] = cached
    return cached[1]


def _render_results(state: State) -> None:
    """What the run did and what the log looks like now.

    The four metrics and one line of further figures are the log as it goes
    into the mapping; the action list says why the numbers moved. The full
    before/after report and the data sit in expanders: there for anyone who
    checks, not in the way of anyone who reads.
    """
    result = state["elkg_prep_result"]
    if result is None:
        return
    before, after = result.report_before, result.report_after
    with section("result", RESULT_MARK):
        m1, m2, m3, m4 = st.columns(4)
        _metric(m1, "Events", after.n_events, before.n_events)
        _metric(m2, "Cases", after.n_cases, before.n_cases)
        _metric(m3, "Activities", after.n_activities, before.n_activities)
        _metric(m4, "Variants", after.n_variants, before.n_variants)
        changes = logic.figure_changes(before, after, result.removals, result.merged_activities)
        if changes:
            st.markdown("**Why the figures changed**")
            for i, line in enumerate(changes):
                result_line(f"change-{i}", "info", logic.markdown_escape(line))
        shape = _case_shape(state, result.df)
        st.markdown("**The log at a glance**")
        plain_table(logic.log_glance(after, shape, tie_note(after)))

        _quality_messages(before, after, result.warnings)
        for i, line in enumerate(logic.displaced_lines(result.renamed_columns)):
            result_line(f"displaced-{i}", "info", logic.markdown_escape(line))

        lines = logic.action_lines(result.actions_log, result.renamed_columns)
        with st.expander(f"What the preprocessing did ({plural(len(lines), 'step')})"):
            st.markdown("\n".join(f"- {logic.markdown_escape(a)}" for a in lines))

        with st.expander("All figures, before and after preprocessing"):
            st.caption(
                "“Before preprocessing” is measured after the column roles are applied, "
                "so already with the chosen roles, but before any event was removed. "
                "Its time span is read the way the tool reads the timestamps."
            )
            rows = logic.report_table(before, after, result.names_in_file)
            plain_table([tuple(row.values()) for row in rows], tuple(rows[0]))
        with st.expander("Preview: the first 50 rows"):
            st.dataframe(result.df.head(50))


# ---------------------------------------------------------------------------
# Step 2: Preprocessing
# ---------------------------------------------------------------------------
def render_preprocessing(state: State) -> None:
    """Step 2: assign the column roles, answer the checks, run the preprocessing."""
    df = state["elkg_raw_df"]
    # The step bar in the band names the step, so the first part comes first.
    with part(
        "roles", "Which column is which",
        "The tool has filled in what it recognised. Correct a column, or choose one where it found none.",
    ):
        # What the icons mean, right above the first of them: the column
        # roles carry them, and so do the checks further down.
        findings_legend()
        roles, role_errors = _column_roles(df)
    with part(
        "settings", "What the tool found in the log",
        "Four checks, one tab each: click a name to switch. A question needs your "
        "answer, the rest can stay as it is.",
    ):
        config = logic.build_preprocessing_config(**roles, **_checks(state, df, roles))
    pattern_errors = []
    if config.activity_keep_pattern is not None and activity_pattern_problem(config.activity_keep_pattern):
        pattern_errors = ["Please correct the regular expression under Filters first."]
    with actions():
        _run_block(state, df, config, role_errors + pattern_errors)
        missing = logic.missing_roles(roles["case"], roles["activity"], roles["timestamp"])
        if missing:
            st.caption(logic.missing_roles_note(missing))
        for message in pattern_errors:
            st.caption(message)
    _render_results(state)
