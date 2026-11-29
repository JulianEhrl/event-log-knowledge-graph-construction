"""The wizard's memory: what has been computed, and which step may run next.

Pure functions over a ``MutableMapping``, which is ``st.session_state`` at
runtime and a plain dict in tests. Pipeline keys are prefixed ``elkg_`` and
belong here, widget keys ``w_`` belong to the step modules. Which steps are
unlocked is derived from the artifacts that exist rather than stored, so the
wizard cannot contradict itself after an invalidation.
"""

from __future__ import annotations

from typing import Any, MutableMapping

State = MutableMapping[str, Any]

STEP_UPLOAD = 1
STEP_PREPROCESSING = 2
STEP_MAPPING = 3
STEP_EXPORT = 4

_DEFAULTS: dict[str, Any] = {
    "elkg_step": STEP_UPLOAD,
    # Hand-over from the log list's callback to the next run, which loads the
    # picked file (st.rerun does nothing inside a callback). Read once, popped.
    "elkg_load_pending": None,
    # The key of a section a run just filled ("section-result"): the next run
    # of the script scrolls it into view (chrome.render_pending_scroll), once.
    "elkg_scroll_to": None,
    # Source (set together via set_source)
    "elkg_source_path": None,
    "elkg_source_name": None,
    # How a CSV source was read (logic.CsvFormat); None for any other log.
    "elkg_csv_format": None,
    "elkg_upload_token": None,  # identity hash of the loaded source
    "elkg_raw_df": None,
    # A CSV that failed to load with a detected separator, kept so step 1 can
    # offer the separators its header splits into: path, name, token, message.
    "elkg_csv_retry": None,
    # How the chosen timestamp column reads, as (upload token, column,
    # TimestampReading): deciding day/month order scans the whole column, too
    # slow for every rerun. A new source or column simply misses the cache.
    "elkg_ts_reading": None,
    # The other timestamp columns that could order the events (they vary
    # within a case), as (upload token, "case|timestamp", columns).
    "elkg_ts_alternatives": None,
    # What the filter section can offer, as (upload token, activity column,
    # FilterFinding); same reason, the prefix count reads the whole column.
    "elkg_filter_finding": None,
    # Loops in the process map with and without the lifecycle filter, as
    # (upload token, "case|activity|timestamp", LifecycleLoops or None).
    "elkg_lifecycle_loops": None,
    # Spelling variants of the activity names, as (upload token, activity
    # column, LabelFinding); grouping every label is too slow for each rerun.
    "elkg_label_finding": None,
    # Duplicates, resource placeholders and gaps, as (upload token, the four
    # role columns, CleaningFinding); comparing every row is too slow as well.
    "elkg_cleaning_finding": None,
    # Step results + the fingerprint each was computed with
    "elkg_prep_fp": None,
    # The fingerprint of the settings step 2 (and below, step 3) showed when
    # it was last drawn. A step's settings exist only on that step, so this is
    # what the user set, even from another step; it differs from elkg_prep_fp
    # when a setting changed and the step has not run again.
    "elkg_prep_seen_fp": None,
    "elkg_prep_result": None,
    # The PreprocessingConfig elkg_prep_result was made with, for the command
    # line that repeats the run (written into the report, not shown on a page).
    "elkg_prep_config": None,
    # How the cases of elkg_prep_result begin, end and last, as (prep_fp,
    # CaseShape): sorting the whole log is too slow for every rerun.
    "elkg_case_shape": None,
    # No mapping document is kept: the mapping step regenerates it from its
    # widgets on every rerun, and nobody edits it.
    # Mapping preview, derived from elkg_prep_result: the example cases as
    # (prep_fp, cases), and the drawings as {fingerprint: (kind, text)}.
    "elkg_preview_cases": None,
    "elkg_preview_graphs": None,
    # The cases the preview shows with their sizes, as ((prep_fp, case,
    # n_cases), [(case, events)]): they cap the events field.
    "elkg_preview_shown": None,
    # The graph schema's last two GraphOptions and the number of changes, as
    # (prep_fp, before, after, n), so it can fade in what the last one changed.
    "elkg_blueprint_options": None,
    # Generated mapping documents by fingerprint of what they depend on.
    "elkg_generated_docs": None,
    # What the size estimates read from the preprocessed log, as (prep_fp,
    # LogFigures): each column counted once.
    "elkg_log_figures": None,
    # Per setting and example case, the Turtle lines shown under each form.
    "elkg_value_lines": None,
    # The preview being drawn in the background ({fingerprint: Future}), and
    # the last drawing shown, kept faded while the next one is drawn.
    "elkg_preview_jobs": None,
    "elkg_preview_last": None,
    "elkg_map_fp": None,
    "elkg_map_seen_fp": None,
    "elkg_map_result": None,
    # The figures of the mapped graph beside those of the log (GraphCheck),
    # counted once after a run with the graph in memory.
    "elkg_map_checks": None,
    # The GraphOptions elkg_map_result was built with, for the sidebar summary.
    "elkg_map_options": None,
    # Base IRI and the attribute columns left out, of the same run.
    "elkg_map_settings": None,
    # File mode only: the ExportResult of the N-Triples file the mapping run
    # wrote (elkg_map_result is then a StreamResult, with no graph in memory).
    "elkg_map_file": None,
    # The mapping run under way as (thread, stop event), None once it ended
    # on its page; the thread of the last run, so that a new run waits until
    # a stopped one has ended; and whether the last run was stopped (by its
    # button or any other click) before it ended.
    "elkg_map_run": None,
    "elkg_map_worker": None,
    "elkg_map_stopped": False,
    "elkg_export_fp": None,
    # None = not exported yet; otherwise the ExportResult of the graph.
    "elkg_export_result": None,
    # LogExportResult of the companion CSV, or None if it was not requested.
    "elkg_log_export_result": None,
    # Path of the vocabulary written beside the graph, or None if not requested.
    "elkg_vocab_export_path": None,
    # Path of the report (preprocessing + graph) beside the graph, or None.
    "elkg_report_export_path": None,
}


def init_state(state: State) -> None:
    """Populate missing keys with defaults; existing values are kept."""
    for key, value in _DEFAULTS.items():
        state.setdefault(key, value)


def reset_state(state: State) -> None:
    """Return the wizard to its starting point.

    Widget values go too, so a second log starts from clean defaults instead of
    inheriting the first log's columns, filters and paths.
    """
    for key in [k for k in state if str(k).startswith(("elkg_", "w_"))]:
        del state[key]
    init_state(state)


def allowed_steps(state: State) -> list[int]:
    """Steps the user may open, derived from which artifacts exist."""
    steps = [STEP_UPLOAD]
    if state.get("elkg_raw_df") is not None:
        steps.append(STEP_PREPROCESSING)
        if state.get("elkg_prep_result") is not None:
            steps.append(STEP_MAPPING)
            if state.get("elkg_map_result") is not None:
                steps.append(STEP_EXPORT)
    return steps


def step_status(state: State) -> dict[int, str]:
    """How each step shows in the step bar: ``done``, ``open`` or ``locked``.

    ``done`` means the step's result exists, ``open`` that the step may be
    opened but has not run, ``locked`` that its input is missing. The current
    step is not a status of its own; it is marked separately.
    """
    allowed = allowed_steps(state)
    done = {
        STEP_UPLOAD: state.get("elkg_raw_df") is not None,
        STEP_PREPROCESSING: state.get("elkg_prep_result") is not None,
        STEP_MAPPING: state.get("elkg_map_result") is not None,
        STEP_EXPORT: state.get("elkg_export_result") is not None,
    }
    return {
        step: "locked" if step not in allowed else "done" if done[step] else "open"
        for step in done
    }


def stale_steps(state: State) -> list[int]:
    """Steps 2 and 3 when their result no longer matches their settings.

    Each step shows its own warning, but the next steps work on the old
    result without saying so: step 4 would export the graph of the last run.
    """
    stale = []
    for step, result, fp, seen in (
        (STEP_PREPROCESSING, "elkg_prep_result", "elkg_prep_fp", "elkg_prep_seen_fp"),
        (STEP_MAPPING, "elkg_map_result", "elkg_map_fp", "elkg_map_seen_fp"),
    ):
        current = state.get(seen)
        if state.get(result) is not None and current is not None and current != state.get(fp):
            stale.append(step)
    return stale


def go_to_step(state: State, step: int) -> None:
    """Open ``step`` if its input exists; a locked step is ignored.

    Moving never touches a result, so going back to look at an earlier step
    and forward again costs nothing.
    """
    if step in allowed_steps(state):
        state["elkg_step"] = step


def invalidate_results_from(state: State, step: int) -> None:
    """Drop the results/fingerprints of ``step`` and every step below it.

    Leaves the current step alone. Use :func:`invalidate_from` to also move
    the user off a step that lost its input.
    """
    if step <= STEP_PREPROCESSING:
        state["elkg_prep_fp"] = None
        state["elkg_prep_result"] = None
        state["elkg_prep_config"] = None
        state["elkg_case_shape"] = None
    if step <= STEP_MAPPING:
        state["elkg_preview_cases"] = None
        state["elkg_preview_graphs"] = None
        state["elkg_preview_shown"] = None
        state["elkg_generated_docs"] = None
        state["elkg_value_lines"] = None
        state["elkg_preview_jobs"] = None
        state["elkg_preview_last"] = None
        state["elkg_map_fp"] = None
        state["elkg_map_result"] = None
        state["elkg_map_checks"] = None
        state["elkg_map_options"] = None
        state["elkg_map_settings"] = None
        state["elkg_map_file"] = None
    if step <= STEP_EXPORT:
        state["elkg_export_fp"] = None
        state["elkg_export_result"] = None
        state["elkg_log_export_result"] = None
        state["elkg_vocab_export_path"] = None
        state["elkg_report_export_path"] = None


def invalidate_from(state: State, step: int) -> None:
    """Full downstream invalidation: the results, and the user's position.

    Clamps ``elkg_step`` so the user never sits on a step that lost its input.
    """
    invalidate_results_from(state, step)
    state["elkg_step"] = min(state.get("elkg_step", STEP_UPLOAD), max(allowed_steps(state)))


def set_source(
    state: State,
    *,
    path: str,
    name: str,
    csv_format: Any,
    token: str,
    raw_df: Any,
) -> None:
    """Register a freshly loaded event log and invalidate everything downstream."""
    state["elkg_source_path"] = path
    state["elkg_source_name"] = name
    state["elkg_csv_format"] = csv_format
    state["elkg_csv_retry"] = None
    state["elkg_upload_token"] = token
    state["elkg_raw_df"] = raw_df
    invalidate_from(state, STEP_PREPROCESSING)
