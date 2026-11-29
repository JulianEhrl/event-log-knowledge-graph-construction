"""Step 4: write the graph, and whatever should go next to it, to disk.

Writes the graph the mapping step built, exactly as configured there; a
different structure is a different mapping run, never a silent re-map here.
Optionally writes the event log as CSV, the vocabulary and a report of the
run beside the graph. Run on this computer, the files go straight to the
Downloads folder or a chosen path; run on a server, the result offers one
download button per file. The command line that repeats the run appears only
at the end of the report, not on the page.
If the mapping step wrote the graph straight into a file (file mode), that
file is the export, and this step only adds the companions.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

import streamlit as st
from elkg.cli import command_tokens, format_command
from elkg.preprocessing.schema import RESOURCE_COLUMN
from elkg.export import (
    ExportConfig,
    ExportError,
    export_graph,
    export_log,
    export_ontology,
    export_report,
)
from .. import logic
from .. import state as state_mod
from ..state import State

from .widgets import (
    _MEMORY_HINT,
    request_scroll,
    _fmt_decimal,
    _fmt_int,
    _seed,
    RESULT_MARK,
    actions,
    part,
    result_line,
    section,
    show_unexpected,
    stale_warnings,
)


# ---------------------------------------------------------------------------
# Option blocks
# ---------------------------------------------------------------------------
def _seed_export_path(state: State) -> None:
    """Default the output path to the loaded log, once per log.

    A path typed for this log survives reruns and navigation; loading another
    log puts that log's default back. Seeding it only once per session would
    keep the first log's path, and the graph of a second log would go to
    ``exports/<first log>.ttl``, over the first one.
    """
    seeded_for = "w_export_path__seeded_for"
    token = state["elkg_upload_token"]
    if state.get(seeded_for) != token:
        state["w_export_path"] = logic.default_export_path(state["elkg_source_name"])
        state["w_export_name"] = logic.default_export_name(state["elkg_source_name"])
        state[seeded_for] = token
    state.setdefault("w_export_name", logic.default_export_name(state["elkg_source_name"]))


#: Where the files go, when the tool runs on this computer.
_TO_DOWNLOADS = "downloads"
_TO_FOLDER = "folder"
_WHERE_LABELS = {_TO_DOWNLOADS: "Your Downloads folder", _TO_FOLDER: "Another folder"}


def _on_this_computer() -> bool:
    """Whether the browser shows the tool from this computer (see
    :func:`logic.is_local_url`)."""
    try:
        return logic.is_local_url(st.context.url)
    except Exception:  # noqa: BLE001 - no context, as in tests: not local
        return False


def _target_input(state: State) -> str:
    """Where the graph goes, as a path; it is written as Turtle.

    On this computer the user's Downloads folder is one click: the files are
    written there directly, nothing goes through another folder or the
    browser. Hosted, only a path on the server is possible, and the files
    reach the user through the download buttons of the result.
    """
    _seed_export_path(state)
    downloads = logic.downloads_folder() if _on_this_computer() else None
    if downloads is not None:
        _seed("w_export_where", _TO_DOWNLOADS)
        where = st.radio(
            "Save the files to",
            list(_WHERE_LABELS),
            format_func=_WHERE_LABELS.get,
            key="w_export_where",
            horizontal=True,
        )
        if where == _TO_DOWNLOADS:
            name = st.text_input(
                "File name (.ttl)",
                key="w_export_name",
                help="The graph goes into your Downloads folder under this name. "
                "An existing file is replaced.",
            )
            problem = logic.file_name_problem(name)
            if problem:
                st.error(problem)
                return ""
            path_text = str(downloads / name.strip())
            _written_to(path_text)
            return path_text
    path_text = st.text_input(
        "File path (.ttl)",
        key="w_export_path",
        help=(
            "A path that starts with neither / nor ~ lies in the tool's folder, "
            "~/Downloads/… in your Downloads folder. Missing folders are created, "
            "an existing file is replaced."
        ),
    )
    problem = logic.export_path_problem(path_text)
    if problem:
        st.error(problem)
        return ""
    _written_to(path_text)
    return path_text


def _written_to(path_text: str) -> None:
    """Where the graph lands, and whether that replaces a file."""
    target = logic.written_to(path_text)
    replaces = " (replaces the file there)" if Path(target).is_file() else ""
    st.caption(f"Will be written to `{target}`{replaces}")


def _companion_log_checkbox(path_text: str) -> bool:
    """Offer to write the preprocessed table next to the graph."""
    with_log = st.checkbox(
        "Write the event log as CSV next to it",
        key="w_export_log",
        help="The preprocessed log as a table, for tools that need it beside the graph.",
    )
    if with_log and path_text.strip():
        st.caption(f"Additional file: `{logic.companion_log_path(path_text.strip())}`")
    return with_log


def _ontology_checkbox(path_text: str) -> bool:
    """Offer to write the ELKG vocabulary next to the graph, off by default.

    What goes beside the graph is the user's choice. The vocabulary is never
    merged into the graph, where its schema nodes would get hundreds of
    thousands of incoming edges and skew every graph analysis.
    """
    with_vocab = st.checkbox(
        "Write the ontology (vocab.ttl) next to it",
        key="w_export_vocab",
        help="What the classes and properties of the graph mean. The same file for every graph.",
    )
    if with_vocab and path_text.strip():
        st.caption(f"Additional file: `{logic.ontology_path(path_text.strip())}`")
    return with_vocab


def _report_checkbox(path_text: str) -> bool:
    """Offer to write what the run did beside the graph. Off by default."""
    with_report = st.checkbox(
        "Write a report (.md) next to it",
        key="w_export_report",
        help=(
            "What the preprocessing and the mapping did, with their figures and "
            "the command line that repeats the run."
        ),
    )
    if with_report and path_text.strip():
        st.caption(f"Additional file: `{logic.report_path(path_text.strip())}`")
    return with_report


# ---------------------------------------------------------------------------
# Run and results
# ---------------------------------------------------------------------------
def _short_iris(state: State) -> Optional[str]:
    """The base to write short IRIs under, as set in step 3, or ``None``.

    The base the graph was minted with, not the field's current value."""
    if not state.get("w_map_short_iris") or state["elkg_map_settings"] is None:
        return None
    return state["elkg_map_settings"]["base"]


def _command(state: State, graph_path: str, *, stream: bool, with_log: bool, with_vocab: bool) -> Optional[str]:
    """The command line that repeats this run, for the end of the report, or
    ``None`` where the CLI cannot say what the GUI did (see
    :func:`elkg.cli.command_tokens`)."""
    config = state["elkg_prep_config"]
    options = state["elkg_map_options"]
    settings = state["elkg_map_settings"]
    source = state["elkg_source_path"]
    if None in (config, options, settings, source):
        return None
    try:
        return _command_text(
            state, graph_path, config, options, settings, source, stream=stream,
            with_log=with_log, with_vocab=with_vocab,
        )
    except Exception:  # never let the extra line stop an export
        return None


def _command_text(
    state: State, graph_path: str, config, options, settings, source, *, stream: bool,
    with_log: bool, with_vocab: bool,
) -> Optional[str]:
    """The command line that repeats this run, or ``None`` if there is none."""
    csv_format = state["elkg_csv_format"]
    if csv_format is not None and csv_format.chosen:
        # Step 1 read the file with this separator; the CLI reads it itself.
        config = replace(config, csv_sep=csv_format.separator)
    tokens = command_tokens(
        str(source),
        config,
        options,
        out=graph_path,
        base=settings["base"],
        dropped=settings["dropped"],
        stream=stream,
        no_resource=RESOURCE_COLUMN not in state["elkg_prep_result"].df.columns,
        log_csv=logic.companion_log_path(graph_path) if with_log else None,
        report=logic.report_path(graph_path),
        ontology=logic.ontology_path(graph_path) if with_vocab else None,
        short_iris=not stream and _short_iris(state) is not None,
    )
    return format_command(["python", "-m", "elkg", *tokens]) if tokens else None


def _run_block(
    state: State,
    path_text: str,
    with_log: bool,
    with_vocab: bool,
    with_report: bool,
    written=None,
) -> None:
    """The export button, guarded by the fingerprint check.

    In file mode the mapping step wrote the N-Triples file already
    (``export_streamed``, its result is ``written``): the button then only
    adds what goes beside the graph and marks the export done, and the report
    is read back from the file, line by line, since the graph was never in
    memory.
    """
    streamed = written is not None
    target = str(written.path) if streamed else path_text.strip()
    short_iris = None if streamed else _short_iris(state)
    fp = logic.fingerprint(
        state["elkg_map_fp"],
        "file" if streamed else target,
        str(with_log),
        str(with_vocab),
        str(with_report),
        str(short_iris),
    )
    result = state["elkg_export_result"]
    if result is not None and state["elkg_export_fp"] != fp:
        st.warning("Settings changed. The export below is out of date. Please run again.")
    label = "Export"
    if streamed:
        label = "Write the additional files" if with_log or with_vocab or with_report else "Finish"
    clash = logic.companion_clash(
        state["elkg_source_path"],
        target,
        with_log=with_log,
        with_vocab=with_vocab,
        with_report=with_report,
    )
    if clash:
        st.error(clash)
    if not st.button(
        label, key="btn_export_run", type="primary", disabled=not target or bool(clash)
    ):
        return
    if fp == state["elkg_export_fp"] and result is not None and _files_still_there(state):
        st.info("The export is up to date, nothing to do.")
        return
    if streamed and not written.path.is_file():
        st.error(
            f"The file {written.path.name} no longer exists. Please run the "
            "mapping again."
        )
        return
    try:
        # One spinner per file: a status box would offer to open, but holds
        # nothing to show.
        new_result = written
        if not streamed:
            with st.spinner("Writing the graph file (on large logs up to about a minute) …"):
                new_result = export_graph(
                    state["elkg_map_result"], target, config=ExportConfig(short_iris=short_iris)
                )
        new_log_result = None
        if with_log:
            with st.spinner("Writing the event log as CSV …"):
                new_log_result = export_log(
                    state["elkg_prep_result"].df, logic.companion_log_path(target)
                )
        new_vocab_path = None
        if with_vocab:
            with st.spinner("Writing the ontology …"):
                new_vocab_path = export_ontology(logic.ontology_path(target))
        new_report_path = None
        if with_report:
            command = _command(
                state, target, stream=streamed, with_log=with_log, with_vocab=with_vocab
            )
            waiting = "Writing the report (reads the file once) …" if streamed else "Writing the report …"
            with st.spinner(waiting):
                new_report_path = export_report(
                    written.path if streamed else state["elkg_map_result"],
                    logic.report_path(target),
                    title=state["elkg_source_name"],
                    preprocessing=state["elkg_prep_result"],
                    command=command,
                    checks=() if streamed else state.get("elkg_map_checks") or (),
                )
    except ExportError as exc:
        st.error(f"The export failed: {exc}")
    except MemoryError:
        st.error(_MEMORY_HINT)
    except Exception as exc:
        show_unexpected(exc, "during the export")
    else:
        state["elkg_export_result"] = new_result
        state["elkg_log_export_result"] = new_log_result
        state["elkg_vocab_export_path"] = new_vocab_path
        state["elkg_report_export_path"] = new_report_path
        state["elkg_export_fp"] = fp
        request_scroll(state, "result")
        st.rerun()


def _render_results(state: State) -> None:
    """Show the figures of the export and where the files went.

    The download buttons appear only when the tool runs on a server. The full
    log of every step is not repeated here; each part of it is shown at its own
    step (and in the report, if ticked).
    """
    result = state["elkg_export_result"]
    if result is None:
        return
    with section("result", RESULT_MARK):
        m1, m2, m3 = st.columns(3)
        m1.metric("Triples", _fmt_int(result.n_triples))
        m2.metric("File size", logic.human_size(result.file_size_bytes))
        # In file mode the file was written while mapping: its time is the run's.
        streamed = state["elkg_map_file"] is not None
        m3.metric(
            "Duration (with mapping)" if streamed else "Duration", f"{_fmt_decimal(result.duration_s)} s"
        )
        result_line("graph", "check_circle", f"Graph written to `{result.path}`.")

        log_result = state["elkg_log_export_result"]
        if log_result is not None:
            result_line(
                "log", "check_circle",
                f"Event log written next to it: `{Path(log_result.path).name}` "
                f"({_fmt_int(log_result.n_events)} events, "
                f"{logic.human_size(log_result.file_size_bytes)}).",
            )
        vocab_path = state["elkg_vocab_export_path"]
        if vocab_path is not None:
            result_line("vocab", "check_circle", f"Ontology written next to it: `{Path(vocab_path).name}`.")
        report_path = state["elkg_report_export_path"]
        if report_path is not None:
            result_line("report", "check_circle", f"Report written next to it: `{Path(report_path).name}`.")
        if not _on_this_computer():
            _render_downloads(state, result, log_result)


#: Media type per file ending, for the download buttons.
_MIME_TYPES = {
    ".ttl": "text/turtle",
    ".nt": "application/n-triples",
    ".gz": "application/gzip",
    ".csv": "text/csv",
    ".md": "text/markdown",
}


def _render_downloads(state: State, result, log_result) -> None:
    """One download button per file the export wrote, shown only when the
    tool runs on a server.

    The files land on the disk of the machine the tool runs on. On a server,
    only these buttons bring them to the user. On the user's own computer they
    are already where the user chose (the Downloads folder by default), so a
    second step called "download" beside "export" would only raise the
    question what the difference is. Every file gets a button, not only the
    graph: otherwise the report, the CSV and the vocabulary would lie where
    nobody online can reach them.
    """
    st.caption("The tool runs on a server. These buttons save the files on your computer.")
    written = [("dl_export", result.path)]
    if log_result is not None:
        written.append(("dl_export_log", log_result.path))
    for key, state_key in (("dl_export_report", "elkg_report_export_path"),
                           ("dl_export_vocab", "elkg_vocab_export_path")):
        if state[state_key] is not None:
            written.append((key, Path(state[state_key])))
    with st.container(horizontal=True, gap="small"):
        for key, path in written:
            _download_button(Path(path), key)


def _download_button(path: Path, key: str) -> None:
    """Download button for one written file, or why it is not offered."""
    if not path.is_file():
        st.info(f"The file {path.name} no longer exists. Please export again.")
        return
    size = path.stat().st_size
    if not logic.should_offer_download(size):
        st.info(
            f"{path.name} is {logic.human_size(size)}, too large to download "
            f"through the browser. It is at `{path.expanduser().absolute()}`"
        )
        return
    st.download_button(
        f"Download {path.name}",
        data=path.read_bytes(),
        file_name=path.name,
        mime=_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream"),
        key=key,
        on_click="ignore",
    )


# ---------------------------------------------------------------------------
# Step 4: Export
# ---------------------------------------------------------------------------
def _files_still_there(state: State) -> bool:
    """Whether every file of the last export is still on disk.

    The same settings make the same files, so a second click usually has
    nothing to do. A file deleted in the meantime is the exception: then the
    click writes them again (or, in file mode, says the graph is gone).
    """
    log_result = state["elkg_log_export_result"]
    paths = [
        state["elkg_export_result"].path,
        log_result.path if log_result is not None else None,
        state["elkg_vocab_export_path"],
        state["elkg_report_export_path"],
    ]
    return all(Path(path).is_file() for path in paths if path is not None)


def render_export(state: State) -> None:
    """Step 4: choose where the graph goes and what goes next to it, then export.

    If the mapping already wrote the N-Triples file (file mode), only the
    companion files are left to choose.
    """
    stale_warnings(state, below=state_mod.STEP_EXPORT)
    written = state["elkg_map_file"]
    if written is not None:
        _render_streamed_export(state, written)
        return
    with part("target", "Where the graph is saved"):
        path_text = _target_input(state)
        if _short_iris(state) is not None:
            st.caption(
                "With short IRIs (prefixes and @base), as set in step 3 under the base IRI."
            )
    with part("companions", "What goes next to the graph", "All of this is optional."):
        with_log = _companion_log_checkbox(path_text)
        with_vocab = _ontology_checkbox(path_text)
        with_report = _report_checkbox(path_text)
    with actions():
        _run_block(state, path_text, with_log, with_vocab, with_report)
    _render_results(state)


def _render_streamed_export(state: State, written) -> None:
    """Step 4 in file mode: the graph file exists, only its companions are open."""
    graph_path = str(written.path)
    with part("target", "What goes next to the graph"):
        st.markdown(
            f"The mapping wrote the graph straight to `{graph_path}` "
            f"({logic.human_size(written.file_size_bytes)}, "
            f"{_fmt_int(written.n_triples)} triples)."
        )
        st.caption(
            "Another file or gzip is set in the mapping step under “Where the graph goes”. "
            "Here you add what belongs next to the graph."
        )
        with_log = _companion_log_checkbox(graph_path)
        with_vocab = _ontology_checkbox(graph_path)
        with_report = _report_checkbox(graph_path)
    with actions():
        _run_block(state, graph_path, with_log, with_vocab, with_report, written=written)
    _render_results(state)
