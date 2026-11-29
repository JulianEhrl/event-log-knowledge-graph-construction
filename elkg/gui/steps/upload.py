"""Step 1: get an event log into the session.

The log is read from its path on this machine: picked from the list of logs
under ``data/``, or typed and pasted for anything else. A button loads an
example log shipped with the tool while no log is loaded. There is no browser
upload. The tool runs on the machine that holds the logs (it needs Java,
Node.js and ``tools/`` beside it), and an upload would hold the file in
memory, copy it to disk and stop at Streamlit's 200 MB. The log is parsed
once here, and every later step works on the frame this step produced.
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st
from elkg.preprocessing import LoaderError, is_csv
from .. import logic
from .. import state as state_mod
from ..state import State

from .widgets import PLEASE_SELECT, _fmt_int, _seed_select, request_scroll, section, show_unexpected


# Step 1: Upload
# ---------------------------------------------------------------------------
def _load_source(
    state: State, path: Path, name: str, token: str, separator: str | None = None
) -> None:
    """Load an event log into the session; errors stay on this step.

    A CSV that fails although its header splits is kept in ``elkg_csv_retry``:
    :func:`_csv_retry` then says why and offers the separators. Where the
    file's lines show the reason, the message names them
    (:func:`logic.separator_doubt`), because the loader's own message says what
    went wrong inside ("reads as a single column"), not what is odd about the
    data.
    """
    state["elkg_csv_retry"] = None
    try:
        with st.spinner(f"Loading {name} …"):
            df, csv_format = logic.load_log(path, separator)
    except LoaderError as exc:
        if not (is_csv(path) and logic.separator_choices(path)):
            st.error(f"The file could not be loaded: {exc}")
            return
        if separator is None:
            state.pop("w_upload_sep", None)  # a new file: preselect its best split
        doubt = logic.separator_doubt(path, separator)
        state["elkg_csv_retry"] = {
            "path": str(path),
            "name": name,
            "token": token,
            "message": doubt or f"The file could not be loaded: {exc}",
            # A doubt about the detected separator is a question, not a failure.
            "question": doubt is not None and separator is None,
        }
        return
    except Exception as exc:
        show_unexpected(exc, "while loading")
        return
    state_mod.set_source(
        state,
        path=str(path),
        name=name,
        csv_format=csv_format,
        token=logic.fingerprint(token, separator) if separator else token,
        raw_df=df,
    )
    request_scroll(state, "loaded", key="loaded-note")
    st.rerun()  # step indicator and navigation were rendered pre-load


def _csv_retry(state: State) -> None:
    """After a CSV failed to load: the error, and the separators to try instead.

    Only asked here, where detection gave up, so there are no free text fields
    for separator and encoding.
    """
    retry = state["elkg_csv_retry"]
    if retry is None:
        return
    (st.warning if retry["question"] else st.error)(retry["message"])
    path = Path(retry["path"])
    choices = {choice.separator: choice for choice in logic.separator_choices(path)}
    if not choices:
        return
    options = list(choices)
    _seed_select("w_upload_sep", options, options[0])
    st.radio(
        "What separates the columns?",
        options,
        key="w_upload_sep",
        format_func=lambda separator: choices[separator].label,
        help=(
            "The tool only takes a separator if it splits each of the first 20 "
            "lines alike. Shown here is how each one splits the header."
        ),
    )
    if st.button("Load with this separator", key="btn_upload_sep"):
        _load_source(state, path, retry["name"], retry["token"], state["w_upload_sep"])
        st.rerun()  # the failure replaced the message shown above


def _pick_found(state: State, paths: dict[str, Path]) -> None:
    """Selectbox callback: put the picked log into the field and load it."""
    path = paths.get(state["w_upload_found"])
    if path is not None:
        state["w_upload_path"] = str(path)
        state["elkg_load_pending"] = True


def _load_path(state: State, path_text: str) -> None:
    """Load the file at ``path_text`` (``~`` allowed) unless it is already loaded.

    Problems are shown on the page.
    """
    state["elkg_csv_retry"] = None  # a new attempt: the last file's question is moot
    path = Path(path_text.strip()).expanduser()
    if not path_text.strip() or not path.is_file():
        st.error(f"File not found: {path_text.strip() or '(empty)'}")
        return
    token = logic.fingerprint("path", str(path.resolve()), str(path.stat().st_mtime_ns))
    if token == state["elkg_upload_token"]:
        st.info("This file is already loaded.")
    else:
        _load_source(state, path, path.name, token)


def _found_logs(state: State) -> None:
    """The logs under ``data/``, one click each."""
    root = logic.default_log_dir()
    paths = {log.label: log.path for log in logic.find_logs(root)}
    if not paths:
        st.caption(
            f"There are no event logs under `{root}`. Logs placed there appear "
            "here to choose from. Until then, enter the path below."
        )
        return
    options = [PLEASE_SELECT, *paths]
    loaded = state.get("elkg_source_path")
    if loaded and state.get("w_upload_found") in (None, PLEASE_SELECT):
        # loaded through the path field: the list names it too, if it has it
        resolved = Path(loaded).resolve()
        state["w_upload_found"] = next(
            (label for label, path in paths.items() if path.resolve() == resolved), PLEASE_SELECT
        )
    _seed_select("w_upload_found", options, PLEASE_SELECT)
    st.selectbox(
        "Choose a log from the folder data/",
        options,
        key="w_upload_found",
        on_change=_pick_found,
        args=(state, paths),
        help="Every log under data/ in the project folder. Choosing one loads it at once.",
    )


#: Under the button that loads the example log: what it is.
EXAMPLE_NOTE = "A made-up log shipped with the tool: 20 loan applications in one CSV file."


def _example(state: State) -> None:
    """The way in without a log of one's own: one click loads the example log.

    Shown only while no log is loaded, since the question it answers ("no log
    at hand?") is moot afterwards.
    """
    path = logic.EXAMPLE_LOG
    if not path.is_file():
        return
    with st.container(key="example"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("No log at hand?", width="content")
            clicked = st.button("Try the example log", key="btn_example")
        st.caption(EXAMPLE_NOTE)
    if clicked:
        _load_path(state, str(path))


#: What the tool does, for whom, and the four steps in one sentence, under the
#: title while the first step is open. The names of the steps are set in bold,
#: so the sentence points to the step bar right below it.
INTRO = (
    "The tool turns an event log into a knowledge graph in RDF, without mapping "
    "rules written by hand. It is for anyone who needs an event log as a graph, "
    "and no knowledge of RDF is needed. You **load** a log, the tool "
    "**preprocesses** it and asks only where something is open, you **map** it "
    "by choosing what goes into the graph, and you **export** the graph as a file."
)


def render_intro() -> None:
    """Show the sentences under the title that say what the tool does and for whom.

    Shown while the first step is open, in the band at the top of the page.
    """
    with st.container(key="intro"):
        st.markdown(INTRO)


def render_upload(state: State) -> None:
    """Step 1: choose or enter a log path, load it and look at the data."""
    # The one place that asks for something, across the whole column.
    with st.container(key="load-panel"):
        _found_logs(state)
        path_text = st.text_input(
            "Or enter the path to another log file (.xes, .csv, .xml, .zip, also .gz)",
            key="w_upload_path",
            placeholder="e.g. ~/Downloads/BPI_Challenge_2017.xes.gz",
        )
        clicked = st.button("Load", key="btn_load", type="primary")
        if state.pop("elkg_load_pending", False) or clicked:
            _load_path(state, path_text)
        _csv_retry(state)
        df = state["elkg_raw_df"]
        if df is None:
            _example(state)

    if df is None:
        return
    with section("loaded", "Raw data"):
        # The load scrolls only until this line is in view (request_scroll),
        # not to the top of the section: the title stays where there is room.
        with st.container(key="loaded-note"):
            st.success(
                f"Loaded **{state['elkg_source_name']}**: "
                f"{_fmt_int(len(df))} rows, {df.shape[1]} columns"
            )
            csv_format = state["elkg_csv_format"]
            if csv_format is not None:
                st.caption(csv_format.note)
        st.dataframe(df.head(50))
        st.caption("Preview: the first 50 rows (raw data). Next: step 2, Preprocessing.")
