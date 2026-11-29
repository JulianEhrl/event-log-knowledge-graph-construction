"""Widget helpers and the labels more than one step needs.

Streamlit refuses ``value=`` on a widget that has a key, so a default has to be
written into the session state before the widget is created. That is what the
seeding helpers do, including healing a value that no longer fits the current
columns.
"""

from __future__ import annotations

import html
from typing import Optional
import streamlit as st
from elkg.export.report import _ACROSS_COLOUR, _EDGE_COLOUR, _FRAME_COLOUR
from elkg.text import count, decimal, plural
from .. import logic
from .. import state as state_mod


#: Sentinel for mandatory role selectboxes when auto-detection found nothing.
PLEASE_SELECT = "(please choose)"


def show_unexpected(exc: BaseException, while_doing: str) -> None:
    """An error the tool did not expect: one sentence, details folded.

    Known errors (``LoaderError``, ``SchemaError`` …) carry a message written
    for the user and go to ``st.error`` directly. Anything else is almost
    certainly a bug in the tool, and a full-width traceback is not what a user
    should read first. The traceback stays one click away for the bug report.
    """
    st.error(
        f"An unexpected error occurred {while_doing} ({type(exc).__name__}: "
        f"{exc}). This is probably a fault in the tool, not in your data. The "
        "technical details below help to track it down."
    )
    with st.expander("Technical details"):
        st.exception(exc)


def mark(text: str) -> None:
    """A quiet label for what only shows something (CSS ``.elkg-mark`` in ``chrome.py``)."""
    st.markdown(f'<p class="elkg-mark">{html.escape(text)}</p>', unsafe_allow_html=True)


def section(key: str, title: Optional[str] = None):
    """A part of a step that only shows something (raw data, a result): a
    quiet mark, then its content.

    Returns the container to fill with ``with``. Its look is CSS in
    ``chrome.py``, which finds sections by the key prefix ``section-``
    (Streamlit turns a container's key into the class ``st-key-<key>``).
    """
    box = st.container(key=f"section-{key}")
    if title:
        with box:
            mark(title)
    return box


def part(key: str, title: str, hint: Optional[str] = None):
    """A part of a step that sets or asks something: a title that says what it
    is about and, where the title alone does not say what can be done there, a
    sentence under it.

    Returns the container to fill with ``with`` (CSS on the key prefix
    ``part-`` in ``chrome.py``). Space and type alone set the parts apart. They
    carry no numbers, which read like steps that must be taken, although
    nearly everything already has a default. The heading is a paragraph with
    the role of one: Streamlit would hang an anchor link on a real ``h4``.
    """
    box = st.container(key=f"part-{key}")
    heading = f'<p class="elkg-part" role="heading" aria-level="2">{html.escape(title)}</p>'
    if hint:
        heading += f'<p class="elkg-part-hint">{html.escape(hint)}</p>'
    box.markdown(heading, unsafe_allow_html=True)
    return box


def request_scroll(state, section: str, *, key: Optional[str] = None) -> None:
    """Have the next run of the script bring ``section`` (a key given to
    :func:`section`, e.g. ``"result"``) into view (CSS and script in
    ``chrome.render_pending_scroll``): its top goes to the top of the window.

    With ``key``, the container of that key comes into view instead, and the
    page moves only as far as needed (``nearest``). Step 1 uses it for the
    line that confirms the load, so a short page keeps its title in sight.
    """
    state["elkg_scroll_to"] = (key, "nearest") if key else (f"section-{section}", "start")


#: The mark of a run's result section: it reports, nothing there is to set.
#: The tinted panel already says so, so no "(for information)" is added.
RESULT_MARK = "Result"


def stale_warnings(state, *, below: int) -> None:
    """Warn on a step that an earlier one changed and has not run again.

    Every step warns about its own settings; this tells the steps after it,
    which work on the old result without a word otherwise.
    """
    for step in state_mod.stale_steps(state):
        if step < below:
            st.warning(logic.stale_note(step))


def result_line(key: str, icon: str, text: str) -> None:
    """One line of a run's result with its icon, larger and coloured by CSS
    (``line-`` keys in ``chrome.py``): ``check_circle`` green, ``info`` grey."""
    st.container(key=f"line-{key}").markdown(f":material/{icon}: {text}")


def actions():
    """The place of a step's run button (CSS on its key in ``chrome.py``)."""
    return st.container(key="actions")


#: The icon in front of a check's title, by what the row asks of the user.
FINDING_ICONS: dict[str, str] = {
    "done": ":material/check_circle:",
    "choice": ":material/tune:",
    "answer": ":material/help:",
}

#: Under the heading of step 2: what the icons of the column roles and of the
#: checks mean. "decided" covers what the tool assumed and what the user set.
FINDINGS_INTRO = (
    # Em spaces between the three: Markdown would fold plain ones into one.
    # A no-break space after each icon, so that a narrow screen never leaves
    # an icon at the end of a line and its words on the next.
    f"{FINDING_ICONS['done']}\u00a0decided, nothing to do\u2003"
    f"{FINDING_ICONS['choice']}\u00a0optional\u2003"
    f"{FINDING_ICONS['answer']}\u00a0please answer"
)


def status_label(name: str, status: Optional[str]) -> str:
    """``name`` led by the icon of what it asks of the user, if any."""
    icon = FINDING_ICONS.get(status or "")
    return f"{icon} {name}" if icon else name


def check_tabs(checks):
    """The checks of the log as tabs, one in view at a time; ``checks`` are
    ``(name, status)`` pairs.

    Each label is the icon of what the check asks of the user and its name.
    The tab shown first is the first with a question, else the first with a
    choice (``logic.first_open_check``). The browser keeps a tab the user
    opened as long as its label stays the same, so ticking a box in it keeps
    it in view. The container key ``checks`` colours the icons in
    ``chrome.py``; without that style they still differ in shape.
    """
    labels = [status_label(name, status) for name, status in checks]
    first = logic.first_open_check([status for _, status in checks])
    return st.container(key="checks").tabs(labels, default=labels[first])


#: After a finding's title: what it asks of the user, in the legend's words.
_FINDING_ASKS = {"choice": "optional", "answer": "please answer"}


def finding_block(key: str, status: str, title: str):
    """One finding inside a check's tab: the icon of what it asks of the user
    and a title, then what goes into the returned container below them.

    A tab can hold what the tool did without asking next to a choice; as
    blocks of their own, each led by its icon, the one does not read like
    the other. The key ``finding-<key>`` indents the content and colours the
    icon in ``chrome.py``; without that style the icon and the bold title
    still mark each block.
    """
    box = st.container(key=f"finding-{key}")
    asks = _FINDING_ASKS.get(status)
    suffix = f" :gray[{asks}]" if asks else ""
    box.markdown(f"{FINDING_ICONS[status]} **{title}**{suffix}")
    return box


def findings_legend() -> None:
    """What the icons of the column roles and the checks mean, coloured like them."""
    st.container(key="findings-legend").markdown(FINDINGS_INTRO)


def plain_table(rows, header=None, *, numeric=()) -> None:
    """A small table in body text: what each row is in grey on the left, the
    values beside it, hairlines between the rows (CSS ``.elkg-table`` in
    ``chrome.py``). Every such table on the page looks the same. ``numeric``
    are the column positions set right-aligned with digits of equal width.
    HTML rather than Markdown, whose tables need a header row and set no
    numbers right."""

    def cell(tag: str, position: int, text) -> str:
        """One table cell; numeric columns are right-aligned."""
        right = ' class="num"' if position in numeric else ""
        return f"<{tag}{right}>{html.escape(str(text))}</{tag}>"

    head = ""
    if header:
        head = "<thead><tr>" + "".join(cell("th", i, h) for i, h in enumerate(header)) + "</tr></thead>"
    body = "".join(
        "<tr>" + cell("th", 0, row[0]) + "".join(cell("td", i, v) for i, v in enumerate(row[1:], 1)) + "</tr>"
        for row in rows
    )
    st.html(f'<table class="elkg-table">{head}<tbody>{body}</tbody></table>')


#: A small box for a legend sample, in inline style so that the samples do not
#: depend on the page style.
_SAMPLE = (
    "display:inline-block;width:1.1rem;height:0.75rem;margin-right:0.35rem;"
    "vertical-align:-0.1rem;box-sizing:border-box;border-radius:3px;"
)

#: How each shape of a legend is drawn. Grey, because in the drawings the
#: colour of a box says its kind and the shape what it is. The fill is
#: stronger than the drawings' tint: grey at that tint hardly shows on the
#: page ground, the coloured boxes of the drawings do.
_SAMPLES: dict[str, str] = {
    "filled": f"{_SAMPLE}border:1.5px solid {_EDGE_COLOUR};background:{_EDGE_COLOUR}40",
    "outlined": f"{_SAMPLE}border:1.5px solid {_EDGE_COLOUR}",
    "dashed": f"{_SAMPLE}border:1.5px dashed {_EDGE_COLOUR}",
    "frame": f"{_SAMPLE}width:1.6rem;border:1.5px dashed {_FRAME_COLOUR}",
    "across": (
        "display:inline-block;width:1.4rem;height:0;margin-right:0.35rem;"
        f"vertical-align:0.25rem;border-top:2px dashed {_ACROSS_COLOUR}"
    ),
}


def drawing_legend(items) -> None:
    """One line under a drawing that says what its shapes mean (``items``
    from ``logic.schema_legend`` or ``logic.preview_legend``). The full
    explanation stays folded below it."""

    def sample(shape: str) -> str:
        """The inline-styled marker for a legend entry of this shape."""
        if shape == "loop":
            return f'<span style="color:{_EDGE_COLOUR};margin-right:0.3rem">↻</span>'
        return f'<span style="{_SAMPLES[shape]}"></span>'

    spans = "".join(
        f'<span class="item">{sample(item.shape)}{html.escape(item.meaning)}</span>' for item in items
    )
    st.html(f'<p class="elkg-legend">{spans}</p>')


def row_note(text: str) -> None:
    """The sentence of a check row. Its details stand in the tooltips of the
    controls below it."""
    st.markdown(logic.markdown_escape(text))


#: Labels of the presets, plus the entry for a mix of switches.
PRESET_LABELS: dict[str, str] = {
    "minimal": "Minimal",
    "standard": "Standard",
    "full": "Full",
    logic.CUSTOM_PRESET: "Custom",
}

#: Labels of the forms a value level can take, as the sidebar names them.
LEVEL_LABELS: dict[str, str] = {
    "literal": "Literal",
    "node": "Per value",
    "chain": "Per value + directly-follows",
    "event": "Per event",
    "event_chain": "Per event + directly-follows",
}

#: Labels of the forms the mapping step offers; the chain is a switch of its own.
FORM_LABELS: dict[str, str] = {
    "literal": "Literal",
    "node": "Per value",
    "event": "Per event",
}


_MEMORY_HINT = (
    "The memory was not enough. The graph is built entirely in RAM ("
    "1.3 to 1.6 KB per triple). Remedies that work, from the simplest to the strongest: "
    "turn parts of the graph off (timestamps as literals instead of nodes with "
    "directly-follows save the most on large logs), leave attribute columns out, or keep "
    "only the COMPLETE events or one subprocess in the preprocessing section "
    "“Filters”, where the log offers them."
)


# Small widget helpers
# ---------------------------------------------------------------------------
def _fmt_int(n: int) -> str:
    """A count with a comma between thousands, e.g. 262200 -> '262,200'."""
    return count(n)


def _fmt_decimal(value: float, places: int = 1) -> str:
    """A decimal with a comma between thousands, e.g. 2140.04 -> '2,140.0'."""
    return decimal(value, places)


def _seed(key: str, value) -> None:
    """Set a widget's initial value once (before its first instantiation)."""
    if key not in st.session_state:
        st.session_state[key] = value


def _seed_select(key: str, options: list[str], default: str) -> None:
    """Seed a selectbox key; also heals stale values after the options changed."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default


def _seed_multi(key: str, options: list[str], default: list[str]) -> None:
    """Seed a multiselect key; re-seed with the default once the options change.

    The option list the key was last seeded for is remembered in a companion
    ``w_``-key (kept alive by ``app.py`` like any other widget state); the
    decision itself lives in :func:`logic.reseed_multiselect`.
    """
    seeded_for = f"{key}__seeded_for"
    st.session_state[key] = logic.reseed_multiselect(
        st.session_state.get(key), st.session_state.get(seeded_for), options, default
    )
    st.session_state[seeded_for] = tuple(options)


def _role_or_none(selection: Optional[str]) -> Optional[str]:
    """The chosen column, or ``None`` for no choice or the "(please choose)" entry."""
    return None if selection in (None, PLEASE_SELECT) else selection


#: Above this many characters a value is long enough to make the IRI minted
#: from it awkward, free text rather than a category label.
LONG_VALUE_CHARS = 80


#: What the label of a column that adds little says about it.
_LITTLE_REASONS = {
    "constant": "always the same",
    "unique": "almost one value per event",
    "empty": "empty",
}


def _column_option_label(
    column: str,
    reason: str,
    cardinality: dict[str, int],
    max_length: Optional[dict[str, int]] = None,
) -> str:
    """Label a column's button in the attribute list: ``'org:role (6 values)'``
    for an ordinary column (``reason`` ``"values"``), ``'eventid (almost one
    value per event)'`` for one that adds little.

    Long values get their own note: cardinality says how many nodes a column
    contributes, length says how big each one gets.
    """
    distinct = cardinality.get(column)
    parts = []
    if reason in _LITTLE_REASONS:
        parts.append(_LITTLE_REASONS[reason])
    elif distinct is not None:
        parts.append(plural(distinct, "value"))
    longest = (max_length or {}).get(column, 0)
    if longest >= LONG_VALUE_CHARS:
        parts.append(f"up to {_fmt_int(longest)} characters")
    label = logic.markdown_escape(column)
    return f"{label} ({', '.join(parts)})" if parts else label
