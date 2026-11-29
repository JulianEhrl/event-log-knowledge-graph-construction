"""Everything the GUI decides, without importing streamlit.

Turns widget values into a preprocessing config and a mapping, lists the
logs under ``data/``, fingerprints a step's inputs so unchanged ones are not
recomputed, derives the default file names, and writes the sentences the steps
show about what the tool found in the log. Keeping it streamlit-free is what
lets the tests call these with plain values.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import re
import zoneinfo
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union
from urllib.parse import urlsplit

import pandas as pd

from elkg.export import SchemaCounts
from elkg.export.targets import clashing_files
from elkg.mapping import DEFAULT_OPTIONS, Document, GraphOptions, generate_default_mapping
from elkg.mapping.options import chained
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    LIFECYCLE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    ColumnMapping,
    DuplicateEvents,
    LabelVariant,
    PrefixGroup,
    PreprocessingConfig,
    case_variants,
    duplicate_events,
    placeholder_details,
    prefix_groups,
    whitespace_variants,
)
from elkg.preprocessing.cleaning import (
    activity_matches,
    activity_pattern_problem,
    filter_lifecycle,
    visible_blanks,
)
from elkg.preprocessing.loader import (
    CSV_SEPARATORS,
    LoaderError,
    is_csv,
    load_csv_with_format,
    load_event_log,
    sniff_csv_format,
)
from elkg.preprocessing.pipeline import duplicate_activities, rename_notes
from elkg.text import byte_size, clock_time, count, date_words, decimal, listing, percent, plural
from elkg.preprocessing.schema import (
    EPOCH_UNIT_WORDS,
    DateOrder,
    date_in_words,
    detect_date_order,
    detect_epoch_unit,
    is_year_first,
)

#: Sentinel shown in the resource selectbox when the log has no resource column.
NO_RESOURCE_OPTION = "(none)"

#: The four standard role columns (excluded from the attribute multiselect).
ROLE_COLUMNS = (CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN, RESOURCE_COLUMN)

#: Above this size a written file is not offered as a browser download:
#: Streamlit 1.50 keeps the bytes in memory while the button is shown and
#: reads and hashes them on every rerun (221.7 MB, BPI 2012 Full in Turtle:
#: 0.1 s reading, 0.13 s hashing). 500 MB covers every Turtle file of a graph
#: that fits in memory at all (a 100 MB limit left BPI 2012 without a button).
DOWNLOAD_LIMIT_BYTES = 500_000_000

#: Epoch-unit selectbox entry meaning "derive the unit from the values".
AUTO_EPOCH_UNIT = "auto"

#: Preset radio entry for a mix of switches that matches no preset.
CUSTOM_PRESET = "custom"

#: The widget key of every on/off switch of the mapping step and the
#: GraphOptions field it sets. Keys start with ``w_`` so app.py keeps them alive.
MAP_SWITCH_KEYS: dict[str, str] = {
    "w_map_event_chain": "event_chain",
    "w_map_back_edge": "case_back_edge",
    "w_map_case_order": "case_order",
    "w_map_across_cases": "chains_across_cases",
}

#: For each kind of value, the widget of its form and the widget of its chain.
#: The page asks the two separately (how the value is stored, which
#: connections are made); together they are one GraphOptions level.
MAP_FORM_KEYS: dict[str, tuple[str, str]] = {
    "activity": ("w_map_activity", "w_map_activity_chain"),
    "resource": ("w_map_resource", "w_map_resource_chain"),
    "timestamp": ("w_map_timestamp", "w_map_timestamp_chain"),
    "attributes": ("w_map_attributes", "w_map_attributes_chain"),
}

#: The forms the page offers; a chain needs a node, one per value or one per
#: event (attributes: one per value only).
FORMS: tuple[str, ...] = ("literal", "node", "event")

#: The level a form takes with its chain switched on.
_CHAINED = {"node": "chain", "event": "event_chain"}


def form_and_chain(level: str) -> tuple[str, bool]:
    """A GraphOptions level as the page shows it: form, and whether it is chained."""
    return {"chain": ("node", True), "event_chain": ("event", True)}.get(level, (level, False))


def chain_possible(field: str, form: Optional[str]) -> bool:
    """Whether a value in this form can have a chain.

    A literal cannot be linked, and attributes per event get none (one more
    edge per event and column).
    """
    return form == "node" or (form == "event" and field != "attributes")


# ---------------------------------------------------------------------------
# Fingerprints (recompute check)
# ---------------------------------------------------------------------------
def fingerprint(*parts: Optional[str]) -> str:
    """Deterministic identity of a step's inputs; ``None`` parts are allowed."""
    joined = "\x1f".join("" if part is None else str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Logs found under data/
# ---------------------------------------------------------------------------
#: File endings the loader reads, each also gzipped.
LOG_SUFFIXES = (".xes", ".csv", ".xml", ".zip")

#: Bytes read from an ``.xml`` file to tell a log from other XML.
_XML_SNIFF_BYTES = 2048


@dataclass(frozen=True)
class FoundLog:
    """One event log in the list of step 1."""

    path: Path
    label: str


#: A made-up log shipped with the tool (20 loan applications), so that every
#: step can be tried without a log of one's own: ``data/`` is not part of the
#: repository and is empty after a fresh clone.
EXAMPLE_LOG = Path(__file__).resolve().parents[2] / "examples" / "loan_applications.csv"


def default_log_dir(cwd: Optional[Path] = None) -> Path:
    """The folder the list is built from: the project's ``data/``."""
    return (Path.cwd() if cwd is None else cwd) / "data"


def _log_suffix(name: str) -> Optional[str]:
    """The log ending of a file name, or ``None``.

    One of ``.xes``, ``.csv``, ``.xml``, ``.zip``; a trailing ``.gz`` is ignored.
    """
    lowered = name.lower()
    if lowered.endswith(".gz"):
        lowered = lowered[:-3]
    return next((s for s in LOG_SUFFIXES if lowered.endswith(s)), None)


def _is_xml_log(path: Path) -> bool:
    """Whether an ``.xml`` file is a log rather than, say, 4TU's ``DATA.xml``.

    Every 4TU download puts a metadata ``DATA.xml`` beside the log; listed, it
    would be the first thing a user picks and the loader would reject it.
    Decided on the root element: a substring test for ``<log`` also hits the
    metadata's ``<log_type>``.
    """
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            head = handle.read(_XML_SNIFF_BYTES)
    except OSError:
        return False
    head = re.sub(rb"<!--.*?-->", b"", head, flags=re.DOTALL)
    root = re.search(rb"<([A-Za-z_][\w:.-]*)", head)
    return root is not None and root.group(1).split(b":")[-1].lower() == b"log"


def find_logs(root: Union[str, Path]) -> list[FoundLog]:
    """Every event log under ``root``, sorted by its path, for step 1.

    Lets the user pick a log inside the page instead of typing its path, the
    way Jupyter lists its files: a browser cannot hand a chosen file's path to
    the page. Hidden folders and macOS' ``__MACOSX`` are skipped. A missing
    ``root`` gives an empty list.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if any(part.startswith(".") or part == "__MACOSX" for part in parts):
            continue
        suffix = _log_suffix(path.name)
        if suffix is None or not path.is_file():
            continue
        if suffix == ".xml" and not _is_xml_log(path):
            continue
        size = path.stat().st_size
        found.append(FoundLog(path, f"{' / '.join(parts)} ({human_size(size)})"))
    return sorted(found, key=lambda log: str(log.path.relative_to(root)).casefold())


# ---------------------------------------------------------------------------
# Reading a CSV in step 1
# ---------------------------------------------------------------------------
#: How the page names each separator the loader tries.
SEPARATOR_NAMES: dict[str, str] = {
    ",": "comma (,)",
    ";": "semicolon (;)",
    "\t": "tab",
    "|": "vertical bar (|)",
}

#: How the page names each encoding the loader tries.
ENCODING_NAMES: dict[str, str] = {
    "utf-8": "UTF-8",
    "cp1252": "Windows-1252",
    "latin-1": "Latin-1",
}


@dataclass(frozen=True)
class CsvFormat:
    """How a CSV was read, and whether the user picked its separator."""

    separator: str
    encoding: str
    chosen: bool = False

    @property
    def note(self) -> str:
        """``Read with semicolon (;) as the separator (detected), encoding UTF-8.``"""
        how = "your choice" if self.chosen else "detected"
        encoding = ENCODING_NAMES.get(self.encoding, self.encoding)
        separator = SEPARATOR_NAMES.get(self.separator, repr(self.separator))
        return f"Read with {separator} as the separator ({how}), encoding {encoding}."


def load_log(
    path: Path, separator: Optional[str] = None
) -> tuple[pd.DataFrame, Optional[CsvFormat]]:
    """Load ``path`` as step 1 does; for a CSV, also how it was read.

    The encoding is always the loader's: it tries UTF-8, Windows-1252 and
    Latin-1 over the whole file, and Latin-1 reads any byte, so the encoding
    never stops a load.
    """
    if not is_csv(path):
        return load_event_log(path), None
    df, used_separator, encoding = load_csv_with_format(path, sep=separator)
    return df, CsvFormat(used_separator, encoding, chosen=separator is not None)


@dataclass(frozen=True)
class SeparatorChoice:
    """A separator to offer after detection failed, with the header it yields."""

    separator: str
    columns: tuple[str, ...]

    @property
    def label(self) -> str:
        """``Semicolon (;), 4 columns: case_id, activity, timestamp, resource``"""
        shown = ", ".join(self.columns[:4]) + (", …" if len(self.columns) > 4 else "")
        name = SEPARATOR_NAMES[self.separator]
        return f"{name[0].upper()}{name[1:]}, {len(self.columns)} columns: {shown}"


def separator_choices(path: Path) -> list[SeparatorChoice]:
    """The separators that split the file's first line, most columns first.

    Detection takes a separator only if it splits each of the first 20 lines
    alike, so a single short line defeats it. The header alone still shows
    which separator the columns were written with. One that leaves the header
    whole is no choice, and neither is a file that cannot be opened.
    """
    try:
        _, encoding = sniff_csv_format(path)
        opener = gzip.open if path.name.lower().endswith(".gz") else open
        with opener(path, "rt", encoding=encoding, errors="replace", newline="") as handle:
            header = next((line for line in handle if line.strip()), "")
    except (LoaderError, OSError):
        return []
    choices = []
    for separator in CSV_SEPARATORS:
        row = next(csv.reader([header.rstrip("\r\n")], delimiter=separator), [])
        if len(row) > 1:
            choices.append(SeparatorChoice(separator, tuple(cell.strip() for cell in row)))
    return sorted(choices, key=lambda choice: -len(choice.columns))


#: Lines read at most when looking for those a separator splits differently:
#: plenty for the 20 detection reads, and quick even on a 1 GB file.
_ODD_LINE_SCAN = 10_000


@dataclass(frozen=True)
class OddLine:
    """A line that a separator splits into another number of fields than the header."""

    number: int  # as an editor counts, the header being line 1
    fields: int


def odd_lines(path: Path, separator: str, limit: int = 3) -> tuple[int, list[OddLine]]:
    """The header's number of fields and the first ``limit`` lines that differ.

    Reads at most :data:`_ODD_LINE_SCAN` lines. A file that cannot be read
    gives ``(0, [])``.
    """
    width, odd = 0, []
    try:
        _, encoding = sniff_csv_format(path)
        opener = gzip.open if path.name.lower().endswith(".gz") else open
        with opener(path, "rt", encoding=encoding, errors="replace", newline="") as handle:
            reader = csv.reader(handle, delimiter=separator)
            for row in reader:
                if reader.line_num > _ODD_LINE_SCAN or len(odd) == limit:
                    break
                if not any(cell.strip() for cell in row):
                    continue
                if not width:
                    width = len(row)
                elif len(row) != width:
                    odd.append(OddLine(reader.line_num, len(row)))
    except (LoaderError, OSError, csv.Error):
        pass
    return width, odd


def _fields(n: int) -> str:
    """``n`` with its noun: ``3 fields``."""
    return plural(n, "field")


def separator_doubt(path: Path, separator: Optional[str] = None) -> Optional[str]:
    """Why a CSV did not load, told by its lines; None where they do not tell.

    ``separator`` is None after detection gave up: then the separator that
    splits the header into most columns is examined, and the lines it splits
    differently are the reason. With a separator the user chose, only lines
    with *more* fields than the header count: pandas fills a short line with
    empty cells and stops at a long one.
    """
    examined = separator
    if examined is None:
        choices = separator_choices(path)
        if not choices:
            return None
        examined = choices[0].separator
    width, odd = odd_lines(path, examined)
    if separator is not None:
        odd = [line for line in odd if line.fields > width]
    if not odd:
        return None
    name = SEPARATOR_NAMES[examined]
    if len(odd) == 1:
        (line,) = odd
        fewer = line.fields < width
        clause = (
            f"line {line.number} has {'only ' if fewer else ''}{_fields(line.fields)}, "
            f"the header {'' if fewer else 'only '}{width}"
        )
    else:
        parts = [f"{line.number} ({_fields(line.fields)})" for line in odd]
        if all(line.fields > width for line in odd):
            how_many = "more fields"
        elif all(line.fields < width for line in odd):
            how_many = "fewer fields"
        else:
            how_many = "another number of fields"
        clause = f"lines {listing(parts)} have {how_many} than the header ({width})"
    if separator is not None:
        return f"With {name} the file could not be read: {clause[0].upper()}{clause[1:]}."
    return (
        f"The separator could not be detected for certain. With {name} as the "
        f"separator, {clause}. The tool only takes a separator, though, if it "
        "splits each of the first 20 lines alike. Please choose below what "
        "separates the columns."
    )


# ---------------------------------------------------------------------------
# Renamed columns
# ---------------------------------------------------------------------------
#: Role names, keyed by the standard column a role is renamed to.
#: A role in a sentence: "because 'Zeitpunkt' is now the timestamp".
ROLE_WORDS: dict[str, str] = {
    CASE_COLUMN: "case ID",
    ACTIVITY_COLUMN: "activity",
    TIMESTAMP_COLUMN: "timestamp",
    RESOURCE_COLUMN: "resource",
}


def displaced_lines(renamed: Mapping[str, str]) -> list[str]:
    """One sentence per column that had to make room for another in its role.

    It is the one renaming a user meets again: the column keeps its values but
    goes into step 3 and the graph under a new name, ``time:timestamp
    (original)``. The other renamings give the four role columns the standard
    names the tool works with, names the graph never shows (a case becomes
    ``case/<id>``, an activity an ``elkg:hasActivity`` edge), so they need no
    word on the page. (For the roles, a "name in the graph" would only be the
    one in the cleaned CSV.)
    """
    took_over = {new: old for old, new in renamed.items()}
    lines = []
    for old, new in renamed.items():
        if new in ROLE_WORDS:
            continue
        successor = took_over.get(old)
        because = (
            f", because '{successor}' is now the {ROLE_WORDS[old]}"
            if successor and old in ROLE_WORDS
            else ""
        )
        lines.append(f"The column '{old}' is kept as the attribute '{new}'{because}.")
    return lines


def format_value(value: Any) -> str:
    """A report value for the page: ``262,200``, ``3,591.0``, ``2011-10-01 00:38:44 UTC``.

    Timestamps keep the time of day to the second and name their zone (the
    full report is where a user checks the exact range); a dict of per-column counts becomes one
    ``column: count`` list; ``None`` becomes a dash.
    """
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return count(value)
    if isinstance(value, float):
        return f"{value:,.1f}"
    if isinstance(value, pd.Timestamp):
        return clock_time(value)
    if isinstance(value, Mapping):
        return ", ".join(f"{k}: {format_value(n)}" for k, n in value.items()) or "none"
    return str(value)


def report_table(before, after, names: Optional[Mapping[str, str]] = None) -> list[dict[str, str]]:
    """Both quality reports as one table, row by row, for the "all figures" view.

    One table with two value columns instead of two tables side by side: the
    eye compares along a row instead of hunting for the matching line.
    ``names`` gives columns their names in the file (see
    ``DataQualityReport.rows``).
    """
    after_rows = dict(after.rows(names))
    return [
        {
            "Figure": label,
            "Before preprocessing": format_value(value),
            "After preprocessing": format_value(after_rows.get(label)),
        }
        for label, value in before.rows(names)
    ]


def log_glance(
    report, shape: Optional["CaseShape"] = None, ties: Optional[str] = None
) -> list[tuple[str, str]]:
    """The figures the four metrics above leave out, one row each: what it is
    and its value.

    With the ``shape`` of the cases, the rows give the range and median of
    events per case and of case durations instead of the average alone, which
    hides how far cases differ, and how the cases begin and end. ``ties`` is
    the sentence on events that share case and timestamp, if there are any.
    """
    rows = [("Resources", count(report.n_resources) if report.n_resources else "none")]
    if shape is None:
        rows.append(("Events per case", f"{format_value(report.avg_events_per_case)} on average"))
    else:
        low, middle, high = shape.events
        median = count(middle) if middle == int(middle) else decimal(middle)
        rows.append(("Events per case", _spread(count(low), median, count(high))))
        rows.append(("Case duration", _spread(*(duration_words(s) for s in shape.seconds))))
    if report.timespan_start is not None and report.timespan_end is not None:
        rows.append(
            ("Time span", f"{date_words(report.timespan_start)} to {date_words(report.timespan_end)}")
        )
    if shape is not None and shape.starts:
        rows.append(("Cases start with", _first_few(shape.starts)))
        rows.append(("Cases end with", _first_few(shape.ends)))
    if ties:
        rows.append(("Events with the same case and timestamp", ties))
    return rows


@dataclass(frozen=True)
class CaseShape:
    """How the cases of the preprocessed log begin, end and how long they are.

    Each list holds an activity with the number of cases it starts or ends,
    most frequent first. Shown to the user only, nothing goes into the graph.
    """

    starts: tuple[tuple[str, int], ...]
    ends: tuple[tuple[str, int], ...]
    #: Events per case: fewest, median, most.
    events: tuple[int, float, int] = (0, 0.0, 0)
    #: Time from the first to the last event of a case, in seconds: shortest,
    #: median, longest.
    seconds: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _ranked(values: pd.Series) -> tuple[tuple[str, int], ...]:
    """Each value with its count, most frequent first, ties by name."""
    counts = values.astype(str).value_counts()
    return tuple(
        sorted(((str(v), int(n)) for v, n in counts.items()), key=lambda item: (-item[1], item[0]))
    )


def case_shape(df: pd.DataFrame) -> Optional[CaseShape]:
    """The first and last activity of every case, in the order the graph uses.

    Events sort by timestamp and keep the file order where timestamps tie,
    as for ``__seq__`` in the mapping table, so a case ends here with the
    event its directlyFollows chain ends with.
    """
    needed = [CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN]
    if df.empty or any(column not in df.columns for column in needed):
        return None
    frame = df.loc[df[CASE_COLUMN].notna() & df[TIMESTAMP_COLUMN].notna(), needed]
    if frame.empty:
        return None
    groups = frame.sort_values(TIMESTAMP_COLUMN, kind="stable").groupby(CASE_COLUMN, sort=False)
    sizes = groups.size()
    times = groups[TIMESTAMP_COLUMN]
    spans = (times.max() - times.min()).dt.total_seconds()
    return CaseShape(
        starts=_ranked(groups[ACTIVITY_COLUMN].first()),
        ends=_ranked(groups[ACTIVITY_COLUMN].last()),
        events=(int(sizes.min()), float(sizes.median()), int(sizes.max())),
        seconds=(float(spans.min()), float(spans.median()), float(spans.max())),
    )


def duration_words(seconds: float) -> str:
    """A duration in the largest unit it fills: ``9 days``, ``5 hours``,
    ``12 minutes``, ``0 seconds``, rounded to whole units."""
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size:
            return plural(round(seconds / size), unit)
    return plural(round(seconds), "second")


def _spread(low: str, middle: str, high: str, noun: str = "") -> str:
    """``3 to 175 events per case, median 11``, or the one value when every
    case has the same."""
    if low == high:
        return low + noun
    return f"{low} to {high}{noun}, median {middle}"


def _first_few(ranked: Sequence[tuple[str, int]], shown: int = 3) -> str:
    """``A (12), B (3) and 4 other activities``."""
    items = [f"{name} ({count(cases)})" for name, cases in ranked[:shown]]
    rest = len(ranked) - shown
    if rest > 0:
        items.append(plural(rest, "other activity", "other activities"))
    return listing(items)


def action_lines(actions: Sequence[str], renamed: Mapping[str, str]) -> list[str]:
    """The action log without the rename lines: giving the roles their
    standard names is internal, and a displaced column has a line of its own
    (``displaced_lines``)."""
    shown_elsewhere = set(rename_notes(dict(renamed)))
    return [action for action in actions if action not in shown_elsewhere]


#: The tabs of the checks in step 2, by what they check.
CHECK_NAMES: dict[str, str] = {
    "timestamps": "Timestamps",
    "filters": "Filters",
    "labels": "Activity names",
    "cleaning": "Duplicates & missing values",
}

#: What an event lacked, by its role column, for the line on removed events.
_LACKING = {
    CASE_COLUMN: "a case ID",
    ACTIVITY_COLUMN: "an activity",
    TIMESTAMP_COLUMN: "a readable timestamp",
}


def _removal_line(removal) -> str:
    """One step that removed events, as a sentence naming the tab it is set in.

    ``removal`` is a ``pipeline.Removal``."""
    events = _events_of(removal.events)
    verb = "was" if removal.events == 1 else "were"
    if removal.step == "missing":
        lacking = [_LACKING[column] for column, _ in removal.causes if column in _LACKING]
        what = listing(lacking, "or") if lacking else "a case ID, an activity or a readable timestamp"
        return f"{events} without {what} {verb} removed (tab “{CHECK_NAMES['cleaning']}”)."
    if removal.step == "duplicates":
        noun = "duplicate event" if removal.events == 1 else "duplicate events"
        return (
            f"{format_value(removal.events)} {noun} {verb} removed, one of each stays "
            f"(tab “{CHECK_NAMES['cleaning']}”)."
        )
    because = {
        "lifecycle": "by the lifecycle filter",
        "prefix": "because their activity is outside the chosen subprocesses",
        "pattern": "because their activity does not match the regular expression",
        "variants": "by the variant filter",
    }[removal.step]
    where = "" if removal.step == "variants" else f" (tab “{CHECK_NAMES['filters']}”)"
    return f"{events} {verb} removed {because}{where}."


def figure_changes(before, after, removals: Sequence, merged: Sequence[LabelVariant]) -> list[str]:
    """Why the events, activities and cases of the result went down, one
    sentence each, where the figures above show only by how much.

    ``removals`` and ``merged`` come from the preprocessing result. Activities
    go down where spellings are merged, and where every event of an activity
    was removed; cases where every event of a case was removed. The variants
    follow from the rest and get no line.
    """
    lines = [_removal_line(removal) for removal in removals]
    lost = before.n_activities - after.n_activities
    by_merge = min(sum(len(v.spellings) - 1 for v in merged), max(lost, 0))
    if by_merge:
        first = merged[0]
        others = [s for s, _ in first.spellings if s != first.canonical]
        # Not with ␣ for the blanks: without the tab's key it reads as underscores.
        if not others or all(" ".join(s.split()) == first.canonical for s in others):
            how = "with extra spaces"
        else:
            how = f"as '{others[0]}'"
        fewer = f"{plural(by_merge, 'activity', 'activities')} fewer"
        where = f"(tab “{CHECK_NAMES['labels']}”)"
        if len(merged) == 1:
            lines.append(
                f"{fewer}: '{first.canonical}' was also written {how}, and the spellings "
                f"were merged {where}."
            )
        else:
            lines.append(
                f"{fewer}: the spellings of {len(merged)} activities were merged, such as "
                f"'{first.canonical}', also written {how} {where}."
            )
    if lost - by_merge > 0:
        lines.append(
            f"{plural(lost - by_merge, 'activity', 'activities')} fewer: all their events were removed."
        )
    cases = before.n_cases - after.n_cases
    if cases > 0:
        lines.append(f"{plural(cases, 'case')} fewer: all their events were removed.")
    variants = after.n_variants - before.n_variants
    if variants and lines:
        more = "more" if variants > 0 else "fewer"
        lines.append(
            f"{plural(abs(variants), 'variant')} {more}, as a result of the changes above."
        )
    return lines


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#$~|])")


def markdown_escape(text: str) -> str:
    """Escape what Streamlit's Markdown would otherwise interpret.

    Action lines quote column names verbatim, and a name like ``__seq__`` turns
    bold, a ``$`` starts a formula.
    """
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


# ---------------------------------------------------------------------------
# Preprocessing config assembly
# ---------------------------------------------------------------------------
def mapping_errors(
    case: Optional[str],
    activity: Optional[str],
    timestamp: Optional[str],
    resource: Optional[str],
) -> list[str]:
    """Validate the role selection; returns messages for the UI: a missing
    role (``missing_roles``) and a column in two roles (``role_conflicts``)."""
    return [
        f"Please choose a column for the {role}." for role in missing_roles(case, activity, timestamp)
    ] + role_conflicts(case, activity, timestamp, resource)


def missing_roles(case: Optional[str], activity: Optional[str], timestamp: Optional[str]) -> list[str]:
    """The mandatory roles without a column, as words ("case ID")."""
    labels = {"case ID": case, "activity": activity, "timestamp": timestamp}
    return [label for label, column in labels.items() if not column]


def missing_roles_note(missing: Sequence[str]) -> str:
    """The line next to the locked run button while a role has no column.

    Not an error: the tool simply found no column for it yet, and the role's
    box already carries the question icon. A red box would say it the moment
    step 2 opens, before the user has done anything."""
    columns = "a column" if len(missing) == 1 else "columns"
    return f"Choose {columns} for the {listing(list(missing))} to continue."


def role_conflicts(
    case: Optional[str],
    activity: Optional[str],
    timestamp: Optional[str],
    resource: Optional[str],
) -> list[str]:
    """A column chosen for more than one role: a real error."""
    errors: list[str] = []
    chosen = [c for c in (case, activity, timestamp) if c]
    if resource and resource != NO_RESOURCE_OPTION:
        chosen.append(resource)
    duplicates = sorted({c for c in chosen if chosen.count(c) > 1})
    for column in duplicates:
        errors.append(
            f"Column '{column}' is assigned to more than one role. Every role "
            "needs a column of its own."
        )
    return errors


def role_statuses(
    case: Optional[str],
    activity: Optional[str],
    timestamp: Optional[str],
    resource: Optional[str],
    *,
    timestamp_alternatives: bool = False,
) -> dict[str, str]:
    """What each column role asks of the user, for the icon in its label.

    ``"answer"`` for a required role without a column or a column given to
    two roles (the run waits for it), ``"choice"`` for the optional resource
    left empty and for a timestamp other columns could stand in for, else
    ``"done"``: the same three states as the checks below the roles.
    """
    chosen = {"case": case, "activity": activity, "timestamp": timestamp}
    if resource and resource != NO_RESOURCE_OPTION:
        chosen["resource"] = resource
    taken = [column for column in chosen.values() if column]
    twice = {column for column in taken if taken.count(column) > 1}
    statuses = {}
    for role in ("case", "activity", "timestamp", "resource"):
        column = chosen.get(role)
        if role == "resource" and column is None:
            statuses[role] = "choice"
        elif not column or column in twice:
            statuses[role] = "answer"
        elif role == "timestamp" and timestamp_alternatives:
            statuses[role] = "choice"
        else:
            statuses[role] = "done"
    return statuses


def reseed_multiselect(
    current: Optional[Sequence[str]],
    seeded_for: Optional[tuple[str, ...]],
    options: Sequence[str],
    default: Sequence[str],
) -> list[str]:
    """Decide what a multiselect should hold this run.

    Dropping stale entries is not enough: after a second log the old selection
    shares nothing with the new columns, the widget ends up empty and every
    attribute column is silently excluded. A changed option list therefore
    restores the default, while a deliberate deselection survives.
    """
    allowed = set(options)
    if current is None or (seeded_for is not None and seeded_for != tuple(options)):
        return [value for value in default if value in allowed]
    return [value for value in current if value in allowed]


def companion_log_path(graph_path: str) -> str:
    """Derive the companion CSV path from the graph path: ``log.ttl`` -> ``log.csv``.

    The event log is the same table whatever building blocks the graph has,
    so the CSV carries no hint of them.
    """
    graph_path = _without_gz(graph_path)
    path = Path(graph_path)
    return str(path.with_suffix(".csv")) if path.suffix else f"{graph_path}.csv"


def report_path(graph_path: str) -> str:
    """Where the run's report goes next to a graph: ``log.ttl`` -> ``log.md``.

    Named after the graph, unlike the vocabulary: the report describes this
    one run, preprocessing and graph alike.
    """
    graph_path = _without_gz(graph_path)
    path = Path(graph_path)
    return str(path.with_suffix(".md")) if path.suffix else f"{graph_path}.md"


def _without_gz(graph_path: str) -> str:
    """``graph.nt.gz`` -> ``graph.nt``: companions are named after the graph, not its packing."""
    return graph_path[:-3] if graph_path.lower().endswith(".gz") else graph_path


def companion_clash(
    source: Optional[str],
    graph_path: str,
    *,
    with_log: bool,
    with_vocab: bool,
    with_report: bool,
) -> Optional[str]:
    """Why the export would overwrite the loaded log or one of its own files.

    The companions are named after the graph, so a graph ``log.ttl`` beside a
    loaded ``log.csv`` (both in the Downloads folder, say) wrote the CSV of
    the preprocessed log over the original, and a graph called ``vocab.ttl``
    was replaced by the ontology. ``None`` when every file is a file of its own.
    """
    if not graph_path.strip():
        return None
    graph_path = graph_path.strip()
    clashes = clashing_files([
        ("the log you loaded", source),
        ("the graph", graph_path),
        ("the event log CSV", companion_log_path(graph_path) if with_log else None),
        ("the ontology", ontology_path(graph_path) if with_vocab else None),
        ("the report", report_path(graph_path) if with_report else None),
    ])
    if not clashes:
        return None
    first, second, path = clashes[0]
    advice = "Please give the graph another file name"
    if second != "the graph":
        advice += f", or leave out {second}"
    return (
        f"{first[0].upper()}{first[1:]} and {second} would be the same file, "
        f"`{path}`, and one would replace the other. {advice}."
    )


def ontology_path(graph_path: str) -> str:
    """Where the vocabulary goes next to a graph: always ``vocab.ttl`` beside it.

    Not derived from the graph's name: the T-Box is the same file for every
    export, so giving it the log's name would suggest it described that one log.
    """
    return str(Path(graph_path).expanduser().parent / "vocab.ttl")


#: A value ending in a time zone after its clock time: ``Z``, ``+02:00``,
#: ``-0300``. The clock time is part of it, or the year of ``04-12-2022``
#: would read as the offset ``-2022``.
_OFFSET = re.compile(r"\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s?(?:Z|[+-]\d{2}:?\d{2})$")

#: Time zones offered first for values without one; the rest follow sorted.
_FIRST_TIMEZONES = ("UTC", "Europe/Berlin")

#: How the first ones read in the selectbox.
TIMEZONE_LABELS: dict[str, str] = {
    "UTC": "UTC (universal time, default)",
    "Europe/Berlin": "Europe/Berlin (German time)",
}

#: Tooltip of the time zone choice for clock times without a zone. The
#: values never answer it, but UTC is a sound default: another zone only
#: shifts the stored clock times (and durations across a clock change by one
#: hour), never the order of the events. So the row stays quiet instead of asking.
TIMEZONE_HELP = (
    "The clock times carry no time zone and count as UTC. If you know where "
    "they were recorded, choose the zone. The order of the events does not change."
)


@dataclass(frozen=True)
class TimestampReading:
    """How the chosen timestamp column will be read, for the timestamp section.

    ``kind`` says what the section has to show: ``parsed`` (a date type
    already, as in every XES), ``epoch`` (numbers), ``iso`` (the year first),
    ``order`` (day and month, the values prove the order), ``ask`` (day and
    month, and the values cannot tell or contradict each other) and ``other``
    (pandas reads it as it is, or the run stops with a plain message).
    """

    kind: str
    example: Optional[str] = None
    #: No time zone in the values: which one is meant, only the user can say.
    naive: bool = False
    epoch_unit: Optional[str] = None
    order: DateOrder = DateOrder()

    @property
    def needs_answer(self) -> bool:
        """The values leave a question the tool must not answer by itself:
        the order of day and month, or the unit of numbers no unit fits."""
        return self.kind == "ask" or (self.kind == "epoch" and self.epoch_unit is None)


def varies_within_cases(df: pd.DataFrame, case_column: str, column: str) -> bool:
    """Whether ``column`` takes more than one value within at least one case.

    A column constant within every case, a case attribute such as BPI 2012's
    ``case:REG_DATE``, cannot order the events of a case, so it is no
    alternative to the timestamp column.
    """
    if case_column not in df.columns or column not in df.columns:
        return True
    return bool(df.groupby(df[case_column], sort=False)[column].nunique(dropna=True).gt(1).any())


def read_timestamp_column(series: pd.Series) -> TimestampReading:
    """Classify a raw timestamp column the way the preprocessing will read it."""
    values = series.dropna()
    if pd.api.types.is_datetime64_any_dtype(series):
        example = str(values.iloc[0]) if len(values) else None
        return TimestampReading(
            "parsed", example, naive=getattr(series.dtype, "tz", None) is None
        )
    unit = detect_epoch_unit(series)
    if unit is not None or pd.api.types.is_numeric_dtype(series):
        # Unix time counts from midnight UTC, so it never lacks a time zone.
        example = str(values.iloc[0]) if len(values) else None
        return TimestampReading("epoch", example, epoch_unit=unit)
    text = values.astype(str).str.strip()
    text = text[text != ""]
    if text.empty:
        return TimestampReading("other")
    order = detect_date_order(series)
    # Any value without a zone asks for one, also beside values with an offset.
    naive = not text.str.contains(_OFFSET).all()
    if order.example is None:
        kind = "iso" if is_year_first(series) else "other"
        return TimestampReading(kind, text.iloc[0], naive=naive)
    kind = "order" if order.dayfirst is not None else "ask"
    return TimestampReading(kind, order.example, naive=naive, order=order)


def first_open_check(statuses: Sequence[Optional[str]]) -> int:
    """Which of the checks of step 2 is the tab shown first: the first with a
    question (``"answer"``), else the first with a choice, else the first."""
    for wanted in ("answer", "choice"):
        if wanted in statuses:
            return list(statuses).index(wanted)
    return 0


def timestamp_note(reading: TimestampReading) -> str:
    """One sentence on how the timestamp column is read, with a real value.

    Where the values leave a question, the sentence asks it; what the choice
    means stands in :func:`timestamp_help`, the tooltip of the control.
    """
    example = f"'{reading.example}'"
    if reading.kind == "parsed":
        # pm4py turns XES dates with an offset into UTC: the example then is
        # no longer the text in the file (12:08+02:00 there, 10:08 here).
        if reading.example and reading.example.endswith("+00:00"):
            return f"The file stores them as dates. The tool reads them in UTC, e.g. {example}."
        return f"The file stores them as dates, e.g. {example}."
    if reading.kind == "epoch" and reading.epoch_unit is None:
        return f"They are numbers, e.g. {example}. If they are points in time, choose the unit."
    if reading.kind == "epoch":
        moment = pd.to_datetime(
            pd.to_numeric(pd.Series([reading.example])), unit=reading.epoch_unit, utc=True
        )[0]
        unit = EPOCH_UNIT_WORDS[reading.epoch_unit]
        return (
            f"Read as Unix time in {unit}: {example} is {date_words(moment)}, "
            f"{moment:%H:%M} UTC."
        )
    if reading.kind == "iso":
        return f"They start with the year, e.g. {example}, so they are read as they are."
    if reading.kind == "order":
        dayfirst = bool(reading.order.dayfirst)
        proof = reading.order.day_first_example or reading.order.month_first_example
        first = "day" if dayfirst else "month"
        return f"'{proof}' can only be {date_in_words(proof, dayfirst=dayfirst)}, so all dates are read {first} first."
    if reading.kind == "ask" and reading.order.conflicting:
        return "The column writes some dates day first and others month first. Choose how to read it."
    if reading.kind == "ask":
        return f"{example} can be read both ways."
    return f"They are written like {example} and read as they are."


def timestamp_heading(reading: TimestampReading) -> str:
    """The title above :func:`timestamp_note`: the question, where the values
    leave one, else what the tool decided."""
    if reading.kind == "ask":
        return "Day or month first"
    if reading.kind == "epoch" and reading.epoch_unit is None:
        return "Unit of the numbers"
    return "How the timestamps are read"


def timestamp_help(reading: TimestampReading) -> Optional[str]:
    """Tooltip of the day/month or unit question, where the row asks one."""
    if reading.kind == "epoch" and reading.epoch_unit is None:
        return (
            "No unit gives points in time between 1990 and 2100. If the numbers "
            "are no points in time, it is probably the wrong column."
        )
    if reading.kind == "ask" and reading.order.conflicting:
        return (
            f"'{reading.order.day_first_example}' only reads day first, "
            f"'{reading.order.month_first_example}' only month first. No choice "
            "reads every value correctly, so it is best to make the column uniform "
            "before loading it."
        )
    if reading.kind == "ask":
        return (
            "No value has a number above 12 where the day or the month stands, so "
            "the data cannot tell. The choice decides the order of the events in a case."
        )
    return None


@lru_cache(maxsize=1)
def timezone_options() -> tuple[str, ...]:
    """Every time zone, UTC and German time first."""
    rest = sorted(zoneinfo.available_timezones() - set(_FIRST_TIMEZONES))
    return (*_FIRST_TIMEZONES, *rest)


def order_choice_label(reading: TimestampReading, dayfirst: bool) -> str:
    """One option of the day/month question, with what it makes of a real value."""
    order = reading.order
    first = "Day first" if dayfirst else "Month first"
    if order.conflicting:
        value = order.day_first_example if dayfirst else order.month_first_example
    else:
        value = order.example
    if value is None:
        return first
    return f"{first}: '{value}' is {date_in_words(value, dayfirst=dayfirst)}"


# ---------------------------------------------------------------------------
# Filter section: which filters this log can use at all
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LifecycleChoice:
    """A lifecycle column that records ``complete`` beside other transitions,
    so keeping one event per finished execution is a real choice."""

    complete_value: str  # spelled as in the log: "COMPLETE" or "complete"
    complete_events: int
    total_events: int  # events with a lifecycle value
    #: The other values with their event counts, most frequent first.
    others: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class FilterFinding:
    """What the filter section can offer for one log.

    A lifecycle choice exists where the lifecycle column records ``complete``
    beside other transitions. Subprocess prefixes exist where the activity
    names fall into prefixed or numbered groups. A log with neither has
    nothing to filter.
    """

    lifecycle: Optional[LifecycleChoice] = None
    prefixes: tuple[PrefixGroup, ...] = ()
    #: Events of the log, for "keep all … events".
    events: int = 0
    #: ``(activity, events)`` as the pipeline will see them (stripped, empty
    #: ones left out), most frequent first: what a regular expression is
    #: tried on while it is typed, without counting the log again.
    activities: tuple[tuple[str, int], ...] = ()

    @property
    def empty(self) -> bool:
        """Whether the log offers no filter at all."""
        return self.lifecycle is None and not self.prefixes


def read_filter_options(df: pd.DataFrame, activity_column: Optional[str]) -> FilterFinding:
    """The filters ``df`` offers, judged on the raw lifecycle and activity columns."""
    lifecycle = None
    if LIFECYCLE_COLUMN in df.columns:
        values = df[LIFECYCLE_COLUMN].dropna().astype(str).str.strip()
        counts = values[values != ""].value_counts()
        complete = [value for value in counts.index if value.lower() == "complete"]
        others = tuple(
            (str(value), int(n)) for value, n in counts.items() if value.lower() != "complete"
        )
        if complete and others:
            lifecycle = LifecycleChoice(
                complete[0], int(counts[complete].sum()), int(counts.sum()), others
            )
    prefixes: tuple[PrefixGroup, ...] = ()
    activities: tuple[tuple[str, int], ...] = ()
    if activity_column is not None and activity_column in df.columns:
        prefixes = tuple(prefix_groups(df[activity_column]))
        names = df[activity_column].dropna().astype(str).str.strip()
        activities = tuple((name, int(n)) for name, n in names[names != ""].value_counts().items())
    # Empty rows are no events: the preprocessing skips them before anything else.
    events = int((~df.isna().all(axis=1)).sum())
    return FilterFinding(lifecycle, prefixes, events, activities)


def filter_note(finding: FilterFinding, pattern: bool = False) -> str:
    """One sentence for the filter row.

    It says there is nothing to filter, or that the filters are optional and
    all events stay without them. With a regular expression typed in
    (``pattern``) there is something to filter after all.
    """
    if finding.empty and not pattern:
        return "No lifecycle besides COMPLETE and no subprocesses, so all events stay."
    return (
        "Optional: keep only part of the log. Leave it as it is to keep all "
        f"{format_value(finding.events)} events."
    )


def lifecycle_label(choice: LifecycleChoice) -> str:
    """``Keep only COMPLETE events (164,506 of 262,200 events)``"""
    return (
        f"Keep only {choice.complete_value} events ({format_value(choice.complete_events)} "
        f"of {format_value(choice.total_events)} events)"
    )


@dataclass(frozen=True)
class LifecycleLoops:
    """Loops in the process map, with and without the lifecycle filter.

    A transition is a pair of consecutive events of a case, a loop one whose
    two events have the same activity. START and COMPLETE of one execution
    make such a loop, and so does an activity carried out twice in a row.
    """

    transitions: int
    loops: int
    loops_complete_only: int


def _transitions_and_loops(frame: pd.DataFrame, case: str, activity: str, timestamp: str) -> tuple[int, int]:
    """Consecutive pairs within a case in the graph's order (timestamp, then
    file order), and how many of them repeat the activity."""
    ordered = frame.sort_values(timestamp, kind="stable")
    following = ordered.groupby(case, sort=False)[activity].shift(-1)
    present = following.notna()
    return int(present.sum()), int((ordered[activity] == following)[present].sum())


def lifecycle_loops(
    df: pd.DataFrame,
    case: Optional[str],
    activity: Optional[str],
    timestamp: Optional[str],
    complete_value: str,
) -> Optional[LifecycleLoops]:
    """The loops the lifecycle filter would remove, or ``None`` where the
    order of the events is not yet known.

    Only a timestamp column that already holds dates (as XES delivers it) is
    used: ordering raw CSV text would mean guessing how it reads, which the
    preprocessing decides later.
    """
    columns = [case, activity, timestamp, LIFECYCLE_COLUMN]
    if any(column is None or column not in df.columns for column in columns):
        return None
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp]):
        return None
    frame = df.loc[df[case].notna() & df[activity].notna() & df[timestamp].notna(), columns]
    transitions, loops = _transitions_and_loops(frame, case, activity, timestamp)
    complete_only, _ = filter_lifecycle(frame, (complete_value,))
    _, remaining = _transitions_and_loops(complete_only, case, activity, timestamp)
    return LifecycleLoops(transitions, loops, remaining)


def lifecycle_help(choice: LifecycleChoice, loops: Optional[LifecycleLoops] = None) -> str:
    """Tooltip of the lifecycle filter: what the log records and what keeping
    only COMPLETE does to it, with the loops of the process map where known."""
    others = listing([f"{value} ({format_value(n)})" for value, n in choice.others])
    text = (
        f"Besides {choice.complete_value} the log records {others}, each as an "
        f"event of its own. Keeping only {choice.complete_value} events leaves one "
        "event per execution."
    )
    if loops is None or not loops.loops:
        return text
    remaining = loops.loops_complete_only
    if remaining == 0:
        after = "none of them remain"
    else:
        verb = "remains" if remaining == 1 else "remain"
        after = f"{count(remaining)} {verb}, activities carried out again"
    return (
        f"{text} Now {count(loops.loops)} of the {count(loops.transitions)} "
        f"directly-follows steps ({_share(loops.loops, loops.transitions)}) lead "
        f"from an activity back to itself. With the filter, {after}."
    )


#: Tooltip of the subprocess selection.
PREFIX_HELP = (
    "The activity names divide the log into subprocesses. Choosing some keeps "
    "only their events: directly-follows edges then arise only within them, and "
    "cases without such events drop out."
)


#: Tooltip of the regular expression for activities.
PATTERN_HELP = (
    "A Python regular expression. The whole name must match: A_.* keeps every "
    "activity that starts with A_, (A_|W_).* two subprocesses. Upper and lower "
    "case count, (?i) at the start ignores them. Runs of spaces count as one. "
    "It replaces the choice of subprocesses."
)

#: How many names :func:`pattern_note` lists before "and N more".
PATTERN_NAMES_SHOWN = 8


def pattern_note(activities: Sequence[tuple[str, int]], pattern: str) -> tuple[str, str]:
    """What the regular expression keeps: ``(kind, sentence)``, kind ``error``
    (it is not valid), ``warning`` (it keeps nothing) or ``ok``.

    ``activities`` are ``(name, events)`` of the log (:class:`FilterFinding`);
    the rule is the pipeline's own (:func:`~elkg.preprocessing.activity_matches`),
    so the sentence names what the run will keep.
    """
    problem = activity_pattern_problem(pattern)
    if problem:
        return "error", problem
    compiled = re.compile(pattern)
    kept = [(name, n) for name, n in activities if activity_matches(compiled, name)]
    if not kept:
        return "warning", "No activity matches, so no event would stay."
    left = [name for name, _ in activities if not activity_matches(compiled, name)]
    events = sum(n for _, n in kept)
    total = sum(n for _, n in activities)
    text = (
        f"Keeps {len(kept)} of {plural(len(activities), 'activity', 'activities')} "
        f"({format_value(events)} of {format_value(total)} events): "
        f"{_names(name for name, _ in kept)}."
    )
    if left:
        text += f" Leaves out: {_names(left)}."
    return "ok", text


def _names(names) -> str:
    """Up to :data:`PATTERN_NAMES_SHOWN` names, as Markdown text, then "and N more"."""
    names = list(names)
    shown = ", ".join(markdown_escape(visible_blanks(name)) for name in names[:PATTERN_NAMES_SHOWN])
    rest = len(names) - PATTERN_NAMES_SHOWN
    return shown + (f" and {rest} more" if rest > 0 else "")


def prefix_option_label(group: PrefixGroup) -> str:
    """``A_ (10 activities, 60,849 events)``"""
    return (
        f"{group.prefix} ({plural(group.activities, 'activity', 'activities')}, "
        f"{plural(group.events, 'event')})"
    )


# ---------------------------------------------------------------------------
# Label section: spellings of one activity
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelFinding:
    """Activities of one log written in more than one spelling.

    ``whitespace`` holds the variants that differ only in blanks (merged
    without asking), ``case`` those that differ only in upper and lower case
    (the user decides).
    """

    whitespace: tuple[LabelVariant, ...] = ()
    case: tuple[LabelVariant, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether the activity names have no variants."""
        return not self.whitespace and not self.case


def read_label_variants(df: pd.DataFrame, activity_column: str) -> LabelFinding:
    """The spelling variants of the raw activity column."""
    labels = df[activity_column]
    return LabelFinding(tuple(whitespace_variants(labels)), tuple(case_variants(labels)))


def _activities(n: int) -> str:
    """``n`` with its noun: ``3 activities``."""
    return plural(n, "activity", "activities")


#: The activity names tab of a log whose activities each have one spelling.
NO_LABEL_VARIANTS = "Every activity is written one way only."


def whitespace_note(finding: LabelFinding) -> str:
    """The activities written with extra spaces, which are merged without
    asking, with their spellings as a list."""
    n = _activities(len(finding.whitespace))
    return (
        f"{n} written with extra spaces, merged as the same activity "
        "(␣␣ stands for two spaces):\n" + _list(variant_lines(finding.whitespace))
    )


def case_note(finding: LabelFinding) -> str:
    """The activities written in upper and lower case, above one checkbox each."""
    n = _activities(len(finding.case))
    return (
        f"{n} written in upper and lower case, which the data cannot decide. "
        "Tick each that is one activity: its spellings then become the more "
        "frequent one. Without a tick, every spelling stays an activity of its own."
    )


def _list(lines: Sequence[str]) -> str:
    """Lines as a Markdown list."""
    return "\n".join(f"- {line}" for line in lines)


def case_merge_label(variant: LabelVariant) -> str:
    """The checkbox of one case variant: its spellings with their events,
    and the one they become (``'overheid' (2), 'Overheid' (1) → 'overheid'``)."""
    return variant_lines([variant])[0]


def case_merge_choice(
    variants: Sequence[LabelVariant], ticked: Sequence[bool]
) -> Union[bool, tuple[str, ...]]:
    """The ``merge_case_variants`` the checkboxes describe: True when every
    variant is ticked, False when none is, else the activities ticked, each
    by its spelling after the merge."""
    if all(ticked):
        return True
    if not any(ticked):
        return False
    return tuple(variant.canonical for variant, tick in zip(variants, ticked) if tick)


def variant_lines(variants: Sequence[LabelVariant], *, limit: int = 8) -> list[str]:
    """One line per activity: its spellings with their events, and what they become."""
    lines = []
    for variant in variants[:limit]:
        spellings = ", ".join(
            f"'{visible_blanks(spelling)}' ({format_value(n)})" for spelling, n in variant.spellings
        )
        lines.append(f"{spellings} → '{variant.canonical}'")
    if len(variants) > limit:
        lines.append(f"and {len(variants) - limit} more")
    return lines


# ---------------------------------------------------------------------------
# Section "Duplicates & missing values": what the log has of each
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CleaningFinding:
    """Duplicates, resource placeholders and gaps of one log, before the run.

    Exact duplicates and placeholders for "no resource" are asked about
    (duplicates are kept and placeholders treated as missing by default).
    Events without a case ID, activity or timestamp and empty rows are removed
    or skipped without asking.
    """

    #: Events: rows with at least one value.
    n_events: int = 0
    #: Rows without any value, which are skipped.
    empty_rows: int = 0
    #: ``(role name, events without it)``; those events are removed.
    missing: tuple[tuple[str, int], ...] = ()
    duplicates: DuplicateEvents = DuplicateEvents()
    #: ``(value, events)`` of placeholders in the resource column, most frequent first.
    placeholders: tuple[tuple[str, int], ...] = ()

    @property
    def empty(self) -> bool:
        """Whether the log needs no preprocessing of this kind."""
        return not (self.empty_rows or self.missing or self.duplicates.n or self.placeholders)


def read_cleaning_findings(
    df: pd.DataFrame,
    *,
    case: str,
    activity: str,
    timestamp: str,
    resource: Optional[str] = None,
) -> CleaningFinding:
    """What the section has to show for ``df``, with the columns the user picked.

    Read on the raw frame, before any renaming. A timestamp that is present but
    unreadable is not counted here: the timestamp section deals with reading.
    """
    empty = df.isna().all(axis=1)
    rows = df.loc[~empty.to_numpy()]
    missing = []
    incomplete = pd.Series(False, index=rows.index)
    for label, column in (("case ID", case), ("activity", activity), ("timestamp", timestamp)):
        values = rows[column]
        gaps = values.isna()
        if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
            gaps |= values.astype(str).str.strip().eq("")
        if gaps.any():
            missing.append((label, int(gaps.sum())))
        incomplete |= gaps
    placeholders: tuple[tuple[str, int], ...] = ()
    if resource is not None and resource in rows.columns:
        found = placeholder_details(rows, columns=(resource,)).get(resource, {})
        placeholders = tuple(sorted(found.items(), key=lambda item: -item[1]))
    # Events without a case, activity or timestamp are removed before the
    # duplicate check, so their repeats would never reach the question.
    complete = rows.loc[~incomplete.to_numpy()]
    return CleaningFinding(
        n_events=len(rows),
        empty_rows=int(empty.sum()),
        missing=tuple(missing),
        duplicates=duplicate_events(complete, case=case, activity=activity, timestamp=timestamp),
        placeholders=placeholders,
    )


def _share(n: int, total: int) -> str:
    """``8.3%``; below a tenth of a percent ``below 0.1%``."""
    share = 100 * n / total if total else 0.0
    return "below 0.1%" if share < 0.1 else f"{format_value(share)}%"


def _events_of(n: int) -> str:
    """``n`` with its noun: ``3 events``."""
    return plural(n, "event")


#: What a duplicate's timestamps tell, completing the note on duplicates.
_PRECISION_HINTS = {
    "day": "The timestamps carry only a date, no time of day: two equal steps on "
    "the same day therefore look alike, even if both took place.",
    "minute": "The timestamps are only precise to the minute: two equal steps in "
    "the same minute therefore look alike, even if both took place.",
    "second": "The timestamps are precise to the second: two events with all "
    "values equal in the same second are more likely recorded twice.",
    "subsecond": "The timestamps are precise to fractions of a second: two events "
    "with all values equal at the same instant are more likely recorded twice.",
}

#: Label of the checkbox that removes duplicates.
DUPLICATES_LABEL = "Remove duplicate events (one of each stays)"

#: Label of the checkbox that treats resource placeholders as missing.
PLACEHOLDERS_LABEL = "Treat as a missing resource"


def cleaning_note(finding: CleaningFinding) -> Optional[str]:
    """What the row removes without asking, or that it found nothing.
    ``None`` where there is only something to choose."""
    if finding.empty:
        # Only case, activity and timestamp: a missing resource or attribute
        # value removes nothing, and the mapping step counts those.
        return (
            "No duplicates and no placeholders, and every event has a case, an "
            "activity and a timestamp, so nothing is removed."
        )
    parts = []
    if finding.missing:
        what = listing([f"{_events_of(n)} without {label}" for label, n in finding.missing])
        one = sum(n for _, n in finding.missing) == 1
        verb, it = ("is", "it") if one else ("are", "they")
        parts.append(f"{what[0].upper()}{what[1:]} {verb} removed: {it} cannot be placed in the sequence.")
    if finding.empty_rows:
        lines = "1 empty row is" if finding.empty_rows == 1 else f"{format_value(finding.empty_rows)} empty rows are"
        parts.append(f"{lines} skipped.")
    return " ".join(parts) or None


def duplicates_note(finding: CleaningFinding) -> str:
    """One sentence above the duplicates checkbox."""
    dup = finding.duplicates
    verb = "equals" if dup.n == 1 else "equal"
    return (
        f"{_events_of(dup.n)} ({_share(dup.n, finding.n_events)}) {verb} another "
        f"event of the same case in every column{duplicate_activities(dup, format_value)}."
    )


def duplicates_help(finding: CleaningFinding) -> str:
    """Tooltip of the duplicates checkbox: which events, an example, what the
    timestamps hint at, and what the tick does."""
    dup = finding.duplicates
    parts = []
    if dup.example is not None:
        case, activity, times = dup.example
        repeated = {2: "twice", 3: "three times"}.get(times, f"{times} times")
        parts.append(f"Example: in the case '{case}', '{activity}' occurs {repeated} with the same values.")
    if dup.precision is not None:
        parts.append(_PRECISION_HINTS[dup.precision])
    text = " ".join(parts)
    return (
        f"{text} Whether they were recorded twice or really happened more than once "
        "is not in the data. Without the tick, each stays an event of its own."
    ).strip()


def placeholder_note(finding: CleaningFinding) -> str:
    """One sentence above the placeholder checkbox."""
    total = sum(n for _, n in finding.placeholders)
    values = ", ".join(f"'{value}' ({format_value(n)})" for value, n in finding.placeholders)
    return f"For {_events_of(total)} ({_share(total, finding.n_events)}) the resource is a placeholder: {values}."


def placeholder_help(finding: CleaningFinding) -> str:
    """Tooltip of the placeholder checkbox: what either choice means."""
    total = sum(n for _, n in finding.placeholders)
    these = "this event has" if total == 1 else "these events have"
    if len(finding.placeholders) == 1:
        kept = f"'{finding.placeholders[0][0]}' becomes a resource node that they all hang on"
    else:
        kept = "each of these values becomes a resource node that all its events hang on"
    return f"Treated as missing, {these} no resource in the graph. Kept, {kept}."


def build_preprocessing_config(
    *,
    case: Optional[str] = None,
    activity: Optional[str] = None,
    timestamp: Optional[str] = None,
    resource: Optional[str] = None,
    dayfirst: Optional[bool] = None,
    epoch_unit: str = AUTO_EPOCH_UNIT,
    assume_tz: str = "UTC",
    lifecycle_keep: Sequence[str] = (),
    activity_prefixes: Sequence[str] = (),
    activity_pattern: str = "",
    merge_case_variants: Union[bool, tuple[str, ...], None] = None,
    drop_duplicate_events: Optional[bool] = None,
    resource_placeholders_as_missing: Optional[bool] = None,
) -> PreprocessingConfig:
    """Translate widget values into a :class:`PreprocessingConfig`.

    An empty selection means "off" and becomes ``None``. A role already named
    like the standard column is dropped, since renaming it onto itself would
    only clutter the action log. ``dayfirst`` stays ``None`` unless the user
    was asked (see :func:`read_timestamp_column`): then the values decide.
    ``assume_tz`` is only asked for values without a time zone; everything is
    stored as UTC. No explicit format is offered, and no variant filter (see
    :class:`FilterFinding`). The section on duplicates and gaps always passes
    its answers (it showed what it found), so the run does not warn about them.
    """

    def role(source: Optional[str], standard: str) -> Optional[str]:
        """The role's source column, or ``None`` if it has the standard name."""
        if not source or source == standard:
            return None
        return source

    resource_source = None if resource == NO_RESOURCE_OPTION else resource
    column_mapping = ColumnMapping(
        case=role(case, CASE_COLUMN),
        activity=role(activity, ACTIVITY_COLUMN),
        timestamp=role(timestamp, TIMESTAMP_COLUMN),
        resource=role(resource_source, RESOURCE_COLUMN),
    )
    return PreprocessingConfig(
        mapping=column_mapping if column_mapping.role_items() else None,
        dayfirst=dayfirst,
        timestamp_unit=None if epoch_unit == AUTO_EPOCH_UNIT else epoch_unit,
        assume_tz=assume_tz,
        lifecycle_keep=tuple(lifecycle_keep) or None,
        activity_keep_prefixes=tuple(activity_prefixes) or None,
        # Kept as typed: blanks can belong to the expression. Only blanks alone are no pattern.
        activity_keep_pattern=activity_pattern if activity_pattern.strip() else None,
        merge_case_variants=merge_case_variants,
        drop_duplicate_events=drop_duplicate_events,
        resource_placeholders_as_missing=resource_placeholders_as_missing,
    )


# ---------------------------------------------------------------------------
# Mapping step
# ---------------------------------------------------------------------------
def options_from_widgets(values: Mapping[str, Any]) -> GraphOptions:
    """The building blocks the switches describe; a missing switch keeps its
    default, so this works before the widgets are seeded. A chain counts only
    where the form can have one (:func:`chain_possible`)."""
    changes = {field: values.get(key) for key, field in MAP_SWITCH_KEYS.items()}
    for field, (form_key, chain_key) in MAP_FORM_KEYS.items():
        form = values.get(form_key)
        if form is None:
            continue
        chain = values.get(chain_key)
        if chain is None:
            chain = form_and_chain(getattr(DEFAULT_OPTIONS, field))[1]
        changes[field] = _CHAINED[form] if chain and chain_possible(field, form) else form
    return DEFAULT_OPTIONS.override(**changes)


def widget_values(options: GraphOptions) -> dict[str, Any]:
    """The switch values that describe ``options``: what a preset writes into
    the session state."""
    values: dict[str, Any] = {key: getattr(options, field) for key, field in MAP_SWITCH_KEYS.items()}
    for field, (form_key, chain_key) in MAP_FORM_KEYS.items():
        values[form_key], values[chain_key] = form_and_chain(getattr(options, field))
    return values


def preset_for_widgets(values: Mapping[str, Any]) -> str:
    """Which preset the switches currently equal, or :data:`CUSTOM_PRESET`."""
    return options_from_widgets(values).preset_name() or CUSTOM_PRESET


#: What each preset puts into the graph, as the line under the preset bar
#: and the tooltip say it. Each builds on the one before.
PRESET_CONTENTS: dict[str, str] = {
    "minimal": (
        "cases and their events in order (the trace), each activity as a node "
        "with the process map, and the attributes as nodes. Resource and timestamp "
        "are plain values on the event. The smallest graph, for example for "
        "machine learning on large logs."
    ),
    "standard": (
        "Minimal, plus each resource as a node, directly-follows on resources and "
        "attributes, “Link back to case” and “Case order”."
    ),
    "full": "Standard, plus each timestamp as a node of its own with directly-follows.",
}

_PRESET_NAMES = {"minimal": "Minimal", "standard": "Standard", "full": "Full"}
_SMALLER_PRESET = {"standard": "minimal", "full": "standard"}


def preset_note(name: str, sizes: Mapping[str, int]) -> str:
    """The line under the preset bar: what the chosen preset holds and, on
    this log, how much larger it makes the graph than the preset before it.

    ``sizes`` are the expected triples per preset, empty where the settings
    describe no mapping. They are estimates: within a fraction of a percent
    on large logs, but on logs of a few hundred events each one can be off by
    some percent, so the difference is rounded to 5 % and called an estimate.
    """
    if name not in PRESET_CONTENTS:
        return "Custom: your own mix of the settings below. A preset sets them all again."
    text = f"{_PRESET_NAMES[name]}: {PRESET_CONTENTS[name]}"
    smaller = _SMALLER_PRESET.get(name)
    if smaller and sizes.get(name) and sizes.get(smaller):
        growth = round((sizes[name] / sizes[smaller] - 1) * 20) / 20
        if growth < 0.05:
            text += f" Estimated for this log: about as many triples as {_PRESET_NAMES[smaller]}."
        else:
            text += (
                f" Estimated for this log: about {percent(growth, 0)} more triples than "
                f"{_PRESET_NAMES[smaller]}."
            )
    return text


def schema_counts(report, included: Sequence[str], resource_cases: Optional[int] = None) -> SchemaCounts:
    """What the log puts into each part of the structure, for the schema drawing.

    ``report`` is the ``DataQualityReport`` of the preprocessed log;
    ``included`` the attribute columns the user kept; ``resource_cases`` the
    cases with at least one resource, which bound the resource chain.
    """
    cardinality = report.column_cardinality
    missing = report.missing_per_column

    def filled(column: str, total: int) -> int:
        """How many of ``total`` events have a value in ``column``."""
        return max(0, total - int(missing.get(column, 0)))

    resources = cardinality.get(RESOURCE_COLUMN)
    case_columns = [c for c in included if str(c).startswith("case:")]
    event_columns = [c for c in included if not str(c).startswith("case:")]
    return SchemaCounts(
        cases=int(report.n_cases),
        events=int(report.n_events),
        activities=int(report.n_activities),
        resources=resources,
        timestamps=int(cardinality.get(TIMESTAMP_COLUMN, 0)),
        event_attribute_columns=len(event_columns),
        case_attribute_columns=len(case_columns),
        attribute_values=sum(int(cardinality.get(c, 0)) for c in included),
        resource_events=None if resources is None else filled(RESOURCE_COLUMN, int(report.n_events)),
        # A case attribute has one value per case; counted on its rows, a gap
        # would count every event of the case, so the cases stand in for it.
        attribute_occurrences=sum(filled(c, int(report.n_events)) for c in event_columns)
        + int(report.n_cases) * len(case_columns),
        resource_cases=None if resources is None else resource_cases,
    )


# ---------------------------------------------------------------------------
# The legends under the two drawings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LegendItem:
    """One sample in the line under a drawing: its ``shape`` (``filled``,
    ``outlined``, ``dashed``, ``frame``, ``loop`` or ``across``) and what it
    means."""

    shape: str
    meaning: str


def _drawn_levels(options: GraphOptions, counts: Optional[SchemaCounts]) -> list[str]:
    """The forms of the kinds of value the drawings show: the resource only
    with a resource column, the attributes only with a chosen column, as in
    ``report.absent_parts``."""
    levels = [options.activity, options.timestamp]
    if counts is None or counts.resources is not None:
        levels.append(options.resource)
    if counts is None or counts.attribute_columns:
        levels.append(options.attributes)
    return levels


def _has_chain(options: GraphOptions, levels: Sequence[str]) -> bool:
    """Whether the drawing has a directly-follows edge (trace or chained level)."""
    return options.event_chain or any(chained(level) for level in levels)


def schema_legend(options: GraphOptions, counts: Optional[SchemaCounts] = None) -> list[LegendItem]:
    """The line under the graph schema: only the shapes it draws right now.

    The meanings also stand in the folded "How to read the graph schema",
    but the dashed lines need saying where they are drawn. Case and event are
    always filled boxes.
    """
    levels = _drawn_levels(options, counts)
    items = [LegendItem("filled", "one node per event or case")]
    if any(level in ("node", "chain") for level in levels):
        items.append(LegendItem("outlined", "one node per value"))
    if "literal" in levels:
        items.append(LegendItem("dashed", "a literal"))
    if _has_chain(options, levels):
        items.append(LegendItem("loop", "directly-follows, its dashes move"))
        if options.chains_across_cases:
            items.append(LegendItem("across", "violet: also into the next case"))
    return items


def preview_legend(options: GraphOptions, counts: Optional[SchemaCounts] = None) -> list[LegendItem]:
    """The line under the preview of a case: only the shapes it draws."""
    levels = _drawn_levels(options, counts)
    items = [
        LegendItem("frame", "one case, with what exists only for it"),
        LegendItem("filled", "belongs to one event or case"),
    ]
    if any(level in ("node", "chain") for level in levels):
        items.append(LegendItem("outlined", "shared by the events with that value"))
    if "literal" in levels:
        items.append(LegendItem("dashed", "a literal"))
    if options.chains_across_cases and options.event_chain:
        items.append(LegendItem("across", "violet: the trace into the next case"))
    return items


def build_auto_mapping(
    df: pd.DataFrame,
    base: str,
    excluded: Sequence[str] = (),
    options: Optional[GraphOptions] = None,
) -> Document:
    """The mapping for ``options`` (default preset if ``None``), without the
    excluded columns.

    Dropping them from the frame the generator sees reuses its tested
    invariants; ``map_log`` may still run on the full frame afterwards, because
    it only reads the columns the mapping references.

    :raises MappingError: on a bad base IRI.
    """
    drop = [column for column in excluded if column in df.columns]
    return generate_default_mapping(df.drop(columns=drop), base=base, options=options)


def yarrrml_file_name(source_name: Optional[str], options: GraphOptions) -> str:
    """Download name of the generated mapping: ``log.xes`` with the standard
    preset becomes ``log_standard.yml``, a custom mix ``log_custom.yml``, so a
    saved file says which structure it maps."""
    return f"{_log_stem(source_name)}_{options.preset_name() or 'custom'}.yml"


# ---------------------------------------------------------------------------
# Export step
# ---------------------------------------------------------------------------
def _log_stem(source_name: Optional[str]) -> str:
    """The source filename without its log suffixes, multi-suffixes included
    (``log.xes.gz`` and ``log.csv.gz`` both become ``log``)."""
    stem = Path(source_name).name if source_name else ""
    while True:
        lowered = stem.lower()
        for suffix in (".gz", ".xes", ".csv"):
            if lowered.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        else:
            break
    return stem or "event_log"


def default_export_path(source_name: Optional[str]) -> str:
    """Derive ``exports/<stem>.ttl`` from the source filename."""
    return f"exports/{_log_stem(source_name)}.ttl"


def is_local_url(url: Optional[str]) -> bool:
    """Whether the browser shows the tool from this computer (``localhost``).

    Then the user's Downloads folder is this computer's. Hosted on a server or
    unknown (tests), the files only reach the user through the browser.
    """
    if not url:
        return False
    host = urlsplit(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")


def downloads_folder() -> Optional[Path]:
    """This computer's Downloads folder, ``None`` where there is none."""
    folder = Path.home() / "Downloads"
    return folder if folder.is_dir() else None


def default_export_name(source_name: Optional[str]) -> str:
    """``<stem>.ttl``: the file name the graph of the loaded log gets."""
    return f"{_log_stem(source_name)}.ttl"


def export_path_problem(path_text: str) -> Optional[str]:
    """Why the typed path cannot take the Turtle file, or ``None``.

    The file is Turtle whatever its name; another ending (``graph.tt``, or
    ``.nt``, which says N-Triples) does not harm it, but programs that go by
    the ending would not know or would misread it.
    """
    path = path_text.strip()
    if not path:
        return "Please give a path for the file."
    if not path.lower().endswith(".ttl"):
        return "The graph is written as Turtle: the name must end in .ttl."
    return None


def file_name_problem(name: str) -> Optional[str]:
    """Why a typed file name cannot go into the Downloads folder, or ``None``."""
    name = name.strip()
    if not name:
        return "Please give a file name."
    if "/" in name or "\\" in name:
        return "Only a file name here. For another folder, choose “Another folder”."
    return export_path_problem(name)


#: The two ways the mapping step can produce the graph.
OUTPUT_MEMORY = "memory"
OUTPUT_FILE = "file"

def default_stream_path(source_name: Optional[str]) -> str:
    """Derive ``exports/<stem>.nt`` from the source filename (file mode)."""
    return f"exports/{_log_stem(source_name)}.nt"


def stream_target(path_text: str, compress: bool) -> str:
    """The file the streaming run writes: the typed path, ``.gz`` added if compressed.

    The path field holds the N-Triples name; the checkbox decides the packing,
    so ticking it never leaves a ``.nt`` name on a gzip file or the reverse.
    """
    path = _without_gz(path_text.strip())
    if not path:
        return ""
    return f"{path}.gz" if compress else path


def stream_path_problem(path_text: str) -> Optional[str]:
    """Why the typed path cannot take a streamed graph, or ``None``."""
    path = _without_gz(path_text.strip())
    if not path:
        return "Please give a path for the file."
    if not path.lower().endswith(".nt"):
        return (
            "“Straight into a file” writes N-Triples: the path must end in .nt (for gzip, "
            "tick the box below)."
        )
    return None


#: What follows the last RMLMapper block, as a share of the blocks' time:
#: reading the triples into rdflib plus the check against the log in memory,
#: merging the sorted parts into the file in file mode (sorting happens block
#: by block, so it counts with the blocks). Measured with Full: BPI
#: 2012 reading 50.2 s + check 4.7 s after 86.8 s of blocks (0.63), BPIC12_A
#: 11.7 + 0.7 after 24.3 (0.51); merging 1.3 s after 114 s (BPI 2012), 24 s
#: after about 1,100 s (BPI 2017). In the GUI, BPI 2012 read for 60 s after
#: 78 s of blocks (0.77), hence a little more than the scripts measured.
AFTER_BLOCKS_SHARE = {OUTPUT_MEMORY: 0.7, OUTPUT_FILE: 0.02}

#: The bar never shows full before the run is over.
_MOST_SHOWN = 0.97


def time_left(seconds: float) -> str:
    """The time left as words, such as ``about 1 min 30 s left``.

    Rounded so the figure does not flicker, yet fine enough below five
    minutes to be seen counting down; empty once the estimate has run out.
    """
    if seconds <= 0:
        return ""
    if seconds < 10:
        return "a few seconds left"
    if seconds < 55:
        return f"about {round(seconds / 10) * 10} s left"
    if seconds < 285:
        minutes, half = divmod(round(seconds / 30), 2)
        return f"about {minutes} min 30 s left" if half else f"about {minutes} min left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min left"
    return f"about {minutes // 60} h {minutes % 60} min left"


def run_progress(
    marks: Sequence[tuple[str, int, int, float]], now: float, mode: str = OUTPUT_MEMORY
) -> tuple[float, str]:
    """The bar of a mapping run: how full, and one line on what happens now.

    ``marks`` are the calls of the run's progress callback as ``(label, done,
    total, seconds since the start)``; each reports a step that has just
    ended (``starting``, ``table``, ``yarrrml-parser``, every RMLMapper block,
    ``reading`` or ``merging``). ``now`` is the time since the start. The line
    names the phase in words, the part among the RMLMapper blocks, and the
    time left once a block has shown how long one takes: the remaining blocks
    at that pace, plus what follows them (:data:`AFTER_BLOCKS_SHARE`).
    """
    last = marks[-1][0] if marks else "starting"
    if last in ("starting", "table"):
        return 0.02, "Preparing the log"
    if last in ("reading", "merging"):
        doing = "Checking the graph against the log" if last == "reading" else "Writing the file"
        return _MOST_SHOWN, doing
    # Blocks: the table and yarrrml-parser make two steps, the run ends with
    # one more, every block is one in between.
    _, done, total, at = marks[-1]
    parts = max(1, total - 3)
    parts_done = max(0, done - 2)
    started = next(at for label, *_, at in marks if label == "yarrrml-parser")
    if parts_done == 0:
        # map_log plans its blocks after reporting yarrrml-parser, so how
        # many parts there are is known only once the first one is done.
        return 0.05, "Creating the triples"
    per_part = (at - started) / parts_done
    after = AFTER_BLOCKS_SHARE.get(mode, 0.0) * per_part * parts
    if parts_done < parts:
        doing = f"Creating the triples, part {parts_done + 1} of {parts}"
        current = max(per_part - (now - at), 0.0)
        left = (parts - parts_done - 1) * per_part + current + after
    else:
        doing = "Loading the graph" if mode == OUTPUT_MEMORY else "Writing the file"
        left = after - (now - at)
    fraction = min(now / (now + max(left, 0.0)), _MOST_SHOWN) if now > 0 else 0.05
    shown = time_left(left)
    return fraction, f"{doing}, {shown}" if shown else doing


def written_to(path_text: str) -> str:
    """Where a typed path puts the file: absolute, ``~`` expanded. A relative
    path lies in the tool's folder, which nobody can tell from the field."""
    return str(Path(path_text.strip()).expanduser().absolute())


def should_offer_download(size_bytes: int, limit: int = DOWNLOAD_LIMIT_BYTES) -> bool:
    """Whether the exported file is small enough for an in-browser download."""
    return size_bytes <= limit


#: What a changed step leaves behind for the steps after it, by step.
_STALE_NOTES = {
    2: (
        "The settings of step 2, Preprocessing, changed after its last run. "
        "The steps after it still use the log of that run. Run step 2 again "
        "to use the new settings."
    ),
    3: (
        "The settings of step 3, Mapping, changed after its last run. The "
        "export writes the graph of that run. Run step 3 again to use the "
        "new settings."
    ),
}


def stale_note(step: int) -> str:
    """The warning for a later step when ``step`` changed without a new run."""
    return _STALE_NOTES[step]


def human_size(n_bytes: int) -> str:
    """Format a byte count with one decimal in SI units, e.g. ``'111.3 MB'``.

    Matches the format used by ``ExportResult.summary()``.
    """
    return byte_size(n_bytes)


#: A zero-width space: an invisible place where the browser may break a line.
BREAK_OPPORTUNITY = "​"


def wrappable_name(name: str) -> str:
    """``name`` with a line break allowed after every ``_``, ``-`` and ``/``.

    For the sidebar, 256 pixels wide by default. Browsers do not break at an
    underscore, so ``BPI_Challenge_2019_Auszug_13700_Cases.xes`` wrapped
    mid-word. Shortening the name instead has to cut it to about 27
    characters, which drops exactly the part that tells an extract from the
    full log.
    """
    return "".join(ch + BREAK_OPPORTUNITY if ch in "_-/" else ch for ch in name)


def missing_effect(column: str, options: GraphOptions) -> str:
    """What the graph lacks for an event without a value in ``column``.

    Case, activity and timestamp are never missing here: the preprocessing
    removes events without them. What is left is the resource and the
    attribute columns, whose missing value costs only that column's triple.
    """
    if column == RESOURCE_COLUMN:
        if options.resource == "literal":
            return "No resource literal (elkg:resourceValue)."
        text = "No edge to a resource (elkg:hasResource)."
        if chained(options.resource):
            text += " Directly-follows between resources passes over these events."
        return text
    if str(column).startswith("case:"):
        return "Their case has no value of this column."
    if options.attributes == "literal":
        return "No value of this column (attr: literal)."
    text = "No value of this column (elkg:hasAttributeValue)."
    if chained(options.attributes):
        text += " Its directly-follows passes over these events."
    return text


def missing_rows(
    empty: Mapping[str, int],
    names: Mapping[str, str],
    options: GraphOptions,
    in_file: Optional[Mapping[str, str]] = None,
) -> list[tuple[str, str, str]]:
    """One row per column with missing values, for the table after the run.

    Each row holds the column, how many events lack a value and what the graph
    lacks for them.

    The name is the one in the file. ``empty`` is ``MappingResult.empty_cells``
    (keyed by the simplified name), ``names`` maps those back to the names in
    the preprocessed log (``org:resource``), and ``in_file`` maps those to the
    names in the file where the preprocessing renamed a column (``resource``).
    """
    in_file = in_file or {}
    rows = []
    for column, n in empty.items():
        if n:
            name = names.get(column, column)
            rows.append((in_file.get(name, name), count(n), missing_effect(name, options)))
    return rows
