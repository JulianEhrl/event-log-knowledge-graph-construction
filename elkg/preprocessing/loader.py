"""Reads an event log from disk into a raw DataFrame.

Dispatches by file type: XES, CSV, or a zip holding exactly one of those. For
CSV it detects the separator and encoding, because a wrong separator does not
raise, it silently yields one useless column. Deliberately thin: renaming,
typing and timezones all happen afterwards in :mod:`elkg.preprocessing.schema`.
"""

from __future__ import annotations

import csv
import gzip
import re
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pm4py

from elkg.text import listing, plural

# Candidates tried when sniffing a CSV file, in order of preference.
CSV_SEPARATORS: tuple[str, ...] = (",", ";", "\t", "|")
CSV_ENCODINGS: tuple[str, ...] = ("utf-8", "cp1252", "latin-1")

#: Recognised as XES. ``.xml`` is a widespread alias for it. Careful with the
#: 4TU downloads: those ship a ``DATA.xml`` of *metadata* beside the log, so an
#: ``.xml`` in such a folder is more likely the description than the data --
#: see :func:`_not_a_xes_log`.
XES_EXTENSIONS: tuple[str, ...] = (".xes", ".xes.gz", ".xml", ".xml.gz")
CSV_EXTENSIONS: tuple[str, ...] = (".csv", ".csv.gz")

_SNIFF_BYTES = 64 * 1024
_SNIFF_LINES = 20

#: Zip members that are packaging noise rather than data.
_ARCHIVE_NOISE = ("__MACOSX/", ".DS_Store")

#: The words pandas reads as missing by default ('NA', 'NULL', 'None', 'N/A',
#: 'nan', …), in every column. The loader keeps them where they are text: the
#: Sepsis log has a case 'NA', Hospital Billing cases 'NAN' and 'NONE', and in a
#: CSV those cases would silently lose every event. Where the rest of a column
#: is numbers (an R export writes NA for a missing amount), they stay missing.
NA_WORDS = frozenset({
    "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
    "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
})

#: A number written with a leading zero ('007', '01067') is an identifier or a
#: code. Read as a number it loses the zero, and with it its value and its IRI.
_LEADING_ZERO = re.compile(r"[+-]?0\d")

#: A whole number as a CSV file writes it: no point, no exponent.
_WHOLE_NUMBER = re.compile(r"[+-]?\d+")

#: The range of Int64, the dtype whole numbers with gaps are read into.
_INT64_RANGE = (-(2**63), 2**63 - 1)

#: Below this, a float64 holds every whole number exactly (2**53).
_EXACT_FLOAT_LIMIT = 2**53


class LoaderError(ValueError):
    """Raised for unsupported file types or unreadable event-log files."""


def _read_xes(path: Path, **kwargs):
    """``pm4py.read_xes`` without its console output.

    pm4py draws a progress bar and warns that an optional faster backend is
    not installed. Neither says anything about the log, and on the command
    line both would land between the tool's own warnings. Switching them off
    leaves the parsed log as it is.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*`r4pm`.*")
        warnings.filterwarnings("ignore", message=r".*line-by-line backend.*")
        return pm4py.read_xes(str(path), show_progress_bar=False, **kwargs)


def _to_dataframe(log) -> pd.DataFrame:
    """Coerce a pm4py return value into a DataFrame.

    ``pm4py.read_xes`` returns a DataFrame on current versions but an ``EventLog``
    object on older ones. Handle both so we are not pinned to a single pm4py release.
    """
    if isinstance(log, pd.DataFrame):
        return log
    return pm4py.convert_to_dataframe(log)


def _not_a_xes_log(path: Path) -> Optional[str]:
    """Return a reason when the file is XML but not an event log.

    pm4py fails on such a file deep inside its parser ("object of type
    'NoneType' has no len()"), which tells the user nothing. The common way to
    get here is a 4TU download: every one of them holds a ``DATA.xml`` of
    metadata next to the log, and ``.xml`` is a XES alias here, so the wrong
    file is one click away. Reads the root tag only, so the cost is the same
    for a 700 MB log.
    """
    import xml.etree.ElementTree as ET

    opener = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            for _, element in ET.iterparse(handle, events=("start",)):
                root = element.tag.rsplit("}", 1)[-1]  # drop any namespace
                if root == "log":
                    return None  # a real log; whatever failed is something else
                return (
                    f"its root element is <{root}>, not <log>. The file is "
                    "XML, but no XES event log. The 4TU downloads put a "
                    "metadata file 'DATA.xml' next to the log. Load the .xes "
                    "or .xes.gz file from the same folder instead"
                )
    except Exception:
        return None  # not readable as XML either; the parser error stands
    return None


def load_xes(path: Union[str, Path], notes: Optional[list[str]] = None) -> pd.DataFrame:
    """Load an XES (or ``.xes.gz`` / ``.xml``) file into a standard-column frame.

    Traces without a ``concept:name`` make pm4py emit no case column at all, and
    the GUI cannot repair that: there is no column to pick. The file is then
    re-read as a legacy log and the trace position becomes the case id.
    """
    from .schema import CASE_COLUMN  # local import: schema imports nothing from here

    path = Path(path)
    if not path.exists():
        raise LoaderError(f"XES file not found: {path}")
    try:
        df = _to_dataframe(_read_xes(path))
    except LoaderError:
        raise
    except Exception as exc:  # pm4py raises a zoo of parser errors
        reason = _not_a_xes_log(path) or exc
        raise LoaderError(f"Cannot read the XES file {path.name}: {reason}") from exc

    if CASE_COLUMN not in df.columns:
        df = _read_xes_with_trace_ids(path)
        if notes is not None:
            notes.append(
                "The XES traces have no 'concept:name' attribute, so the position of "
                "each trace was used as its case ID"
            )
    return _declared_integers(df, path, notes)


def _declared_integers(
    df: pd.DataFrame, path: Path, notes: Optional[list[str]]
) -> pd.DataFrame:
    """Read the ``<int>`` attributes that pandas turned into floats as integers.

    A column with a gap is float64 in pandas, so ``12`` became ``12.0``, then
    ``"12.0"^^xsd:double`` and an IRI ending in ``12.0``. Whether the file meant
    an integer cannot be told from the frame: a ``<float>`` with whole values
    (BPI 2017 ``RequestedAmount``) looks the same. The file says it, so the tag
    of each such key is looked up there. Only columns whose values are all
    whole numbers below 2**53 qualify, so a clean log is not read again.
    """
    wanted: dict[tuple[str, str], int] = {}
    for position in range(df.shape[1]):
        column = df.iloc[:, position]
        if not pd.api.types.is_float_dtype(column) or not column.isna().any():
            continue
        values = column.dropna()
        if values.empty or not (values % 1 == 0).all():
            continue
        if not (values.abs() < _EXACT_FLOAT_LIMIT).all():
            continue  # digits already lost: the precision warning speaks for ids
        name = str(df.columns[position])
        level = ("trace", name[len("case:"):]) if name.startswith("case:") else ("event", name)
        wanted[level] = position
    if not wanted:
        return df
    declared = _declared_tags(path, set(wanted))
    converted = []
    for level, position in wanted.items():
        if declared.get(level) == "int":
            df.isetitem(position, df.iloc[:, position].astype("Int64"))
            converted.append(str(df.columns[position]))
    if converted and notes is not None:
        notes.append(_integer_note(converted))
    return df


def _declared_tags(path: Path, wanted: set[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """The tag (``int``, ``float``, …) each ``(level, key)`` first has in the file.

    ``level`` is ``trace`` or ``event``; a ``<global>`` declaration counts for
    its scope. Stops as soon as every key is found. Anything unreadable gives
    no answer, and the columns stay as pm4py read them.
    """
    import xml.etree.ElementTree as ET

    found: dict[tuple[str, str], str] = {}
    owners: list[Optional[str]] = []  # whose attributes the open element holds
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as handle:
            for event, element in ET.iterparse(handle, events=("start", "end")):
                if event == "end":
                    owners.pop()
                    element.clear()
                    continue
                tag = element.tag.rsplit("}", 1)[-1]
                key = element.get("key")
                owner = owners[-1] if owners else None
                if key is not None and owner is not None:
                    found.setdefault((owner, key), tag)
                    if wanted <= found.keys():
                        break
                if tag in ("trace", "event"):
                    owners.append(tag)
                elif tag == "global":
                    owners.append(element.get("scope", "event"))
                else:
                    owners.append(None)  # nested attributes are no columns
    except Exception:
        return {}
    return {level: tag for level, tag in found.items() if level in wanted}


def _integer_note(columns: list[str]) -> str:
    """The note on columns of whole numbers with gaps read as integers."""
    if len(columns) == 1:
        return (
            f"Read the column '{columns[0]}' of whole numbers with gaps as "
            "integers, not as decimals"
        )
    names = listing([f"'{name}'" for name in columns])
    return (
        f"Read {plural(len(columns), 'column')} of whole numbers with gaps as "
        f"integers, not as decimals: {names}"
    )


def _read_xes_with_trace_ids(path: Path) -> pd.DataFrame:
    """Re-read an XES file, labelling every trace by its position.

    Only reached for logs whose traces have no attributes at all, so the extra
    parse costs nothing in the normal case.
    """
    try:
        log = _read_xes(path, return_legacy_log_object=True)
        for position, trace in enumerate(log):
            trace.attributes["concept:name"] = str(position)
        return pm4py.convert_to_dataframe(log)
    except Exception as exc:
        raise LoaderError(
            f"The XES file {path.name} holds no case ids, and none could be "
            f"derived from its traces either: {exc}"
        ) from exc


def is_csv(path: Union[str, Path]) -> bool:
    """True for ``.csv`` / ``.csv.gz`` paths (used to decide whether to sniff)."""
    name = Path(path).name.lower()
    return name.endswith(CSV_EXTENSIONS)


def is_xes(path: Union[str, Path]) -> bool:
    """True for paths this loader treats as XES (including the ``.xml`` alias)."""
    return Path(path).name.lower().endswith(XES_EXTENSIONS)


def _read_sample(path: Path) -> bytes:
    """Read the first chunk of a (possibly gzipped) file for format sniffing."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as handle:  # type: ignore[operator]
        return handle.read(_SNIFF_BYTES)


def sniff_csv_format(path: Union[str, Path]) -> tuple[str, str]:
    """Guess ``(separator, encoding)`` of a CSV file from its first lines.

    Reading a semicolon file with a comma does not raise: pandas returns a
    single column and the load looks fine. Guessing wrong is worse than not
    guessing, so a separator is accepted only when it splits *every* sampled
    line into the same number of fields. Otherwise the comma default stands.
    """
    path = Path(path)
    if not path.exists():
        raise LoaderError(f"CSV file not found: {path}")
    sample = _read_sample(path)

    # latin-1 decodes any byte sequence, so this loop always terminates.
    encoding = CSV_ENCODINGS[-1]
    text = sample.decode(encoding)
    for candidate in CSV_ENCODINGS:
        try:
            text = sample.decode(candidate)
        except UnicodeDecodeError:
            continue
        encoding = candidate
        break

    lines = text.splitlines()
    # A truncated sample ends mid-record; that line would skew the field count.
    if len(sample) >= _SNIFF_BYTES and len(lines) > 1:
        lines = lines[:-1]
    lines = [line for line in lines if line.strip()][:_SNIFF_LINES]
    if not lines:
        return ",", encoding

    separator, widest = ",", 1
    for candidate in CSV_SEPARATORS:
        try:
            widths = {len(row) for row in csv.reader(lines, delimiter=candidate)}
        except csv.Error:
            continue
        if len(widths) != 1:
            continue  # inconsistent row lengths, not the real separator
        (width,) = widths
        if width > widest:
            separator, widest = candidate, width
    return separator, encoding


def _reject_unsplit_frame(df: pd.DataFrame, path: Path, sep: str) -> None:
    """Refuse a *guessed* separator that clearly did not split the file.

    One ragged line in the first 64 KB sends sniffing back to the comma, and
    the result is a single column named ``'case;activity;timestamp'``. That name
    is the giveaway, and a message beats a graph built from garbage. An explicit
    separator is never questioned.

    :raises LoaderError: on one column whose name still holds a candidate.
    """
    if df.shape[1] != 1:
        return
    label = str(df.columns[0])
    found = [c for c in CSV_SEPARATORS if c != sep and c in label]
    if not found:
        return
    shown = ", ".join(repr(c) for c in found)
    raise LoaderError(
        f"With the separator {sep!r}, the CSV file {path.name} reads as a "
        f"single column {label!r}, whose name still contains {shown}. The file "
        f"is probably separated by {found[0]!r}. Please set the separator "
        "explicitly."
    )


def load_csv_with_format(
    path: Union[str, Path],
    sep: Optional[str] = None,
    encoding: Optional[str] = None,
    *,
    notes: Optional[list[str]] = None,
    **read_csv_kwargs,
) -> tuple[pd.DataFrame, str, str]:
    """Load a CSV and report the ``(separator, encoding)`` actually used.

    The sniffer sees only the first 64 KB, so a Windows-1252 byte further in
    would raise a bare ``UnicodeDecodeError`` and reach the GUI as a traceback.
    The remaining :data:`CSV_ENCODINGS` are tried in turn, and the one that
    worked is returned so callers can report the fallback.

    Numbers are then checked against their text (:func:`_exact_numbers`);
    ``notes`` receives a sentence for each column read differently from pandas.
    """
    path = Path(path)
    if not path.exists():
        raise LoaderError(f"CSV file not found: {path}")
    requested_encoding, requested_sep = encoding, sep
    if sep is None or encoding is None:
        guessed_sep, guessed_encoding = sniff_csv_format(path)
        sep = guessed_sep if sep is None else sep
        encoding = guessed_encoding if encoding is None else encoding

    candidates = [encoding]
    if requested_encoding is None:
        candidates += [e for e in CSV_ENCODINGS if e != encoding]
    # Only empty cells are missing on reading; NA_WORDS are sorted out below.
    read_csv_kwargs.setdefault("keep_default_na", False)
    read_csv_kwargs.setdefault("na_values", [""])
    last_error: Optional[UnicodeDecodeError] = None
    for candidate in candidates:
        try:
            df = pd.read_csv(path, sep=sep, encoding=candidate, **read_csv_kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except (OSError, ValueError) as exc:
            raise LoaderError(f"Cannot read the CSV file {path.name}: {exc}") from exc
        if requested_sep is None:
            _reject_unsplit_frame(df, path, sep)
        df = _missing_numbers(df)
        return _exact_numbers(df, path, sep, candidate, read_csv_kwargs, notes), sep, candidate
    raise LoaderError(
        f"The CSV file {path.name} could not be read with any of the "
        f"encodings {', '.join(candidates)}. Last error: {last_error}. Please "
        "set the encoding explicitly if you know it."
    )


def _missing_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """Read :data:`NA_WORDS` as missing where the rest of the column is numbers.

    A column of nothing but such words is missing throughout, as pandas would
    have read it. Everywhere else they stay the text they are.
    """
    for position in range(df.shape[1]):
        column = df.iloc[:, position]
        if not pd.api.types.is_object_dtype(column):
            continue
        words = column.isin(NA_WORDS)
        if not words.any():
            continue
        rest = column[~words].dropna()
        numbers = pd.to_numeric(rest, errors="coerce")
        if rest.empty:
            df.isetitem(position, column.mask(words))
        elif numbers.notna().all():
            df.isetitem(position, pd.to_numeric(column.mask(words), errors="coerce"))
    return df


def _exact_numbers(
    df: pd.DataFrame,
    path: Path,
    sep: str,
    encoding: str,
    read_csv_kwargs: dict,
    notes: Optional[list[str]],
) -> pd.DataFrame:
    """Read the number columns once more as text and keep what pandas lost.

    Two cases, both checked on the text the file holds:

    - a value with a leading zero (``007``, ``01067``) keeps the whole column
      text, because as a number the zero is gone and with it the value and IRI;
    - whole numbers in a column with gaps become ``Int64``, built from the text:
      pandas reads them as float64, which writes ``5.0`` and rounds beyond 2**53.

    Every other column stays as pandas read it, and a file without number
    columns is not read again. A caller choosing ``usecols`` or ``dtype``
    has decided the columns, so they are left alone.
    """
    if "usecols" in read_csv_kwargs or "dtype" in read_csv_kwargs:
        return df
    positions = [
        position
        for position in range(df.shape[1])
        if pd.api.types.is_numeric_dtype(df.iloc[:, position])
        and not pd.api.types.is_bool_dtype(df.iloc[:, position])
    ]
    if not positions:
        return df
    try:
        text = pd.read_csv(
            path,
            sep=sep,
            encoding=encoding,
            **dict(read_csv_kwargs, usecols=positions, dtype=str),
        )
    except (OSError, ValueError, UnicodeDecodeError):
        return df  # read once already, so this is not expected; keep pandas' reading
    if len(text) != len(df) or text.shape[1] != len(positions):
        return df

    integers: list[str] = []
    for index, position in enumerate(positions):
        raw = text.iloc[:, index]
        stripped = raw.str.strip()
        missing = (raw.isna() | stripped.eq("") | raw.isin(NA_WORDS)).to_numpy()
        present = stripped[~missing]
        if present.empty:
            continue
        name = str(df.columns[position])
        zeros = present[present.str.match(_LEADING_ZERO)]
        if not zeros.empty:
            df.isetitem(position, pd.Series(raw.mask(missing).to_numpy(), index=df.index))
            if notes is not None:
                notes.append(
                    f"Kept the column '{name}' as text, because its values have "
                    f"leading zeros (such as '{zeros.iloc[0]}')"
                )
            continue
        column = df.iloc[:, position]
        if not pd.api.types.is_float_dtype(column) or not missing.any():
            continue
        if not present.str.fullmatch(_WHOLE_NUMBER).all():
            continue  # the file writes decimals ('5.0', '7.5'): a float it is
        numbers = [int(value) for value in present]
        if min(numbers) < _INT64_RANGE[0] or max(numbers) > _INT64_RANGE[1]:
            continue
        values = np.zeros(len(raw), dtype=np.int64)
        values[~missing] = numbers
        exact = pd.arrays.IntegerArray(values, missing.copy())
        df.isetitem(position, pd.Series(exact, index=df.index))
        integers.append(name)
    if integers and notes is not None:
        notes.append(_integer_note(integers))
    return df


def load_csv(
    path: Union[str, Path],
    sep: Optional[str] = None,
    encoding: Optional[str] = None,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Load a CSV (or ``.csv.gz``) with pandas' type inference.

    ``sep`` and ``encoding`` default to detection; an explicit value wins.
    Identifier and timestamp columns are cleaned up later in ``coerce_types``.
    """
    df, _, _ = load_csv_with_format(path, sep, encoding, **read_csv_kwargs)
    return df


def _archive_members(path: Path) -> list[str]:
    """Names of the loadable event-log files inside a zip archive."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (zipfile.BadZipFile, OSError) as exc:
        raise LoaderError(f"Cannot open the archive {path.name}: {exc}") from exc
    return [
        name
        for name in names
        if not name.endswith("/")
        and not any(noise in name for noise in _ARCHIVE_NOISE)
        and not Path(name).name.startswith("._")
        and (is_csv(name) or is_xes(name))
    ]


def _load_from_archive(
    path: Path,
    *,
    csv_sep: Optional[str],
    csv_encoding: Optional[str],
    notes: Optional[list[str]],
) -> pd.DataFrame:
    """Load the single event log inside a zip archive.

    The 4TU library ships most logs zipped. Only an unambiguous archive is
    accepted: with more than one log inside, the choice would be ours.
    """
    members = _archive_members(path)
    if not members:
        raise LoaderError(
            f"The archive {path.name} holds no .xes or .csv file. Unpack it "
            "and load the event log directly."
        )
    if len(members) > 1:
        listed = ", ".join(sorted(members)[:5])
        more = "" if len(members) <= 5 else f", … ({len(members)} in all)"
        raise LoaderError(
            f"The archive {path.name} holds several event logs ({listed}{more}). "
            "Unpack it and load the one you want."
        )
    member = members[0]
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(path) as archive:
            # ``extract`` sanitises absolute paths and '..' segments itself.
            extracted = Path(archive.extract(member, tmp))
        if notes is not None:
            notes.append(f"Unpacked '{member}' from the archive {path.name}")
        return load_event_log_with_notes(
            extracted, csv_sep=csv_sep, csv_encoding=csv_encoding, notes=notes
        )[0]


def load_event_log_with_notes(
    path: Union[str, Path],
    *,
    csv_sep: Optional[str] = None,
    csv_encoding: Optional[str] = None,
    notes: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load an event log plus notes on what the loader decided by itself: detected
    CSV format, encoding fallback, archive member, recovered case id.

    The pipeline copies them into its action log instead of re-deriving them.
    """
    path = Path(path)
    notes = [] if notes is None else notes
    if is_xes(path):
        return load_xes(path, notes), notes
    if is_csv(path):
        numbers: list[str] = []
        df, sep, encoding = load_csv_with_format(
            path, sep=csv_sep, encoding=csv_encoding, notes=numbers
        )
        notes.append(f"Detected CSV format: separator {sep!r}, encoding {encoding!r}")
        notes.extend(numbers)
        return df, notes
    if path.name.lower().endswith(".zip"):
        df = _load_from_archive(
            path, csv_sep=csv_sep, csv_encoding=csv_encoding, notes=notes
        )
        return df, notes
    raise LoaderError(
        f"Unsupported file type: {path.name!r}. Expected .xes[.gz], .xml, "
        ".csv[.gz] or a .zip archive holding one of these."
    )


def load_event_log(
    path: Union[str, Path],
    *,
    csv_sep: Optional[str] = None,
    csv_encoding: Optional[str] = None,
) -> pd.DataFrame:
    """Dispatch to the right loader by file extension: XES (also ``.xml``), CSV,
    or a zip holding exactly one of those.

    Use :func:`load_event_log_with_notes` to report the loader's decisions.
    """
    return load_event_log_with_notes(
        path, csv_sep=csv_sep, csv_encoding=csv_encoding
    )[0]
