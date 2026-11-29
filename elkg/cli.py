"""The whole pipeline in one command, on the same modules the GUI uses::

    python -m elkg setup
    python -m elkg run log.xes --out graph.ttl --variant standard
    python -m elkg run log.xes --variant standard --timestamp-level chain --no-case-order
    python -m elkg run big_log.xes --stream --out graph.nt
    python -m elkg inspect log.csv

``setup`` installs RMLMapper and yarrrml-parser once; ``run`` goes from log
file to graph file; ``inspect`` only loads and profiles, writing nothing.
``--stream`` writes the graph without holding it in memory, as a sorted
N-Triples file, for logs whose graph does not fit.
The graph is assembled from building blocks: ``--variant`` picks a preset and
the block options override single switches of it. Unlike the GUI, the CLI
guesses the column roles, since there is nobody to confirm them. Exit codes:
0 fine, 1 a known problem as one line, 2 argparse.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from rdflib import Graph

import elkg
from elkg import environment
from elkg.export import (
    SERIALIZATION_SUFFIXES,
    SUPPORTED_FORMATS,
    ExportError,
    export_graph,
    export_log,
    export_ontology,
    export_report,
    export_streamed,
)
from elkg.mapping import (
    DEFAULT_BASE,
    DEFAULT_VARIANT,
    ATTRIBUTE_LEVELS,
    GRAPH_VARIANTS,
    LEVELS,
    GraphOptions,
    MappingError,
    add_provenance,
    dump_yarrrml,
    estimate_triples,
    generate_default_mapping,
    install_tools,
    map_log,
)
from elkg.export.report import graph_checks
from elkg.export.targets import clashing_files
from elkg.mapping.estimate import LogFigures, machine_memory
from elkg.mapping.rml import BLOCK_ADDITIONS
from elkg.preprocessing import (
    ColumnMapping,
    LoaderError,
    PreprocessingConfig,
    SchemaError,
    activity_pattern_problem,
    preprocess,
)
from elkg.preprocessing.schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    EPOCH_UNITS,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)
from elkg.text import about, count, decimal, gigabytes, listing, memory_size, plural

_ROLE_COLUMNS = (CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN, RESOURCE_COLUMN)


def build_parser() -> argparse.ArgumentParser:
    """Assemble the argument parser (kept separate so tests can inspect it)."""
    parser = argparse.ArgumentParser(
        prog="elkg",
        description="Turns a tabular event log into a knowledge graph.",
    )
    parser.add_argument("--version", action="version", version=f"elkg {elkg.__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="preprocess a log, map it to RDF and write the graph"
    )
    run.add_argument("log", help="path to the event log (.xes[.gz], .xml, .csv[.gz], .zip)")
    run.add_argument(
        "-o",
        "--out",
        help=(
            "output path (default: exports/<log>.ttl, or .nt with --stream). With "
            "--stream, the ending .nt.gz compresses the file with gzip"
        ),
    )
    run.add_argument(
        "--variant",
        choices=GRAPH_VARIANTS,
        default=DEFAULT_VARIANT,
        help=f"preset of the building blocks to start from (default: {DEFAULT_VARIANT})",
    )
    run.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        help="serialisation (default: from the file ending, else turtle)",
    )
    run.add_argument(
        "--stream",
        action="store_true",
        help=(
            "do not hold the graph in memory but write it block by block, sorted, "
            "straight into an N-Triples file. Meant for very large logs, and "
            "compressed with --out graph.nt.gz"
        ),
    )
    run.add_argument(
        "--block-size",
        type=_positive,
        metavar="N",
        help=(
            "at most this many triple attempts per RMLMapper run (default: "
            f"{count(BLOCK_ADDITIONS)}). Smaller blocks need less Java memory and "
            "more runs"
        ),
    )
    # No option to pass a mapping in: the tool generates it, and whoever writes
    # YARRRML by hand is not who the tool is for. --dump-mapping shows it.
    run.add_argument(
        "--dump-mapping", help="write the generated YARRRML here and stop"
    )
    run.add_argument("--base", default=DEFAULT_BASE, help="base IRI of the instance IRIs")
    run.add_argument(
        "--short-iris",
        action="store_true",
        help=(
            "write short IRIs in the Turtle file: case:1001 instead of the full IRI, "
            "events and values relative to the base (@base). The graph read back is "
            "the same, the file smaller. Turtle only"
        ),
    )

    roles = run.add_argument_group("column roles (only needed when the detection is wrong)")
    roles.add_argument("--case", help="column with the case ID")
    roles.add_argument("--activity", help="column with the activity")
    roles.add_argument("--timestamp", help="column with the timestamp")
    roles.add_argument("--resource", help="column with the resource")
    roles.add_argument(
        "--no-resource",
        action="store_true",
        help="use no column as the resource. The other roles are then not "
        "guessed either, so name them unless their columns carry the XES names",
    )

    prep = run.add_argument_group("preprocessing")
    prep.add_argument(
        "--separator",
        type=_separator,
        metavar="SEP",
        help="column separator of a CSV: , ; | or tab (also by name: comma, "
        "semicolon, pipe). Without it the tool detects the separator itself",
    )
    # Unset, the values decide: one day above 12 proves the order.
    order = prep.add_mutually_exclusive_group()
    order.add_argument(
        "--dayfirst",
        dest="dayfirst",
        action="store_const",
        const=True,
        help="read dates day first (05.01.2024 = 5 January). Without it the "
        "tool tells the order from the values",
    )
    order.add_argument(
        "--monthfirst",
        dest="dayfirst",
        action="store_const",
        const=False,
        help="read dates month first (05.01.2024 = 1 May)",
    )
    prep.add_argument("--timestamp-format", help="explicit strptime format")
    prep.add_argument(
        "--epoch-unit", choices=EPOCH_UNITS, help="unit of a numeric timestamp column"
    )
    prep.add_argument("--assume-tz", default="UTC", help="time zone of timestamps without one")
    prep.add_argument(
        "--lifecycle",
        action="append",
        metavar="VALUE",
        help="keep only these lifecycle:transition values (can be given more than once)",
    )
    selection = prep.add_mutually_exclusive_group()
    selection.add_argument(
        "--activity-prefix",
        action="append",
        metavar="PREFIX",
        help="keep only activities with this prefix (can be given more than once)",
    )
    selection.add_argument(
        "--activity-pattern",
        type=_activity_pattern,
        metavar="REGEX",
        help=(
            "instead of prefixes: keep only activities whose whole name matches this "
            "regular expression, such as '(A_|W_).*' (Python syntax; case counts, "
            "(?i) at the start ignores it)"
        ),
    )
    case_merge = prep.add_mutually_exclusive_group()
    case_merge.add_argument(
        "--merge-case-variants",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="merge activities that differ only in upper and lower case into the "
        "more frequent spelling. Without it they stay apart, with a warning. "
        "Variants in spaces are always merged",
    )
    case_merge.add_argument(
        "--merge-case-variant",
        action="append",
        metavar="ACTIVITY",
        help="merge only the spellings of this activity (any spelling, in any "
        "case) and keep every other activity as written (can be given more than once)",
    )
    prep.add_argument(
        "--drop-duplicates",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="remove events that equal another event in every column (without "
        "it: keep them and warn, since they are mostly real repetitions behind "
        "coarse timestamps)",
    )
    prep.add_argument(
        "--resource-placeholders-as-missing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="treat placeholders such as 'NONE' or '-' in the resource column as "
        "missing (without it: yes, with a warning naming the values)",
    )

    blocks = run.add_argument_group(
        "building blocks of the graph (each one overrides the preset, left out it stays as in the preset)"
    )
    # Named *-level because --activity, --resource and --timestamp are the
    # column roles.
    for name, what, levels, last in (
        ("activity", "the activity", LEVELS,
         "one node per event, without or with directly-follows"),
        ("resource", "the executing resource", LEVELS,
         "one node per event, without or with directly-follows"),
        ("timestamp", "the timestamp", LEVELS,
         "one node per event, without or with directly-follows"),
        ("attributes", "every attribute column", ATTRIBUTE_LEVELS, "one node per event"),
    ):
        blocks.add_argument(
            f"--{name}-level",
            choices=levels,
            help=f"{what}: literal on the event, one node per value, the same with "
            f"directly-follows edges, or {last}",
        )
    for flag, what in (
        ("event-chain", "the trace: directly-follows from each event to the next one of its case"),
        ("back-edge", "the edge event → case (hasCase)"),
        ("case-order", "the edge case → next case (caseFollows)"),
        ("chains-across-cases", "the trace and every directly-follows edge go on from the "
         "last event of a case to the first event of the case that starts next"),
    ):
        blocks.add_argument(
            f"--{flag}", action=argparse.BooleanOptionalAction, default=None, help=what
        )

    blocks.add_argument(
        "--drop-column",
        action="append",
        metavar="NAME",
        help="leave this attribute column out of the graph. It stays in the "
        "event log CSV. Give the name it has in the graph, after the column "
        "roles. Can be given more than once",
    )

    shape = run.add_argument_group("graph size")
    shape.add_argument(
        "--max-value-cardinality",
        type=int,
        metavar="N",
        help="columns with more different values stay literals instead of nodes",
    )
    shape.add_argument(
        "--max-value-length",
        type=int,
        metavar="N",
        help="columns with longer values stay literals instead of nodes",
    )

    extras = run.add_argument_group("additional output")
    extras.add_argument("--log-csv", nargs="?", const="", help="also write the event log")
    extras.add_argument(
        "--report",
        nargs="?",
        const="",
        help=(
            "also write a report (.md): what the preprocessing did, warnings, "
            "figures before and after, and those of the graph"
        ),
    )
    extras.add_argument(
        "--ontology",
        nargs="?",
        const="",
        help="write the ELKG vocabulary (vocab.ttl) next to the graph",
    )
    extras.add_argument(
        "--provenance", action="store_true", help="add PROV-O provenance triples"
    )
    extras.add_argument(
        "--dry-run",
        action="store_true",
        help="only preprocess and estimate the graph size, then stop",
    )
    extras.add_argument("-q", "--quiet", action="store_true", help="print only the result")

    inspect = subparsers.add_parser(
        "inspect", help="load a log and print its quality report, nothing else"
    )
    inspect.add_argument("log", help="path to the event log")
    inspect.add_argument("--case")
    inspect.add_argument("--activity")
    inspect.add_argument("--timestamp")
    inspect.add_argument("--resource")

    setup = subparsers.add_parser(
        "setup", help="install RMLMapper and yarrrml-parser (needs Java 21+ and Node.js)"
    )
    setup.add_argument("--tools-dir", help="installation directory (default: tools/)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns the process exit code."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(tokens)
    # The report records the command that made it, so it can be run again.
    args.invocation = format_command(["python", "-m", "elkg", *tokens])
    if args.command != "setup":
        message = environment.mismatch_message(environment.version_mismatches())
        if message:
            print(f"Warning: {message}", file=sys.stderr)
    try:
        if args.command == "inspect":
            return _inspect(args)
        if args.command == "setup":
            return _setup(args)
        return _run(args)
    except (LoaderError, SchemaError, MappingError, ExportError) as exc:
        print(f"Error: {exc}{_role_hint(exc)}", file=sys.stderr)
        return 1


#: The option that names the column of each required role.
_ROLE_OPTIONS = {
    CASE_COLUMN: "--case",
    ACTIVITY_COLUMN: "--activity",
    TIMESTAMP_COLUMN: "--timestamp",
}


def _role_hint(exc: Exception) -> str:
    """What to do when no column was found for a required role: name it."""
    missing = getattr(exc, "missing_roles", ())
    options = [_ROLE_OPTIONS[role] for role in missing if role in _ROLE_OPTIONS]
    if not options:
        return ""
    return " Name the " + ("column" if len(options) == 1 else "columns") + " with " + listing(
        [f"{option} <column>" for option in options]
    ) + "."


def _setup(args) -> int:
    """``elkg setup``: install RMLMapper and yarrrml-parser and print where they are."""
    tools = install_tools(Path(args.tools_dir) if args.tools_dir else None)
    print(f"RMLMapper:      {tools.rmlmapper_jar}")
    print(f"yarrrml-parser: {tools.yarrrml_parser}")
    return 0


def _column_mapping(args) -> Optional[ColumnMapping]:
    """The roles named on the command line, or ``None`` if none is named.

    ``None`` means all roles are guessed from the column names.
    """
    mapping = ColumnMapping(
        case=args.case,
        activity=args.activity,
        timestamp=args.timestamp,
        resource=args.resource,
    )
    return mapping if mapping.role_items() else None


#: Names a separator can be given by, for those a shell would read itself.
SEPARATOR_NAMES = {"comma": ",", "semicolon": ";", "tab": "\t", "pipe": "|"}


def _separator(text: str) -> str:
    """argparse type: a CSV separator, as the character or by name."""
    value = SEPARATOR_NAMES.get(text.lower(), text)
    if value not in SEPARATOR_NAMES.values():
        raise argparse.ArgumentTypeError(
            f"not a separator the tool reads: {text!r} (use , ; | or tab)"
        )
    return value


def _activity_pattern(text: str) -> str:
    """argparse type: a regular expression that can select activities."""
    problem = activity_pattern_problem(text)
    if problem:
        raise argparse.ArgumentTypeError(problem)
    return text


def _positive(text: str) -> int:
    """argparse type: a whole number above zero."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"not a whole number above zero: {text!r}")
    return value


def _shape_notes(report) -> list[str]:
    """Say so when the table barely looks like an event log.

    The GUI shows this beside the report. On the command line nothing else
    would: "Preprocessed: 3 events / 3 cases" reads like a success, and the
    graph that follows simply has no directly-follows edges in it.
    """
    if report.is_flat():
        return [
            f"only {decimal(report.avg_events_per_case, 2)} events per case: this "
            "table holds no sequences, and the graph gets not a single "
            "directly-follows edge. Mostly the wrong column is chosen as the case "
            "id, or these are master data instead of an event log"
        ]
    if report.is_sparse():
        return [
            f"only {decimal(report.avg_events_per_case, 2)} events per case: every "
            "case brings nodes of its own, so the graph grows while the process "
            "behind it stays thin. Worth a second look at the case ID column"
        ]
    if report.activities_look_like_ids():
        return [
            f"{count(report.n_activities)} different activities in "
            f"{count(report.n_events)} events. That looks like a number or an "
            "identifier, not like tasks: every activity would get a node of its "
            "own, and the directly-follows edges between activities would describe "
            "no process. Name the column with the tasks with --activity"
        ]
    if report.resources_outnumber_cases():
        return [
            f"{count(report.n_resources)} different resources, but only "
            f"{count(report.n_cases)} cases. Usually it is the other way round: few "
            "people handle many cases. Case ID and resource are probably swapped"
        ]
    if report.is_long():
        return [
            f"{count(round(report.avg_events_per_case))} events per case on "
            "average. Sequences that long are rare. Mostly the case ID column lumps "
            "many cases together (a person, a system, a site). Worth a second look "
            "at the case ID column"
        ]
    return []


def _preprocessing_config(args) -> PreprocessingConfig:
    """The preprocessing the options describe. Roles are guessed where none
    is given, unless ``--no-resource`` says that only the named ones count.
    ``--resource`` together with ``--no-resource`` raises ``SchemaError``."""
    if args.no_resource and args.resource:
        raise SchemaError("--resource and --no-resource contradict each other")
    return PreprocessingConfig(
        mapping=_column_mapping(args),
        auto_detect_roles=not args.no_resource,
        csv_sep=args.separator,
        dayfirst=args.dayfirst,
        timestamp_format=args.timestamp_format,
        timestamp_unit=args.epoch_unit,
        assume_tz=args.assume_tz,
        lifecycle_keep=tuple(args.lifecycle) if args.lifecycle else None,
        activity_keep_prefixes=(
            tuple(args.activity_prefix) if args.activity_prefix else None
        ),
        activity_keep_pattern=args.activity_pattern,
        drop_duplicate_events=args.drop_duplicates,
        resource_placeholders_as_missing=args.resource_placeholders_as_missing,
        merge_case_variants=(
            tuple(args.merge_case_variant) if args.merge_case_variant else args.merge_case_variants
        ),
    )


def _checks(args, df, graph, options) -> list:
    """The check of the graph against the log for the report, as in the GUI.

    Left out where the size thresholds turn single columns into literals: the
    check counts a column's values as nodes. A failure to count costs the
    report its check, never the run."""
    if args.max_value_cardinality is not None or args.max_value_length is not None:
        return []
    dropped = set(args.drop_column or ())
    included = [c for c in df.columns if c not in _ROLE_COLUMNS and c not in dropped]
    try:
        return graph_checks(graph, options, LogFigures(df), included)
    except Exception:  # noqa: BLE001 - a missing check is no failed run
        return []


def _dropped_columns(args, df) -> list[str]:
    """The columns ``--drop-column`` names, checked against the log."""
    dropped = list(dict.fromkeys(args.drop_column or ()))
    unknown = [name for name in dropped if name not in df.columns]
    if unknown:
        raise MappingError(
            f"--drop-column: no column {', '.join(map(repr, unknown))} in the "
            f"preprocessed log. Its columns are {', '.join(map(repr, df.columns))}"
        )
    roles = [name for name in dropped if name in _ROLE_COLUMNS]
    if roles:
        raise MappingError(
            f"--drop-column: {', '.join(map(repr, roles))} carries a column role, "
            "and the graph is built around those. Only attribute columns can be left out"
        )
    return dropped


def companion_paths(out: str) -> tuple[str, str, str]:
    """Where the event log CSV, the report and the ontology go beside ``out``
    when no path is given for them: ``graph.ttl`` and ``graph.nt.gz`` both
    give ``graph.csv``, ``graph.md`` and ``vocab.ttl`` in the same folder."""
    beside = Path(out[:-3] if out.lower().endswith(".gz") else out)
    return (
        str(beside.with_suffix(".csv")),
        str(beside.with_suffix(".md")),
        str(Path(out).parent / "vocab.ttl"),
    )


def _inspect(args) -> int:
    """``elkg inspect``: print the quality report and warnings of the preprocessed log."""
    result = preprocess(
        args.log,
        PreprocessingConfig(
            mapping=_column_mapping(args), auto_detect_roles=True
        ),
    )
    print(result.report_after.to_markdown())
    notes = result.warnings + _shape_notes(result.report_after)
    if notes:
        print("\nWarnings:")
        for warning in notes:
            print(f"  ! {warning}")
    return 0


def _default_out(log: str, format: str) -> str:
    """``exports/<log name without its endings><suffix of the format>``."""
    suffix = SERIALIZATION_SUFFIXES.get(format, ".ttl")
    stem = Path(log).name
    while True:
        lowered = stem.lower()
        for candidate in (".gz", ".xes", ".csv", ".xml", ".zip"):
            if lowered.endswith(candidate):
                stem = stem[: -len(candidate)]
                break
        else:
            break
    return f"exports/{stem or 'event_log'}{suffix}"


def _graph_options(args) -> GraphOptions:
    """The preset, with every block option that was given laid over it."""
    return GraphOptions.preset(args.variant).override(
        activity=args.activity_level,
        resource=args.resource_level,
        timestamp=args.timestamp_level,
        attributes=args.attributes_level,
        event_chain=args.event_chain,
        case_back_edge=args.back_edge,
        case_order=args.case_order,
        chains_across_cases=args.chains_across_cases,
    )


def _resolve_format(args) -> str:
    """The serialisation of the graph file.

    ``--format`` wins, then the ending of ``--out`` (``.gz`` stripped), then
    N-Triples with ``--stream`` and Turtle without it.
    """
    if args.format:
        return args.format
    if args.out:
        out = args.out[:-3] if _compressed(args) else args.out
        suffix = Path(out).suffix.lower()
        for name, candidate in SERIALIZATION_SUFFIXES.items():
            if suffix == candidate:
                return name
    return "nt" if args.stream else "turtle"


def _compressed(args) -> bool:
    """Whether the output is to be gzip-compressed: it ends in ``.gz``."""
    return bool(args.out) and args.out.lower().endswith(".gz")


def _halvings(result) -> str:
    """``, 3 halved`` when RMLMapper ran out of memory on blocks, else nothing."""
    from elkg.mapping.rml import HALVED

    n = sum(1 for line in result.actions_log if line.startswith(HALVED))
    return f", {n} halved" if n else ""


def _run(args) -> int:
    """Run the whole pipeline for ``elkg run``: load, preprocess, map, export.

    Returns the exit code (0 on success, 1 for a known error). Warnings go to
    stderr, the result to stdout; ``--stream`` writes N-Triples without
    holding the graph in memory."""
    say = (lambda *a: None) if args.quiet else (lambda *a: print(*a))
    started = datetime.now(timezone.utc)
    problem = _stream_problem(args) if args.stream else _compression_problem(args)
    problem = problem or _short_iris_problem(args) or _clash_problem(args)
    if problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 1

    config = _preprocessing_config(args)
    prep = preprocess(args.log, config)
    say(
        f"Preprocessed: {count(prep.report_after.n_events)} events / "
        f"{count(prep.report_after.n_cases)} cases"
    )
    for warning in prep.warnings + _shape_notes(prep.report_after):
        print(f"Warning: {warning}", file=sys.stderr)
    if prep.report_after.n_events == 0:
        print(
            "Error: the preprocessing left not a single event. Check the "
            "column roles, the timestamp format and the filters you set",
            file=sys.stderr,
        )
        return 1

    options = _graph_options(args)
    mapping = generate_default_mapping(
        prep.df.drop(columns=_dropped_columns(args, prep.df)),
        base=args.base,
        options=options,
        max_value_cardinality=args.max_value_cardinality,
        max_value_length=args.max_value_length,
    )

    if args.dump_mapping:
        Path(args.dump_mapping).write_text(dump_yarrrml(mapping), encoding="utf-8")
        say(f"Mapping written: {args.dump_mapping}")
        return 0

    block_size = args.block_size or BLOCK_ADDITIONS
    estimate = estimate_triples(prep.df, mapping, block_additions=block_size)
    if args.stream:
        return _run_streamed(
            args, prep, config, mapping, options, estimate, started, say, block_size
        )
    say(f"Estimate: {estimate.summary()}")
    memory = machine_memory()
    if estimate.tight_for(memory):
        print(
            f"Warning: the graph can need up to ~{decimal(estimate.approx_bytes / 1e9)} GB "
            f"of memory, and this computer has {memory_size(memory)}. With "
            "--stream (output .nt or .nt.gz) only one part of the graph is in memory "
            "at a time. The "
            "figure is an upper bound, and real runs mostly need far less.",
            file=sys.stderr,
        )
    if args.dry_run:
        return 0

    try:
        result = map_log(prep.df, mapping, block_additions=block_size)
    except MemoryError:
        print(
            "Error: building the graph ran out of memory. Try a smaller "
            "structure (--variant minimal or --timestamp-level literal), "
            "--max-value-cardinality or a lifecycle or activity filter.",
            file=sys.stderr,
        )
        return 1
    say(
        f"Mapped: {count(result.n_triples)} triples "
        f"(RMLMapper, {plural(result.n_blocks, 'block')}{_halvings(result)})"
    )

    if args.provenance:
        added = _add_provenance(result.graph, args, mapping, options, config, started)
        say(f"Added {count(added)} provenance triples")

    format = _resolve_format(args)
    out = args.out or _default_out(args.log, format)
    short_iris = mapping["prefixes"]["base"] if args.short_iris else None
    exported = export_graph(result, out, config=_export_config(format, short_iris))
    say(
        f"Exported: {exported.path} "
        f"({decimal(exported.file_size_bytes / 1e6)} MB, {decimal(exported.duration_s)} s)"
    )

    checks = _checks(args, prep.df, result.graph, options) if args.report is not None else ()
    _write_companions(args, prep, out, result, exported.path, say, checks)
    return 0


def _add_provenance(graph: Graph, args, mapping, options, config, started) -> int:
    """Describe this run in ``graph``; returns the number of triples added."""
    return add_provenance(
        graph,
        base=mapping["prefixes"]["base"],
        source=args.log,
        variant=options.describe(),
        settings=repr(config),
        started_at=started,
    )


def _write_companions(args, prep, out, graph, exported_path, say, checks=()) -> None:
    """What goes beside the graph: the log as CSV, the report, the ontology.

    ``graph`` is what the report counts: the mapped graph, or with ``--stream``
    the path of the file, read back line by line since the graph was never in
    memory. With ``--quiet`` the path of the graph is the only output.
    """
    csv_path, report_path, vocab_path = companion_paths(out)  # graph.nt.gz → graph.md
    if args.log_csv is not None:
        written = export_log(prep.df, args.log_csv or csv_path)
        say(f"Event log written: {written.path}")
    if args.report is not None:
        path = export_report(
            graph,
            args.report or report_path,
            title=Path(args.log).name,
            preprocessing=prep,
            command=getattr(args, "invocation", None),
            checks=checks,
        )
        say(f"Report written: {path}")
    if args.ontology is not None:
        # Beside the graph, never inside it. See export_ontology.
        path = export_ontology(args.ontology or vocab_path)
        say(f"Ontology written: {path}")
    if args.quiet:
        print(exported_path)


def _stream_problem(args) -> Optional[str]:
    """Why ``--stream`` cannot do what was asked; checked before preprocessing."""
    if _resolve_format(args) != "nt":
        return (
            "--stream writes N-Triples, not Turtle: Turtle groups and abbreviates "
            "across the whole graph, which this path never holds in memory. "
            "Please give an output ending in .nt or .nt.gz (or --format nt)."
        )
    return None


def _clash_problem(args) -> Optional[str]:
    """Why the files of this run would overwrite each other or the log.

    Checked before the preprocessing: ``--log-csv`` beside ``log.ttl`` is
    ``log.csv`` and would replace a source of that name, and ``--out vocab.ttl``
    with ``--ontology`` would be replaced by the ontology.
    """
    out = args.out or _default_out(args.log, _resolve_format(args))
    csv_path, report_path, vocab_path = companion_paths(out)

    def given(value, default):
        """The path an optional ``nargs="?"`` flag writes to, or None if unset."""
        return None if value is None else (value or default)

    named = [
        ("the log being read", args.log),
        ("the graph (--out)", None if args.dump_mapping else out),
        ("the mapping (--dump-mapping)", args.dump_mapping or None),
    ]
    if not args.dump_mapping:
        named += [
            ("the event log CSV (--log-csv)", given(args.log_csv, csv_path)),
            ("the report (--report)", given(args.report, report_path)),
            ("the ontology (--ontology)", given(args.ontology, vocab_path)),
        ]
    clashes = clashing_files(named)
    if not clashes:
        return None
    first, second, path = clashes[0]
    return (
        f"{first} and {second} would be the same file, {path}. One would "
        "replace the other, so please give one of them another path."
    )


def _short_iris_problem(args) -> Optional[str]:
    """Why ``--short-iris`` cannot be written; checked before preprocessing."""
    if args.short_iris and (args.stream or _resolve_format(args) != "turtle"):
        return (
            "--short-iris writes Turtle: N-Triples, and so --stream, has every IRI "
            "in full. Please write Turtle (an output ending in .ttl) or leave "
            "--short-iris out."
        )
    return None


def _compression_problem(args) -> Optional[str]:
    """Why a ``.gz`` output cannot be written without ``--stream``."""
    if _compressed(args):
        return (
            "Only the streaming path writes compressed output (.gz). Please add "
            "--stream (then N-Triples, .nt.gz) or choose an output without .gz."
        )
    return None


def _run_streamed(
    args, prep, config, mapping, options, estimate, started, say, block_size
) -> int:
    """The rest of :func:`_run` with ``--stream``: map and write in one go.

    Up to RMLMapper the chain is the same; the blocks are then sorted and
    merged into an N-Triples file instead of read into one graph.
    """
    out = args.out or _default_out(args.log, "nt")
    need = estimate.disk_bound(_compressed(args))
    say(
        f"Estimate: {count(estimate.n_rows)} rows → about "
        f"{about(estimate.expected_triples or estimate.max_triples)} triples, at most "
        f"{count(estimate.max_triples)} triple attempts (up to "
        f"{gigabytes(need)} on disk, "
        f"{plural(estimate.blocks, 'RMLMapper block')})"
    )
    free = _free_bytes(Path(out))
    if free is not None and free < need:
        print(
            f"Warning: {decimal(free / 1e9)} GB are free on the disk, and the run "
            f"needs at most ~{decimal(need / 1e9)} GB. That is an upper bound, and "
            "mostly far less is enough",
            file=sys.stderr,
        )
    if args.dry_run:
        return 0

    added: list[int] = []
    extra = None
    if args.provenance:

        def extra() -> Graph:
            """Provenance graph, added to the output after the last block."""
            graph = Graph()
            added.append(_add_provenance(graph, args, mapping, options, config, started))
            return graph

    try:
        result, exported = export_streamed(
            prep.df,
            mapping,
            out,
            config=_export_config("nt"),
            extra=extra,
            block_additions=block_size,
        )
    except MemoryError:
        print(
            "Error: even with --stream the memory ran out. This path does not "
            "hold the graph, so it was the log itself (the table for RMLMapper). "
            "Shorten it with a lifecycle or activity filter.",
            file=sys.stderr,
        )
        return 1
    provenance = sum(added)
    say(
        f"Mapped: {count(result.n_triples - provenance)} triples "
        f"(RMLMapper, {plural(result.n_blocks, 'block')}{_halvings(result)}, sorted and merged)"
    )
    if args.provenance:
        say(f"Added {count(provenance)} provenance triples")
    say(
        f"Exported: {exported.path} "
        f"({decimal(exported.file_size_bytes / 1e6)} MB, "
        f"{decimal(exported.duration_s)} s with the mapping)"
    )

    _write_companions(args, prep, out, exported.path, exported.path, say)
    return 0


# ---------------------------------------------------------------------------
# The command that repeats a run (for the report written by the GUI)
# ---------------------------------------------------------------------------
#: CLI flag per building block, in the order the command lists them.
_BLOCK_FLAGS = (
    ("activity", "--activity-level"),
    ("resource", "--resource-level"),
    ("timestamp", "--timestamp-level"),
    ("attributes", "--attributes-level"),
    ("event_chain", "--event-chain"),
    ("case_back_edge", "--back-edge"),
    ("case_order", "--case-order"),
    ("chains_across_cases", "--chains-across-cases"),
)


def _switch(flag: str, value: Optional[bool]) -> list[str]:
    """``--flag`` for True, ``--no-flag`` for False, nothing for None."""
    if value is None:
        return []
    return [flag if value else f"--no-{flag[2:]}"]


def _block_tokens(options: GraphOptions) -> list[str]:
    """``--variant`` with the preset closest to ``options``, then each block
    that differs from it."""

    def differences(variant: str) -> list[tuple[str, str]]:
        """Blocks of ``options`` that differ from the preset ``variant``."""
        preset = GraphOptions.preset(variant)
        return [
            (field, flag)
            for field, flag in _BLOCK_FLAGS
            if getattr(options, field) != getattr(preset, field)
        ]

    # The default first, so it wins a tie.
    order = [DEFAULT_VARIANT, *(v for v in GRAPH_VARIANTS if v != DEFAULT_VARIANT)]
    variant = min(order, key=lambda v: len(differences(v)))
    tokens = ["--variant", variant]
    for field, flag in differences(variant):
        value = getattr(options, field)
        tokens += _switch(flag, value) if isinstance(value, bool) else [flag, value]
    return tokens


def _preprocessing_tokens(config: PreprocessingConfig, no_resource: bool) -> list[str]:
    """Command-line arguments that give ``config`` back.

    Only what differs from the defaults is written; the roles come first."""
    tokens: list[str] = []
    mapping = config.mapping
    for role in ("case", "activity", "timestamp", "resource"):
        column = getattr(mapping, role) if mapping is not None else None
        if column:
            tokens += [f"--{role}", column]
    if no_resource:
        tokens.append("--no-resource")
    if config.csv_sep:
        names = {value: name for name, value in SEPARATOR_NAMES.items()}
        tokens += ["--separator", names[config.csv_sep]]
    if config.dayfirst is not None:
        tokens.append("--dayfirst" if config.dayfirst else "--monthfirst")
    if config.timestamp_format:
        tokens += ["--timestamp-format", config.timestamp_format]
    if config.timestamp_unit:
        tokens += ["--epoch-unit", config.timestamp_unit]
    if config.assume_tz != "UTC":
        tokens += ["--assume-tz", config.assume_tz]
    for value in config.lifecycle_keep or ():
        tokens += ["--lifecycle", value]
    for prefix in config.activity_keep_prefixes or ():
        tokens += ["--activity-prefix", prefix]
    if config.activity_keep_pattern is not None:
        # One token with "=": a pattern that starts with "-" is no option then.
        tokens.append(f"--activity-pattern={config.activity_keep_pattern}")
    if isinstance(config.merge_case_variants, tuple):
        for name in config.merge_case_variants:
            tokens += ["--merge-case-variant", name]
    else:
        tokens += _switch("--merge-case-variants", config.merge_case_variants)
    tokens += _switch("--drop-duplicates", config.drop_duplicate_events)
    tokens += _switch(
        "--resource-placeholders-as-missing", config.resource_placeholders_as_missing
    )
    return tokens


def command_tokens(
    log: str,
    config: PreprocessingConfig,
    options: GraphOptions,
    *,
    out: str,
    base: str = DEFAULT_BASE,
    dropped: Sequence[str] = (),
    stream: bool = False,
    no_resource: bool = False,
    log_csv: Optional[str] = None,
    report: Optional[str] = None,
    ontology: Optional[str] = None,
    short_iris: bool = False,
) -> Optional[list[str]]:
    """The arguments of ``python -m elkg run`` that repeat a run of the GUI.

    ``config`` is the preprocessing the GUI ran (roles already set, so nothing
    is guessed), ``options`` its building blocks, ``dropped`` the attribute
    columns it left out, ``out`` the graph file, ``stream`` whether the mapping
    wrote it straight to disk. ``log_csv``, ``report`` and ``ontology`` are the
    companion files written, or ``None``; ``short_iris`` whether the Turtle
    file has short IRIs. The GUI writes Turtle into a path ending in ``.nt`` as
    well; the command then says so with ``--format``.

    Checked before it is returned: parsed again, the arguments must give the
    same preprocessing and building blocks. Where the CLI cannot say what the
    GUI did, there is no command (``None``) rather than one for another run.
    """
    tokens = ["run", log]
    tokens += _preprocessing_tokens(config, no_resource)
    tokens += _block_tokens(options)
    for column in dropped:
        tokens += ["--drop-column", column]
    if base != DEFAULT_BASE:
        tokens += ["--base", base]
    tokens += ["--out", out]
    if stream:
        tokens.append("--stream")
    elif Path(out).suffix.lower() == SERIALIZATION_SUFFIXES["nt"]:
        tokens += ["--format", "turtle"]
    if short_iris:
        tokens.append("--short-iris")
    for flag, path, default in zip(
        ("--log-csv", "--report", "--ontology"), (log_csv, report, ontology), companion_paths(out)
    ):
        if path is not None:
            tokens += [flag] if Path(path) == Path(default) else [flag, path]

    try:
        args = build_parser().parse_args(tokens)
        rebuilt = _preprocessing_config(args)
    except (SystemExit, SchemaError):  # a value argparse reads as an option
        return None
    # The GUI never guesses roles, and with roles named the CLI has none left
    # to guess: every unset role then has its standard column already.
    if replace(rebuilt, auto_detect_roles=config.auto_detect_roles) != config:
        return None
    if _graph_options(args) != options or list(args.drop_column or ()) != list(dropped):
        return None
    if args.short_iris != short_iris:
        return None
    return tokens


def format_command(tokens: Sequence[str]) -> str:
    """One option per line, joined with a backslash, quoted for a POSIX shell."""
    lines: list[list[str]] = [[]]
    for token in tokens:
        if token.startswith("--") and lines[-1]:
            lines.append([])
        lines[-1].append(shlex.quote(token))
    return " \\\n  ".join(" ".join(line) for line in lines)


def _free_bytes(path: Path) -> Optional[int]:
    """Free space on the volume ``path`` will land on, ``None`` if unknown."""
    probe = path.expanduser().absolute()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def _export_config(format: str, short_iris: Optional[str] = None):
    """The export settings of a run: the format, and the base for short IRIs."""
    from elkg.export import ExportConfig

    return ExportConfig(format=format, short_iris=short_iris)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
