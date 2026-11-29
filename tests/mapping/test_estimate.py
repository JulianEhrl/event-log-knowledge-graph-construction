"""Tests for the cost estimate before a mapping run, and the machine's memory."""

from __future__ import annotations

import pytest

from elkg.mapping import generate_default_mapping
from elkg.mapping import GraphOptions
from elkg.mapping.estimate import (
    BYTES_PER_EVENT_NODE_TRIPLE,
    BYTES_PER_TRIPLE,
    TIGHT_MEMORY_SHARE,
    MappingEstimate,
    estimate_triples,
    event_node_additions_per_row,
    machine_memory,
)
from elkg.mapping.yarrrml import additions_per_row

#: Python peak of the main path (median of three runs, Turtle, block size
#: 1 000 000) and the estimate's bound for the same log, from the scaling
#: evaluation of the file mode (peak memory as footprint, ``/usr/bin/time -l``).
MEASURED = {
    "BPIC12_A": (1_167_000_000, 2_129_715),
    "BPI 2012": (4_268_000_000, 9_177_000),
    "BPI 2017, 2,300 cases": (2_393_000_000, 9_291_642),
    "BPI 2019, 13,700 cases": (1_614_000_000, 9_186_384),
    "BPI 2019, 27,500 cases": (3_034_000_000, 18_671_582),
    "BPI 2019, 55,000 cases": (5_794_000_000, 37_422_028),
}


@pytest.mark.parametrize("log", sorted(MEASURED))
def test_the_bound_covers_every_measured_log(log):
    """The memory bound must not undercut what was measured, on any log."""
    peak, additions = MEASURED[log]
    assert additions * BYTES_PER_TRIPLE >= peak, f"{log}: {peak / additions:.0f} B per addition"


#: The same for nodes per event on BPIC12_A: peak, other additions, additions
#: of nodes per event (Turtle, block size 1 000 000; all four:
#: median of three runs with rdflib's own Turtle writer, which needed more).
MEASURED_PER_EVENT = {
    "activity per event": (1_360_709_408, 1_947_168, 121_698),  # higher of two runs
    "resource per event": (1_375_553_312, 1_947_168, 121_698),
    "timestamp per event": (1_119_372_824, 1_947_168, 121_698),
    "attributes per event": (1_466_074_960, 1_521_225, 547_641),
    "activity and resource per event": (1_521_698_736, 1_764_621, 243_396),
    "all four per event": (1_892_567_176, 973_584, 912_735),
}


@pytest.mark.parametrize("log", sorted(MEASURED_PER_EVENT))
def test_the_bound_covers_nodes_per_event(log):
    peak, shared, per_event = MEASURED_PER_EVENT[log]
    assert shared * BYTES_PER_TRIPLE + per_event * BYTES_PER_EVENT_NODE_TRIPLE >= peak


def test_the_flat_rate_alone_did_not_cover_nodes_per_event():
    """Why there is a second rate: with 550 bytes for every addition, all but
    one combination ran above the bound."""
    above = [log for log, (peak, shared, per_event) in MEASURED_PER_EVENT.items()
             if (shared + per_event) * BYTES_PER_TRIPLE < peak]
    assert above == [log for log in MEASURED_PER_EVENT if log != "timestamp per event"]


def test_nodes_per_event_weigh_more_in_the_estimate(standard_log_df):
    options = GraphOptions(activity="event", resource="event", timestamp="event", attributes="event")
    document = generate_default_mapping(standard_log_df, options=options)
    per_event = event_node_additions_per_row(document)
    assert per_event > 0
    assert event_node_additions_per_row(generate_default_mapping(standard_log_df)) == 0
    estimate = estimate_triples(standard_log_df, document)
    rows = len(standard_log_df)
    assert estimate.approx_bytes == rows * (
        (estimate.max_triples // rows - per_event) * BYTES_PER_TRIPLE + per_event * BYTES_PER_EVENT_NODE_TRIPLE
    )


def test_the_estimate_counts_rows_times_entries(standard_log_df):
    document = generate_default_mapping(standard_log_df)
    estimate = estimate_triples(standard_log_df, document)
    assert estimate.n_rows == len(standard_log_df)
    assert estimate.max_triples == len(standard_log_df) * additions_per_row(document)
    assert estimate.approx_bytes == estimate.max_triples * BYTES_PER_TRIPLE
    assert "at most" in estimate.summary()


def test_tight_means_above_the_share_of_memory():
    estimate = MappingEstimate(n_rows=1, max_triples=1, approx_bytes=6_000)
    assert estimate.tight_for(9_000)  # 6 000 > 0.6 × 9 000 = 5 400
    assert not estimate.tight_for(11_000)  # 6 000 < 6 600
    assert not estimate.tight_for(None)  # unknown memory: say nothing
    assert TIGHT_MEMORY_SHARE == 0.6


def test_the_machine_memory_is_the_installed_ram_without_a_container(tmp_path):
    memory = machine_memory(cgroup_files=[tmp_path / "missing"])
    assert memory is not None and memory > 1_000_000_000


@pytest.mark.parametrize(
    "content, limited",
    [("1073741824\n", True), ("max\n", False), ("9223372036854771712\n", False)],
)
def test_a_container_limit_counts_only_if_it_is_one(tmp_path, content, limited):
    """cgroup v2 writes "max" for no limit, v1 a number near 2**63."""
    path = tmp_path / "memory.max"
    path.write_text(content, encoding="ascii")
    installed = machine_memory(cgroup_files=[tmp_path / "missing"])
    memory = machine_memory(cgroup_files=[path])
    assert memory == (1_073_741_824 if limited else installed)


# ---------------------------------------------------------------------------
# The expected size of the finished graph
# ---------------------------------------------------------------------------
#: The forms the expected size is held against, with the across-case chains.
_FORMS = {
    "full": GraphOptions(),
    "standard": GraphOptions.preset("standard"),
    "minimal": GraphOptions.preset("minimal"),
    "all per event": GraphOptions(activity="event", resource="event", timestamp="event", attributes="event"),
    "across": GraphOptions(chains_across_cases=True),
    "per event with directly-follows": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain"),
    "per event with directly-follows across": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain", chains_across_cases=True),
    "literals": GraphOptions(activity="literal", resource="literal", timestamp="literal", attributes="literal"),
}


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_FORMS))
def test_the_expected_size_comes_close_to_the_graph(stress_log_df, mapped, name):
    """Never below the graph, and only a little above where values repeat in
    other orders than the chains meet them (measured 0 to +4.9 % here; on BPI
    2012 within +0.2 % in eight settings, see estimate.expected_triples)."""
    from elkg.mapping.estimate import expected_triples

    document = generate_default_mapping(stress_log_df, options=_FORMS[name])
    real = mapped(stress_log_df, document).n_triples
    assert real <= expected_triples(stress_log_df, document) <= real * 1.06


def test_log_figures_count_present_different_and_cases():
    import pandas as pd

    from elkg.mapping.estimate import LogFigures

    figures = LogFigures(pd.DataFrame({
        "case:concept:name": ["1", "1", "2"],
        "concept:name": ["A", "B", "A"],
        "org:resource": ["x", None, ""],
    }))
    assert (figures.rows, figures.cases) == (3, 2)
    assert figures.column("concept_name") == (3, 2, 2)
    assert figures.column("org_resource") == (1, 1, 1)  # "" counts as missing, like in the table


def test_the_summary_names_the_expected_size_before_the_bound(standard_log_df):
    summary = estimate_triples(standard_log_df, generate_default_mapping(standard_log_df)).summary()
    assert "about " in summary and summary.index("about ") < summary.index("at most ")


def test_figures_are_rounded_the_way_an_estimate_is_meant():
    from elkg.text import about, about_short, gigabytes

    assert about(2_923_987) == "2.9 million" and about(41_156) == "41,000" and about(427) == "430"
    assert about_short(2_923_987) == "2.9 M" and about_short(41_156) == "41 k"
    # Beside each other on the mapping step (preset bar, estimate above the
    # button): the same number, also between 100,000 and a million.
    assert about(227_001) == "227,000" and about_short(227_001) == "227 k"

    def value(text):
        text = text.replace(",", "")
        for unit, factor in ((" million", 1e6), (" M", 1e6), (" k", 1e3)):
            if text.endswith(unit):
                return round(float(text[: -len(unit)]) * factor)
        return int(text)

    for n in (430, 5_432, 41_156, 145_179, 227_001, 999_400, 2_923_987):
        assert value(about(n)) == value(about_short(n)), n
    assert gigabytes(5.0e9) == "~5.0 GB" and gigabytes(20e6) == "~20.0 MB"  # not "~0.0 GB"


@pytest.mark.parametrize(
    "triples, file_bytes",
    [
        (2_918_958, 446_267_480),  # BPI 2012, full (153 bytes a triple)
        (22_448_197, 3_720_000_000),  # BPI 2017, full (166)
        (19_517_976, 3_040_000_000),  # BPI 2019, full (156)
        (4_478_819, 788_000_000),  # the widest file of over a million triples (176)
    ],
)
def test_the_disk_bound_covers_the_measured_files(triples, file_bytes):
    """From the expected triples, the bound holds the sorted parts and the file."""
    from elkg.mapping.estimate import MappingEstimate

    estimate = MappingEstimate(
        n_rows=1, max_triples=7 * triples, approx_bytes=0, expected_triples=triples
    )
    assert estimate.disk_bound(compress=False) >= 2 * file_bytes
    assert estimate.disk_bound(compress=True) >= file_bytes
    # Far below what the bound on attempts gave (153 bytes for each attempt).
    assert estimate.disk_bound(compress=False) < 2 * 7 * triples * 153


def test_without_an_expectation_the_disk_bound_counts_the_attempts():
    from elkg.mapping.estimate import NT_BYTES_PER_TRIPLE_MAX, MappingEstimate

    estimate = MappingEstimate(n_rows=1, max_triples=1_000, approx_bytes=0)
    assert estimate.disk_bound(compress=True) == 1_000 * NT_BYTES_PER_TRIPLE_MAX
