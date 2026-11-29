"""Tests for the streaming path: the same mapping, merged on disk instead of in rdflib.

The promise under test: the file holds exactly the lines of the main path's
N-Triples export, sorted as ``LC_ALL=C sort -u`` sorts them. Everything
marked ``rml`` runs the real chain and is skipped without the tools.
"""

from __future__ import annotations

import gzip
import os
import shutil
import subprocess

import pandas as pd
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD
from rdflib.plugins.serializers.nt import _nt_row

from elkg.export import ExportConfig, export_graph
from elkg.mapping import rml
from elkg.mapping.rml import read_output
from elkg.mapping.stream import PHASES, merge_sorted, sort_block, stream_log
from elkg.mapping.table import build_table
from elkg.mapping.tools import RMLMAPPER_JAR_NAME
from elkg.mapping.options import GRAPH_VARIANTS
from elkg.mapping.yarrrml import (
    additions_per_row,
    generate_default_mapping,
    referenced_columns,
)

EX = "http://example.org/elkg/"


def _lines(graph: Graph) -> list[bytes]:
    """The main path's export as the streaming path writes it: sorted, each once."""
    return sorted({_nt_row(triple).encode() for triple in graph})


def _write(path, rows) -> None:
    path.write_bytes(b"".join(rows))


# ---------------------------------------------------------------------------
# Sorting and merging, no tools needed
# ---------------------------------------------------------------------------
_AWKWARD = [
    f'<{EX}case/M%C3%BCller> <{EX}p> "Müller"^^<{XSD.string}> .\n'.encode(),
    f'<{EX}case/emoji> <{EX}p> "🚀 start"^^<{XSD.string}> .\n'.encode(),
    f"<{EX}case/~tilde> <{EX}p> <{EX}value/a%20b> .\n".encode(),
    f'<{EX}case/tab> <{EX}p> "a\tb"^^<{XSD.string}> .\n'.encode(),
    f"<{EX}case/Z> <{EX}p> <{EX}value/x> .\n".encode(),
    f"<{EX}case/a> <{EX}p> <{EX}value/x> .\n".encode(),
    f'<{EX}case/a> <{EX}p> "10"^^<{XSD.integer}> .\n'.encode(),
]


def test_merging_sorts_bytes_and_keeps_every_line_once(tmp_path):
    chunks = []
    for i, rows in enumerate([_AWKWARD[:4], _AWKWARD[2:], _AWKWARD[::2]]):
        chunk = tmp_path / f"sorted_{i}.nt"
        _write(chunk, sorted(rows))
        chunks.append(chunk)
    count = merge_sorted(chunks, tmp_path / "graph.nt", work=tmp_path)
    assert (tmp_path / "graph.nt").read_bytes() == b"".join(sorted(set(_AWKWARD)))
    assert count == len(set(_AWKWARD))
    assert not any(chunk.exists() for chunk in chunks)  # merged, then deleted


@pytest.mark.skipif(shutil.which("sort") is None, reason="no sort command")
def test_the_order_is_that_of_sort_in_the_c_locale(tmp_path):
    raw = tmp_path / "raw.nt"
    _write(raw, _AWKWARD + _AWKWARD[:3])
    expected = subprocess.run(
        ["sort", "-u", str(raw)],
        capture_output=True,
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    ).stdout
    chunk = tmp_path / "sorted_0.nt"
    _write(chunk, sorted(_AWKWARD + _AWKWARD[:3]))
    merge_sorted([chunk], tmp_path / "graph.nt", work=tmp_path)
    assert (tmp_path / "graph.nt").read_bytes() == expected


def test_more_files_than_the_fan_in_are_merged_in_passes(tmp_path):
    rows = [f"<{EX}s/{i:03d}> <{EX}p> <{EX}o/{i % 7}> .\n".encode() for i in range(200)]
    chunks = []
    for i in range(10):
        chunk = tmp_path / f"sorted_{i}.nt"
        _write(chunk, sorted(rows[i * 15 : i * 15 + 40]))  # overlapping, duplicates across files
        chunks.append(chunk)
    count = merge_sorted(chunks, tmp_path / "graph.nt", work=tmp_path, fan_in=3)
    expected = sorted(set(rows[: 9 * 15 + 40]))
    assert (tmp_path / "graph.nt").read_bytes() == b"".join(expected)
    assert count == len(expected)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["graph.nt"]


def test_a_compressed_file_holds_the_same_lines_in_the_same_bytes_every_time(tmp_path):
    def merged(name: str, compress: bool) -> bytes:
        chunks = []
        for i, rows in enumerate([_AWKWARD[:4], _AWKWARD[2:]]):
            chunk = tmp_path / f"{name}_{i}.nt"
            _write(chunk, sorted(rows))
            chunks.append(chunk)
        merge_sorted(chunks, tmp_path / name, work=tmp_path, compress=compress)
        return (tmp_path / name).read_bytes()

    plain = merged("graph.nt", compress=False)
    packed = merged("graph.nt.gz", compress=True)
    assert gzip.decompress(packed) == plain == b"".join(sorted(set(_AWKWARD)))
    assert merged("again.nt.gz", compress=True) == packed  # another name, same bytes
    assert packed[3] == 0  # no file name in the header
    assert packed[4:8] == b"\0\0\0\0"  # no time either


def test_a_block_is_read_as_the_main_path_reads_it(tmp_path):
    output = tmp_path / "output_0.nq"
    output.write_text(
        f'<{EX}case/1> <{EX}label> "plain" .\n'
        f'<{EX}case/1> <{EX}amount> "12.5"^^<{XSD.decimal}> .\n'
        f'<{EX}case/1> <{EX}note> "Hallo"@de .\n'
        f"<{EX}case/1> <{RDF.type}> <{EX}Case> .\n"
        f'<{EX}case/2> <{EX}label> "zwei\\nZeilen" .\n',
        encoding="utf-8",
    )
    graph, lines, restored = read_output([output], {"prefixes": {}})
    chunk = tmp_path / "sorted_0.nt"
    assert sort_block(output, chunk) == (lines, restored) == (5, 2)
    assert chunk.read_bytes() == b"".join(_lines(graph))
    assert b'"plain"^^<http://www.w3.org/2001/XMLSchema#string>' in chunk.read_bytes()


def test_an_empty_log_needs_no_tools(standard_log_df, monkeypatch, tmp_path):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/" + RMLMAPPER_JAR_NAME)
    empty = standard_log_df.iloc[0:0]
    result = stream_log(empty, generate_default_mapping(standard_log_df), tmp_path / "g.nt")
    assert result.n_triples == 0
    assert (tmp_path / "g.nt").read_bytes() == b""


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------
@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_the_file_is_the_sorted_export_of_the_main_path(stress_log_df, mapped, tmp_path, variant):
    document = generate_default_mapping(stress_log_df, variant=variant)
    main = mapped(stress_log_df, document)
    exported = export_graph(main, tmp_path / "main.nt", config=ExportConfig(format="nt"))
    result = stream_log(stress_log_df, document, tmp_path / "stream.nt")
    streamed = (tmp_path / "stream.nt").read_bytes()
    assert streamed == b"".join(_lines(main.graph))
    assert streamed == b"".join(sorted(set(exported.path.read_bytes().splitlines(keepends=True))))
    assert result.n_triples == main.n_triples
    assert result.n_written == main.n_written
    assert result.empty_cells == main.empty_cells


@pytest.mark.rml
def test_many_blocks_give_the_file_of_one_run(stress_log_df, mapped, tmp_path):
    document = generate_default_mapping(stress_log_df)
    result = stream_log(
        stress_log_df,
        document,
        tmp_path / "stream.nt",
        block_additions=additions_per_row(document) * 5,
    )
    assert result.n_blocks > 2
    assert (tmp_path / "stream.nt").read_bytes() == b"".join(
        _lines(mapped(stress_log_df, document).graph)
    )


@pytest.mark.rml
def test_every_split_into_blocks_gives_the_same_file(stress_log_df, mapped, tmp_path):
    """Every way the blocks can cut the stress log, from one case per block to
    a single block, gives the file of the main path: the cuts fall between
    tied timestamps, gaps and two cases starting at the same moment."""
    document = generate_default_mapping(stress_log_df)
    expected = b"".join(_lines(mapped(stress_log_df, document).graph))
    table = build_table(stress_log_df, referenced_columns(document))
    splits: dict[tuple, int] = {}
    for rows in range(1, len(table) + 1):
        cut = tuple(tuple(block.tolist()) for block in rml.plan_blocks(table, rows))
        splits.setdefault(cut, rows)
    per_row = additions_per_row(document)
    for cut, rows in splits.items():
        target = tmp_path / f"stream_{rows}.nt"
        result = stream_log(stress_log_df, document, target, block_additions=per_row * rows)
        assert result.n_blocks == len(cut)
        assert target.read_bytes() == expected, f"{len(cut)} blocks: {cut}"
    assert sorted(len(cut) for cut in splits)[0] == 1
    assert max(len(cut) for cut in splits) == stress_log_df["case:concept:name"].nunique()


@pytest.mark.rml
def test_a_block_that_runs_out_of_memory_is_split_and_retried(
    standard_log_df, mapped, monkeypatch, tmp_path
):
    original = rml.execute_rules

    def tight_memory(rules, output, **kwargs):
        if len(pd.read_csv(rules.parent / "log.csv")) > 2:
            raise rml.RMLMapperMemoryError("simulated")
        return original(rules, output, **kwargs)

    monkeypatch.setattr(rml, "execute_rules", tight_memory)
    document = generate_default_mapping(standard_log_df)
    result = stream_log(standard_log_df, document, tmp_path / "stream.nt")
    assert result.n_blocks == 3  # 5 rows fail -> cap 2: 2, then 3 split into 2 + 1
    assert "ran out of memory" in result.summary()
    assert (tmp_path / "stream.nt").read_bytes() == b"".join(
        _lines(mapped(standard_log_df, document).graph)
    )


@pytest.mark.rml
def test_the_result_reports_every_phase(standard_log_df, tmp_path):
    calls = []
    result = stream_log(
        standard_log_df,
        generate_default_mapping(standard_log_df, variant="minimal"),
        tmp_path / "stream.nt",
        progress=lambda done, total, label: calls.append((done, total, label)),
    )
    assert calls == [(0, 4, "starting"), *[(i + 1, 4, phase) for i, phase in enumerate(PHASES)]]
    assert set(result.durations) == {*PHASES, "sorting"}
    assert result.intermediate_bytes > 0
    assert "RMLMapper 8.1.0" in result.summary()


@pytest.mark.rml
def test_intermediate_files_can_be_kept(standard_log_df, tmp_path):
    keep = tmp_path / "keep"
    stream_log(
        standard_log_df,
        generate_default_mapping(standard_log_df),
        tmp_path / "stream.nt",
        keep_files=keep,
    )
    assert {p.name for p in keep.iterdir()} == {
        "log.csv",
        "mapping.yml",
        "mapping.rml.ttl",
        "output_0.nq",
        "sorted_0.nt",
    }
    assert len(pd.read_csv(keep / "log.csv")) == len(standard_log_df)


@pytest.mark.rml
def test_extra_triples_are_written_once_and_as_given(standard_log_df, mapped, tmp_path):
    document = generate_default_mapping(standard_log_df)
    extra = Graph()
    extra.add((URIRef(f"{EX}run"), URIRef(f"{EX}note"), Literal("ohne Typ")))
    main = mapped(standard_log_df, document).graph
    duplicate = next(iter(main))
    extra.add(duplicate)  # already in the mapping's output
    calls = []

    def provenance() -> Graph:
        calls.append(1)
        return extra

    result = stream_log(standard_log_df, document, tmp_path / "stream.nt", extra=provenance)
    lines = (tmp_path / "stream.nt").read_bytes().splitlines(keepends=True)
    assert calls == [1]
    assert lines == sorted(set(_lines(main)) | {_nt_row(t).encode() for t in extra})
    assert f'<{EX}run> <{EX}note> "ohne Typ" .\n'.encode() in lines
    assert result.n_triples == len(main) + 1


# ---------------------------------------------------------------------------
# Scratch folders a hard stop left behind
# ---------------------------------------------------------------------------
def _scratch(base, name, owner=None, size=10, age_s=0.0):
    import time as _time

    from elkg.mapping.stream import OWNER_FILE, SCRATCH_PREFIX

    folder = base / f"{SCRATCH_PREFIX}{name}"
    folder.mkdir()
    (folder / "part.nt").write_bytes(b"x" * size)
    if owner is not None:
        (folder / OWNER_FILE).write_text(str(owner), encoding="utf-8")
    stamp = _time.time() - age_s
    os.utime(folder, (stamp, stamp))
    return folder


def _finished_pid() -> int:
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


@pytest.mark.skipif(os.name == "nt", reason="owners are checked by process id on POSIX only")
def test_folders_of_stopped_runs_are_removed_and_running_ones_stay(tmp_path):
    from elkg.mapping.stream import LEFTOVER_AGE_S, remove_leftovers

    pid = _finished_pid()
    dead = _scratch(tmp_path, "dead", owner=pid, size=100)
    alive = _scratch(tmp_path, "alive", owner=os.getpid())
    old = _scratch(tmp_path, "old", size=50, age_s=LEFTOVER_AGE_S + 60)
    fresh = _scratch(tmp_path, "fresh")
    other = tmp_path / "not-ours"
    other.mkdir()

    # The dead run's part, its owner file and the old folder's part.
    assert remove_leftovers(tmp_path) == (2, 100 + len(str(pid)) + 50)
    assert not dead.exists() and not old.exists()
    assert alive.exists() and fresh.exists() and other.exists()


def test_nothing_to_remove_gives_nothing(tmp_path):
    from elkg.mapping.stream import remove_leftovers

    assert remove_leftovers(tmp_path) == (0, 0)
    assert remove_leftovers(tmp_path / "missing") == (0, 0)


@pytest.mark.rml
@pytest.mark.skipif(os.name == "nt", reason="owners are checked by process id on POSIX only")
def test_a_streaming_run_clears_what_a_stopped_run_left(stress_log_df, tmp_path, monkeypatch):
    import tempfile

    scratch_base = tmp_path / "tmp"
    scratch_base.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_base))
    left = _scratch(scratch_base, "left", owner=_finished_pid())
    document = generate_default_mapping(stress_log_df)
    result = stream_log(stress_log_df, document, tmp_path / "stream.nt")
    assert not left.exists()
    assert any("stopped streaming runs had left" in line for line in result.actions_log)
    # The run's own folder is gone again once it has finished.
    assert not list(scratch_base.glob("elkg-stream-*"))
