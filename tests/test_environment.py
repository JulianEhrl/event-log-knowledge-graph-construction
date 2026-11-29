"""Tests for the check against the pinned package versions."""

from __future__ import annotations

from elkg import environment

REQUIREMENTS = (
    "# comment line\n"
    "pm4py==2.7.23.8     # trailing comment\n"
    "pandas==2.3.3\n"
    "-r other.txt\n"
    "loose>=1.0\n"
)


def _requirements(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text(REQUIREMENTS, encoding="utf-8")
    return path


def test_pinned_versions_reads_exact_pins_only(tmp_path):
    assert environment.pinned_versions(_requirements(tmp_path)) == {
        "pm4py": "2.7.23.8",
        "pandas": "2.3.3",
    }


def test_matching_versions_give_no_message(tmp_path):
    installed = {"pm4py": "2.7.23.8", "pandas": "2.3.3"}.get
    mismatches = environment.version_mismatches(_requirements(tmp_path), installed)
    assert mismatches == []
    assert environment.mismatch_message(mismatches) is None


def test_the_measured_case_is_named_with_both_versions(tmp_path):
    """A system Python with pm4py 2.7.22.5, which reads BPI 2012 two hours off."""
    installed = {"pm4py": "2.7.22.5", "pandas": "2.3.3"}.get
    mismatches = environment.version_mismatches(_requirements(tmp_path), installed)
    assert [m.name for m in mismatches] == ["pm4py"]
    message = environment.mismatch_message(mismatches)
    assert "pm4py 2.7.22.5 (tested: 2.7.23.8)" in message
    assert "start.command" in message and "start.sh" in message and "start.bat" in message


def test_a_missing_package_is_a_mismatch(tmp_path):
    installed = {"pm4py": "2.7.23.8"}.get
    (mismatch,) = environment.version_mismatches(_requirements(tmp_path), installed)
    assert mismatch.describe() == "pandas not installed (tested: 2.3.3)"


def test_no_requirements_file_means_nothing_to_compare(tmp_path):
    assert environment.version_mismatches(tmp_path / "missing.txt") == []


def test_the_project_requirements_parse():
    pins = environment.pinned_versions()
    assert {"pm4py", "pandas", "rdflib", "PyYAML", "streamlit"} <= set(pins)
