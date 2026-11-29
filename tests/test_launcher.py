"""Tests for the first-start setup behind start.command / start.sh / start.bat.

The installing steps call pip, npm and the network and are exercised by hand;
these tests cover the decisions: what counts as missing, when to reinstall,
where the venv's interpreter lives.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from elkg import launcher

ROOT = Path(launcher.__file__).resolve().parents[1]


def test_java_major_reads_both_version_schemes():
    assert launcher.java_major('openjdk version "23.0.1" 2024-10-15') == 23
    assert launcher.java_major('openjdk version "21" 2023-09-19') == 21
    assert launcher.java_major('java version "1.8.0_292"') == 8
    assert launcher.java_major("no version here") is None


@pytest.fixture(autouse=True)
def _no_tool_overrides(monkeypatch):
    for name in ("ELKG_JAVA", "ELKG_NODE", "ELKG_YARRRML_PARSER"):
        monkeypatch.delenv(name, raising=False)


def _problems(
    python=(3, 12),
    java="/usr/bin/java",
    node="/usr/bin/node",
    npm="/usr/bin/npm",
    major=23,
    ensurepip=True,
    linux=False,
):
    found = {"java": java, "node": node, "npm": npm}
    return launcher.prerequisite_problems(
        python_version=python,
        which=found.get,
        java_version=lambda _: major,
        has_module=lambda _: ensurepip,
        linux=linux,
    )


def test_a_complete_machine_has_no_problems():
    assert _problems() == []
    assert _problems(linux=True) == []


def test_every_missing_prerequisite_is_named_with_a_link():
    problems = _problems(python=(3, 9), java=None, node=None)
    assert len(problems) == 3
    assert all("https://" in problem for problem in problems)
    assert "Python 3.9 is too old" in problems[0]


def test_on_linux_each_problem_also_names_the_package():
    problems = _problems(java=None, node=None, linux=True)
    assert "sudo apt install openjdk-21-jre" in problems[0]
    assert "sudo apt install nodejs npm" in problems[1]
    assert all("apt" not in problem for problem in _problems(java=None, node=None))


def test_java_older_than_21_is_refused():
    (problem,) = _problems(major=17)
    assert "Java 17 is too old" in problem


def test_a_python_without_ensurepip_is_refused_with_its_venv_package():
    """Debian/Ubuntu ship venv's pip separately; without it the venv is half-made."""
    (problem,) = _problems(python=(3, 12), ensurepip=False, linux=True)
    assert "ensurepip" in problem and "python3.12-venv" in problem


def test_npm_is_needed_only_to_install_yarrrml_parser(monkeypatch):
    """Debian/Ubuntu package npm apart from nodejs."""
    (problem,) = _problems(npm=None, linux=True)
    assert problem.startswith("npm is missing") and "sudo apt install npm" in problem
    monkeypatch.setenv("ELKG_YARRRML_PARSER", "/opt/parser.js")
    assert _problems(npm=None) == []


def test_a_failed_venv_is_removed_so_the_next_start_retries(tmp_path, monkeypatch):
    venv_dir = tmp_path / ".venv"

    class Failing:
        def __init__(self, **_):
            pass

        def create(self, path):
            (Path(path) / "bin").mkdir(parents=True)  # interpreter, but no pip
            raise subprocess.CalledProcessError(1, ["ensurepip"])

    monkeypatch.setattr(launcher, "VENV_DIR", venv_dir)
    monkeypatch.setattr(launcher.venv, "EnvBuilder", Failing)
    assert launcher.ensure_venv() is None
    assert not venv_dir.exists()


def test_venv_python_differs_on_windows(tmp_path):
    assert launcher.venv_python(tmp_path, windows=False) == tmp_path / "bin" / "python"
    assert launcher.venv_python(tmp_path, windows=True) == (
        tmp_path / "Scripts" / "python.exe"
    )


def test_install_runs_again_only_when_the_requirements_change(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("pm4py==2.7.23.8\n", encoding="utf-8")
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    assert launcher.needs_install(venv_dir, requirements)  # never installed

    (venv_dir / launcher.STAMP_NAME).write_text(
        launcher.requirements_digest(requirements) + "\n", encoding="utf-8"
    )
    assert not launcher.needs_install(venv_dir, requirements)

    requirements.write_text("pm4py==2.7.24\n", encoding="utf-8")
    assert launcher.needs_install(venv_dir, requirements)


def test_the_launcher_needs_nothing_outside_the_standard_library():
    """It runs before any dependency is installed, with the machine's Python."""
    tree = ast.parse(Path(launcher.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported <= {
        "__future__", "argparse", "hashlib", "importlib", "os", "re", "shutil",
        "subprocess", "sys", "venv", "pathlib", "typing",
    }


def test_the_start_scripts_call_the_launcher():
    shell = (ROOT / "start.sh").read_bytes()
    assert b"-m elkg.launcher" in shell
    assert b"\r\n" not in shell  # sh stops at "\r" in the first line
    assert b"start.sh" in (ROOT / "start.command").read_bytes()  # macOS delegates
    bat = (ROOT / "start.bat").read_bytes()
    assert b"-m elkg.launcher" in bat
    assert b"\r\n" in bat  # cmd.exe misreads some LF-only batch files
