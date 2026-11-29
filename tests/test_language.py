"""Every text a user reads is English.

This test keeps German from creeping in: it reads every string constant of
the package and of ``app.py``, docstrings aside, and fails on umlauts, the
German opening quote and common German words. The role-detection hints are
German on purpose: they match the column names of German logs and are never
shown.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "elkg").rglob("*.py")) + [ROOT / "app.py"]

GERMAN = re.compile(
    r"[äöüÄÖÜß„]|\b(?:und|der|die|das|dem|den|nicht|ist|sind|wird|werden|wurde|"
    r"wurden|mit|eine|einen|einem|oder|Sie|kein|keine|bitte|Bitte|auch|noch|"
    r"schon|beim|zum|zur|vom|ohne|kann|muss|gibt|Spalte|Spalten|Zeile|Zeilen|"
    r"Datei|Fehler|Warnung|Hinweis|Tripel|Kanten|Knoten|Schritt|Ergebnis|"
    r"Vorschau|Einstellungen|Zeitstempel|Ressource|Aktivität|Werte)\b"
)

#: Assignments whose strings are data, not text: the role-detection hints.
DATA_NAMES = re.compile(r"_HINTS$")


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _data(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and DATA_NAMES.search(target.id)
            for target in node.targets
        ):
            found |= {id(inner) for inner in ast.walk(node.value)}
    return found


def _german_strings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skipped = _docstrings(tree) | _data(tree)
    return [
        f"{path.relative_to(ROOT)}:{node.lineno}: {node.value[:80]!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skipped
        and GERMAN.search(node.value)
    ]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_german_text_in_the_tool(path):
    assert _german_strings(path) == []


def test_the_check_finds_german():
    """The test above only means something if it would catch a German message."""
    assert GERMAN.search("Die Spalte fehlt")
    assert GERMAN.search("Tripel geschrieben")
    assert not GERMAN.search("The column is missing; 262,200 triples written")
