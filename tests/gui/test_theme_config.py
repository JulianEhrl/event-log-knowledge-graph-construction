"""The look of the GUI is configuration: ``.streamlit/config.toml`` plus the
self-hosted fonts under ``static/``.

No test renders it, and Streamlit fails quietly on both counts: an option it
does not know is only logged at startup, and a font it cannot fetch falls back
to the next family in the list. These tests catch both before a browser would.
"""

from __future__ import annotations

from pathlib import Path

import toml
from streamlit import config

from elkg.gui.steps import chrome

ROOT = Path(__file__).resolve().parents[2]
CONFIG = toml.load(ROOT / ".streamlit" / "config.toml")

#: Where Streamlit serves the ``static/`` folder beside ``app.py``.
STATIC_URL = "app/static/"


def _option_names(section: dict, prefix: str = "") -> list[str]:
    """Dotted option names; nested tables (``theme.sidebar``) are walked, arrays
    of tables (``theme.fontFaces``) are one option, as Streamlit reads them."""
    names = []
    for name, value in section.items():
        if isinstance(value, dict):
            names += _option_names(value, f"{prefix}{name}.")
        else:
            names.append(f"{prefix}{name}")
    return names


def test_every_option_exists_in_the_installed_streamlit():
    # Newer releases know options the pinned one does not (metricValueFontSize
    # is missing in 1.50); such an option would be dropped with a log line.
    known = set(config.get_config_options())
    assert [name for name in _option_names(CONFIG) if name not in known] == []


def test_every_font_face_is_served_from_static():
    assert CONFIG["server"]["enableStaticServing"] is True
    faces = CONFIG["theme"]["fontFaces"]
    assert faces
    for face in faces:
        assert face["url"].startswith(STATIC_URL), face["url"]
        assert (ROOT / "static" / face["url"].removeprefix(STATIC_URL)).is_file(), face["url"]


def test_the_theme_fonts_are_the_hosted_ones_and_licensed():
    families = {face["family"] for face in CONFIG["theme"]["fontFaces"]}
    for option in ("font", "headingFont", "codeFont"):
        assert CONFIG["theme"][option].split(",")[0].strip() in families, option
    for family in families:
        license_file = ROOT / "static" / "fonts" / f"OFL-{family.replace(' ', '')}.txt"
        assert license_file.is_file(), family


def test_the_page_style_takes_its_values_from_the_theme():
    # The CSS in chrome.py reads these options at runtime; its fallbacks are
    # for a run without the config file and must say the same.
    for option, fallback in chrome._THEME_TOKENS.values():
        section, name = option.split(".")
        assert CONFIG[section][name] == fallback, option


def test_no_style_block_holds_a_tag_like_text():
    """st.html sanitises its HTML and drops a style block whose text holds
    something like a tag (an angle bracket before a letter), say in a
    comment: then the whole page style was gone, without an error."""
    import re

    from elkg.gui.steps import chrome

    for style in (chrome._PAGE_STYLE, chrome._kind_style()):
        inner = style.replace("<style>", "").replace("</style>", "")
        assert not re.search(r"<[/\w]", inner)
