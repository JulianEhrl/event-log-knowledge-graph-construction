"""Streamlit entry point: ``streamlit run app.py``.

Sets up the page, initialises the session state, draws the step indicator and
hands over to the wizard step that is currently active. All the actual work
happens in :mod:`elkg.gui`; this file only decides what gets rendered.
"""

from __future__ import annotations


def main() -> None:
    """Draw one run of the wizard: page setup, current step, navigation, sidebar."""
    from pathlib import Path

    import streamlit as st

    from elkg.gui import state as state_mod
    from elkg.gui import steps

    # The tool's mark: three linked nodes, in the browser tab and, with the
    # name, at the top of the sidebar (only the mark while it is closed).
    static = Path(__file__).resolve().parent / "static"
    st.set_page_config(
        page_title="Event Log Knowledge Graph Construction",
        page_icon=str(static / "logo-icon.svg"),
        layout="wide",
    )
    st.logo(str(static / "logo.svg"), size="large", icon_image=str(static / "logo-icon.svg"))
    # The page style adds the spacing the theme in .streamlit/config.toml
    # cannot set.
    steps.render_page_style()

    state = st.session_state
    state_mod.init_state(state)

    # Streamlit drops the state of widgets that were not rendered during a run
    # (e.g. when navigating between wizard steps). Re-assigning marks every
    # persistable widget key (prefix "w_") as app state so selections survive.
    # Buttons must therefore never carry a "w_" key.
    for key in [k for k in state if isinstance(k, str) and k.startswith("w_")]:
        state[key] = state[key]

    allowed = state_mod.allowed_steps(state)
    if state["elkg_step"] not in allowed:
        state["elkg_step"] = max(allowed)

    # The band at the top of every step: the name, on the first step what the
    # tool does, and the step bar along its lower edge (CSS in chrome.py).
    with st.container(key="masthead"):
        st.title("Event Log Knowledge Graph Construction", anchor=False)
        if state["elkg_step"] == state_mod.STEP_UPLOAD:
            steps.render_intro()
        steps.render_step_indicator(state)
    steps.render_environment_check()
    steps.render_scroll_reset(state["elkg_step"])
    renderers = {
        state_mod.STEP_UPLOAD: steps.render_upload,
        state_mod.STEP_PREPROCESSING: steps.render_preprocessing,
        state_mod.STEP_MAPPING: steps.render_mapping,
        state_mod.STEP_EXPORT: steps.render_export,
    }
    # One container per step, so its sections can stand 40 px apart (CSS in
    # elkg/gui/steps/chrome.py) without spreading title and step bar.
    with st.container(key="step_content"):
        renderers[state["elkg_step"]](state)
    st.divider()
    steps.render_navigation(state)
    steps.render_sidebar(state)
    # After everything else: the section a run just filled is now on the page.
    steps.render_pending_scroll(state)


if __name__ == "__main__":
    main()
