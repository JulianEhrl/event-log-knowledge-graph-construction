"""Streamlit GUI: a guided wizard through the four pipeline steps.

Load, Preprocessing, Mapping, Export, one step at a time, with each step
unlocked by the previous one's result. :mod:`~elkg.gui.state` keeps the wizard
state, :mod:`~elkg.gui.logic` translates widget values into backend calls, and
only :mod:`~elkg.gui.steps` touches streamlit, which is what makes the other
two testable with plain dicts.
"""
