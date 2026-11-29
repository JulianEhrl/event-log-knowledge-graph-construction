"""The frame around the wizard steps.

Draws the step bar at the top, the back/forward navigation at the bottom and
the sidebar, which keeps a summary of every finished step in reach while
another step is open. Also holds the page style (CSS) and the small
scripts that scroll the page. Both depend on Streamlit's page structure, and
this is the only file that does.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import streamlit as st
import streamlit.components.v1 as components

from elkg import environment
from elkg.export.report import _ACROSS_COLOUR, _CONTROL_FLOW_COLOUR, _KIND_COLOURS

from .. import logic
from .. import state as state_mod
from ..state import State

from .widgets import LEVEL_LABELS, PRESET_LABELS, _fmt_decimal, _fmt_int, plain_table


_STEP_TITLES = {
    state_mod.STEP_UPLOAD: "Load",
    state_mod.STEP_PREPROCESSING: "Preprocessing",
    state_mod.STEP_MAPPING: "Mapping",
    state_mod.STEP_EXPORT: "Export",
}

#: Where each step stands, shown in the sidebar's list; the step bar above the
#: page shows only which step is open.
_LIST_ICONS = {
    "done": ":green[:material/check_circle:]",
    "current": ":blue[:material/radio_button_checked:]",
    "open": ":gray[:material/radio_button_unchecked:]",
    "locked": ":gray[:material/lock:]",
}


#: What the theme in ``.streamlit/config.toml`` cannot set. The page is
#: structured by air and hairlines rather than boxes, so the spacing carries
#: the layout. Measured in the browser on Streamlit 1.50.
#:
#: This file is the one place in the project that depends on Streamlit's DOM.
#: The hooks are ``data-testid`` attributes and the few class names Streamlit
#: sets by name (``st-key-<key>`` on keyed elements, ``stMarkdownColoredText``),
#: which are far steadier than the generated class names, but an upgrade can
#: still move them. The failure is harmless and visible -- Streamlit's own
#: spacing simply comes back -- and nothing else breaks. Anything Streamlit
#: lets us configure lives in ``.streamlit/config.toml`` instead (the Deploy
#: button, the theme).
_PAGE_STYLE = """
<style>
/* Text on the accent: a warm off-white, not pure white. The theme has no key
   for it. */
:root {
    --elkg-accent-ink: #f8f6f1;
    /* The band at the top of the page: a light tint of the accent, and its
       lower edge a shade darker. */
    --elkg-band: #eef3f5;
    --elkg-band-edge: #dbe5e9;
}
/* The main column's own list of elements: 20 px apart instead of 16. Nested
   lists (inside expanders, columns, the sidebar) keep Streamlit's spacing. */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    gap: 1.25rem;
}
/* The app's name (st.title): in the accent, at the size config.toml gives
   it, with normal spacing. Below it, on the first step, the sentence that
   says what the tool does (upload.INTRO), at body size in the muted grey.
   Not larger or set tight, and no intro above body size: that is the look
   of a product page's hero. */
[data-testid="stMainBlockContainer"] [data-testid="stHeading"] h1 {
    color: var(--elkg-accent);
    line-height: 1.25;
}
.st-key-intro p {
    color: var(--elkg-mute);
    max-width: 48rem;
}
.st-key-intro strong {
    color: var(--elkg-ink);
    font-weight: 600;
}
/* The band at the top of every step (st.container(key="masthead") in app.py):
   the name, on the first step the sentences under it, and the step bar along
   its lower edge, on a light tint of the accent. It gives the page a frame
   without boxes. The shadow carries the tint out to both sides of the main
   column and up to the top of the window (Streamlit's header there is
   transparent); the clip stops it at the band's lower edge. The step bar is
   that edge, as tabs are: a hairline a shade darker than the tint runs across
   the window there, and the open step's underline lies on it. A fade into
   the page below the steps looked muddy, the cool tint going grey on the
   warm ground. */
.st-key-masthead {
    position: relative;
    background: var(--elkg-band);
    box-shadow: 0 0 0 100vmax var(--elkg-band);
    clip-path: inset(-100vmax -100vmax 0 -100vmax);
    gap: 0.75rem;
}
.st-key-masthead::after {
    content: "";
    position: absolute;
    bottom: 0;
    left: -100vmax;
    right: -100vmax;
    height: 1px;
    pointer-events: none;
    background: var(--elkg-band-edge);
}
.st-key-masthead .st-key-step_bar {
    position: relative;
    z-index: 1;
}
/* The clip ends at the band's edge, so the underline must not reach below
   it: there it ends on the edge and covers the hairline. */
.st-key-masthead .st-key-step_bar button,
.st-key-masthead .st-key-step_bar button:hover,
.st-key-masthead .st-key-step_bar button:focus,
.st-key-masthead .st-key-step_bar button:active {
    margin-bottom: 0;
}
.st-key-masthead .st-key-intro {
    margin-bottom: 0.5rem;
}
/* Streamlit's header (60 px, the sidebar's open button and the menu) lies
   fixed over the page. Its colour sits on a layer behind the buttons, whose
   lower edge fades out over 40 px, so the page slides softly under it. The
   layer keeps the band's tint while the band passes below it, and goes over
   to the page ground while the band's lower edge and its fade pass through
   it: then nothing shows a line between blue and white, at the top or
   scrolled. A browser without scroll timelines keeps the tint, with the same
   soft edge. */
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stHeader"]::before {
    content: "";
    position: absolute;
    inset: 0 0 -1rem 0;
    z-index: -1;
    pointer-events: none;
    background-color: var(--elkg-band);
    -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 2.5rem), transparent);
    mask-image: linear-gradient(to bottom, #000 calc(100% - 2.5rem), transparent);
}
@supports (animation-timeline: view()) {
    /* The band's position in the scrolling main column drives the colour;
       the scope on the app makes the band's timeline visible to the header
       beside the column. Exit 100% is the band's lower edge at the top of
       the window: the change starts with that edge at the layer's lower end
       (76 px) and ends with the fade's end at the layer's opaque part. */
    .stApp {
        timeline-scope: --elkg-band;
    }
    .st-key-masthead {
        view-timeline: --elkg-band block;
    }
    [data-testid="stHeader"]::before {
        animation: elkg-header-ground linear both;
        animation-timeline: --elkg-band;
        animation-range: exit calc(100% - 76px) exit calc(100% + 4px);
    }
}
@keyframes elkg-header-ground {
    to { background-color: var(--elkg-ground); }
}
/* Streamlit starts the main column 96 px down, below its 60 px header; on the
   band that left a tall empty strip above the name. */
[data-testid="stAppViewContainer"] [data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem;
}
.st-key-masthead .st-key-step_bar {
    border-bottom: 0;
    margin-top: 1rem;
}
.st-key-masthead .st-key-step_bar button:disabled {
    opacity: 0.55;
}
/* The line under a drawing (widgets.drawing_legend): small samples of its
   shapes, each with what it means, wrapping on narrow screens. The samples
   carry their own inline style, this only spaces them. */
.elkg-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem 1rem;
    margin: 0.375rem 0 0;
    font-size: 0.8125rem;
    line-height: 1.4;
    color: var(--elkg-mute);
}
.elkg-legend .item {
    white-space: nowrap;
}
/* The small tables (widgets.plain_table: the log at a glance, the check
   against the log): what each row is on the left in grey, the values in ink,
   a hairline between the rows, numbers right-aligned with digits of equal
   width. */
.elkg-table {
    border-collapse: collapse;
    width: 100%;
    max-width: 60rem;
}
.elkg-table th,
.elkg-table td {
    text-align: left;
    vertical-align: top;
    padding: 0.5rem 1.5rem 0.5rem 0;
    border-top: 1px solid var(--elkg-line);
    border-bottom: 1px solid var(--elkg-line);
    line-height: 1.5;
}
.elkg-table th:last-child,
.elkg-table td:last-child {
    padding-right: 0;
}
.elkg-table tbody th {
    width: 14rem;
    color: var(--elkg-mute);
    font-weight: 500;
}
.elkg-table thead th {
    color: var(--elkg-mute);
    font-size: 0.875rem;
    font-weight: 600;
}
.elkg-table .num {
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
/* A table wider than its column (the check against the log on a phone: 532
   px in 375) scrolls on its own; without this the whole main column moved
   sideways with it. */
[data-testid="stHtml"]:has(> .elkg-table) {
    overflow-x: auto;
}
/* The same tables in the sidebar's run details, 256 px wide: smaller type,
   the names in a narrow column. The list of what the preprocessing did is
   set as small as the tables. */
[data-testid="stSidebar"] .elkg-table {
    font-size: 0.8125rem;
}
[data-testid="stSidebar"] .elkg-table th,
[data-testid="stSidebar"] .elkg-table td {
    padding: 0.3rem 0.75rem 0.3rem 0;
    line-height: 1.4;
}
[data-testid="stSidebar"] .elkg-table tbody th {
    width: 38%;
}
/* The button that folds the sidebar away: Streamlit shows it only while the
   pointer is over the sidebar, so nobody could tell the sidebar can be
   closed. It stays, as its counterpart does once the sidebar is closed. */
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
}
/* "Progress" in the sidebar is an h2 like the step headings, whose weight
   config.toml sets to 600; it stays at the regular weight it had. */
[data-testid="stSidebar"] h2 {
    font-weight: 400;
}
/* Running text: at most about 75 characters a line, in a part of a step and
   in the notes of the output choice. A
   "ch" is the width of a zero; Plex sets average text narrower, so 64ch hold
   about 75 characters (measured in the browser: 72ch gave 86, unbounded
   notes up to 146). */
div[class*="st-key-part-"] [data-testid="stMarkdownContainer"] p,
div[class*="st-key-part-"] [data-testid="stCaptionContainer"] {
    max-width: 64ch;
}
.st-key-run-steps li,
.st-key-run-steps p {
    font-size: 0.8125rem;
    line-height: 1.4;
}
/* The hairline of st.divider() above the navigation, in the middle of 40 px; Streamlit puts 48 above and 32 below. Its markdown
   container pulls the next element up by 16 px, hence the larger margin
   below. */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
    > [data-testid="stElementContainer"] hr {
    margin: 1.25rem 0 2.25rem;
}
/* Key figures (st.metric, which Streamlit 1.50 draws without a box): a line
   above each, the figure large and light in the heading font, with digits of
   equal width. The design drew the first line of a row in the accent; the
   figures of a row are of equal rank, so all lines stay in the line colour. */
[data-testid="stMetric"] {
    border-top: 2px solid var(--elkg-line);
    border-radius: 0;
    padding-top: 0.75rem;
}
[data-testid="stMetricLabel"] {
    color: var(--elkg-mute);
}
[data-testid="stMetricValue"] {
    font-family: var(--elkg-heading-font);
    font-size: 1.875rem;
    font-weight: 400;
    font-variant-numeric: tabular-nums;
}
/* Buttons filled with the accent carry their text in its off-white. */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primary"]:focus,
[data-testid="stBaseButton-primary"]:active {
    color: var(--elkg-accent-ink);
}
/* The step bar (st.container(key="step_bar"), which Streamlit marks with the
   class st-key-step_bar): plain text instead of pills on one hairline across
   the page, the open step underlined in the accent on that line; under the
   pointer a step shows the same line. The hairline is the bar's own border:
   a divider apart below the bar would leave the step's heading floating
   between two lines. */
.st-key-step_bar {
    border-bottom: 1px solid var(--elkg-line);
}
.st-key-step_bar button,
.st-key-step_bar button:hover,
.st-key-step_bar button:focus,
.st-key-step_bar button:active {
    background: transparent;
    border: 0;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    min-height: 0;
    padding: 0.375rem 0.25rem 0.5rem;
    margin: 0 0.75rem -1px 0;  /* the underline lies on the hairline */
    color: var(--elkg-mute);
}
.st-key-step_bar button p {
    line-height: 1.25;  /* the line close under the text, not 10 px below */
}
.st-key-step_bar button:hover:not(:disabled) {
    color: var(--elkg-ink);
    border-bottom-color: var(--elkg-accent);
}
/* A locked step: the muted grey, faded; Streamlit's own disabled colour on
   top of the fading made it nearly invisible. */
.st-key-step_bar button:disabled {
    color: var(--elkg-mute);
    opacity: 0.45;
}
.st-key-step_bar [data-testid="stBaseButton-primary"],
.st-key-step_bar [data-testid="stBaseButton-primary"]:hover {
    color: var(--elkg-ink);
    border-bottom-color: var(--elkg-accent);
}
.st-key-step_bar [data-testid="stBaseButton-primary"] p {
    font-weight: 600;
}
/* An expander that is opened scrolls into view (_UNFOLD_INTO_VIEW): when its
   top has to be shown, it stays clear of Streamlit's fixed header (3.75rem),
   and its bottom keeps a little air. */
[data-testid="stExpander"] details {
    scroll-margin: 4.5rem 0 1rem;
}
/* The iframes whose scripts open a new step at the top (render_scroll_reset)
   and bring a fresh result into view (render_pending_scroll): out of the
   flow, so they take no room and add no gap. */
.st-key-scroll_reset,
.st-key-scroll_to {
    position: absolute;
    width: 0;
    height: 0;
    overflow: hidden;
}
/* A step's content (st.container(key="step_content") in app.py): its parts
   and the run button 64 px apart. Space and type alone set the parts apart:
   rules in the accent looked heavy, numbers read like steps that must be
   taken. There is no heading of the step: the step bar right above, in the
   band, already names it, and a second name below it only made one more
   heading of nearly the same size. The first part stands 48 px below the band
   (two gaps of the main column, around the empty slot of the environment check,
   plus the margin). */
.st-key-step_content {
    gap: 4rem;
    margin-top: 0.5rem;
}
/* A part of a step that sets or asks something (widgets.part, key "part-..."):
   its content 16 px apart, close to its title, so that what belongs together
   shows by the distance. */
div[class*="st-key-part-"] {
    gap: 1rem;
}
/* Step 1: the place where a log is chosen, across the whole column, so long
   paths in the list and the field stay readable. Below the load button,
   after a hairline, the way in with the example log, its question in the
   muted grey. */
.st-key-load-panel {
    gap: 1rem;
}
.st-key-example {
    margin-top: 0.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid var(--elkg-line);
    gap: 0.25rem;
}
/* Streamlit pulls the element after a markdown up by 16 px; in the row with
   the button that only pushed the question 8 px below the button's middle. */
.st-key-example [data-testid="stMarkdownContainer"] {
    margin-bottom: 0;
}
.st-key-example [data-testid="stMarkdownContainer"] p {
    color: var(--elkg-mute);
    margin: 0;
}
/* The parts within the building blocks keep the distance of the step's; in the
   left column, whose own gap is 16 px, the rest comes on top. */
.st-key-building-blocks {
    gap: 4rem;
}
.st-key-part-edges {
    margin-top: 3rem;
}
/* The title a size above the body text, in the accent like the name in the
   band: with no heading of the step left, the parts' titles are what a step is
   read by. A mark smaller or fainter than the 16 px of body text would be
   overlooked beside the questions inside the part.
   Under the title the sentence, in the muted grey. The bottom margin offsets the 16 px by which Streamlit's markdown
   container pulls the next element up. */
[data-testid="stMarkdownContainer"] p.elkg-part {
    margin: 0;
    font-size: 1.25rem;
    font-weight: 600;
    line-height: 1.3;
    color: var(--elkg-accent);
}
[data-testid="stMarkdownContainer"] p.elkg-part:last-child {
    margin-bottom: 1rem;
}
[data-testid="stMarkdownContainer"] p.elkg-part-hint {
    margin: 0.25rem 0 1rem;
    max-width: 64ch;
    color: var(--elkg-mute);
}
/* A part that only shows something (widgets.section, key "section-..."): a
   quiet mark instead of a title, its content 20 px apart. */
div[class*="st-key-section-"] {
    scroll-margin-top: 5rem;  /* scrolled to, it stays clear of Streamlit's header */
    gap: 1.25rem;
}
/* The mark of such a part: a semibold label in the muted grey, written as it
   reads (not small spaced capitals, a stock pattern of generated
   dashboards). Its bottom margin offsets the 16 px by which
   Streamlit's markdown container pulls the next element up, so the content
   follows at the section's 20 px. */
[data-testid="stMarkdownContainer"] p.elkg-mark {
    margin: 0 0 1rem;
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--elkg-mute);
}
/* The graph schema shows, it asks nothing: a quiet mark, on one line with the
   title of the part beside it. */
.st-key-blueprint {
    padding-top: 0.1875rem;
}
/* The result of a run (section "result"): information only, nothing to set.
   A tinted panel sets it apart from the settings above; inside, key figures,
   one line per finding, the rest folded. */
.st-key-section-result {
    background: var(--elkg-sunk);
    border-radius: var(--elkg-radius);
    padding: 1.25rem 1.5rem 1.5rem;
}
/* The run button (widgets.actions) closes the settings. It is the step's one
   main action, so semibold and wider than other buttons; where an estimate
   stands beside it, the note keeps a readable width. */
.st-key-actions [data-testid="stBaseButton-primary"] {
    padding: 0.4375rem 1.375rem;
}
.st-key-actions [data-testid="stBaseButton-primary"] p {
    font-weight: 600;
}
.st-key-actions [data-testid="stCaptionContainer"] {
    max-width: 64ch;
}
/* The choices among the building blocks (preset; literal, node or chain): a
   bar of segments instead of radio dots, the chosen one filled with the
   accent. Only the dot is hidden; the input stays for keyboard and screen
   readers. The fill changes at once, not with a fade: the bars a preset sets
   follow some 150 ms later, once the server has rerun, and two fades, offset
   and stuttering while Streamlit redraws, looked jerky. */
.st-key-building-blocks [data-testid="stRadio"] [role="radiogroup"] {
    gap: 0;
    width: fit-content;
    max-width: 100%;
    border: 1px solid var(--elkg-line);
    border-radius: var(--elkg-radius);
    overflow: hidden;
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"] {
    margin: 0;
    /* narrower with the column (cqi: a hundredth of the blocks container),
       so that Literal, Per value and Per event stay on one line: at 768 px
       the bar needed 304 px in a column of 286 and broke after Per value */
    padding: 0.4375rem clamp(0.5rem, 1.4cqi, 0.9375rem);
    align-items: center;
    border-right: 1px solid var(--elkg-line);
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:last-child {
    border-right: 0;
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
    display: none;
}
/* Streamlit colours the option's text itself, so the colours go there. */
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"] p {
    color: var(--elkg-mute);
    white-space: nowrap;
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:hover p {
    color: var(--elkg-ink);
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: var(--elkg-accent);
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
    color: var(--elkg-accent-ink);
    font-weight: 600;
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:focus-visible) {
    outline: 2px solid var(--elkg-accent);
    outline-offset: -2px;
}
.st-key-building-blocks [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:disabled) {
    cursor: not-allowed;
    opacity: 0.45;
}
/* The switches below them: the name, and on a second line in grey what the
   switch adds and how much (mapping._switch_label), set a size smaller.
   Streamlit gives the :gray[...] text the class stMarkdownColoredText. */
.st-key-building-blocks [data-testid="stCheckbox"] .stMarkdownColoredText {
    font-size: 0.875rem;
}
/* Their help icons stand in one column at the right edge (the switches span
   the column, width="stretch"), not wherever the longer line happens to end. */
.st-key-building-blocks [data-testid="stCheckbox"] label[data-baseweb="checkbox"],
.st-key-building-blocks [data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:last-child {
    flex: 1 1 auto;
}
.st-key-building-blocks [data-testid="stCheckbox"] [data-testid="stWidgetLabel"] {
    width: 100%;
    justify-content: space-between;
}
/* A locked chain switch (mapping._value_chain, keyed off_ and the key) must not read
   like the switches around it, which show their name in the colour of their
   part and a grey line of what they add. Its name is grey, its square dashed
   on the recessed ground, and the reason below has a lock and stays dark, so
   it reads as a reason, not as one more figure. */
[class*="st-key-off_w_map_"] label[data-baseweb="checkbox"] {
    cursor: not-allowed;
}
[class*="st-key-off_w_map_"] label[data-baseweb="checkbox"] > span:first-child {
    border-style: dashed !important;
    border-color: var(--elkg-mute) !important;
    background: var(--elkg-sunk) !important;
}
[class*="st-key-off_w_map_"] [data-testid="stWidgetLabel"] p {
    color: var(--elkg-mute);
}
[class*="st-key-off_w_map_"] .stMarkdownColoredText {
    color: var(--elkg-ink) !important;
}
[class*="st-key-off_w_map_"] .stMarkdownColoredText::before {
    content: "lock";
    font-family: "Material Symbols Rounded";
    font-size: 1.05em;
    line-height: 1;
    vertical-align: -0.15em;
    margin-right: 0.25em;
    color: var(--elkg-mute);
}
/* Its tooltip (why it is locked, how to unlock it) opens on the whole row,
   not only on the help icon: the hover target is stretched over the switch,
   the icon stays at the right edge. The switch is disabled, so the target
   covers nothing that takes a click. */
[class*="st-key-off_w_map_"] label[data-baseweb="checkbox"] {
    position: relative;
}
[class*="st-key-off_w_map_"] label[data-baseweb="checkbox"] > div:last-child,
[class*="st-key-off_w_map_"] [data-testid="stWidgetLabel"] > label {
    position: static;
}
[class*="st-key-off_w_map_"] [data-testid="stTooltipHoverTarget"] {
    position: absolute;
    inset: 0;
    align-items: center;
    cursor: not-allowed;
}
/* The chosen options of a multiselect (subprocesses):
   light chips on the recessed field, with their whole label, instead of
   accent-filled ones cut off after 128 px. */
[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background: var(--elkg-ground);
    border: 1px solid var(--elkg-line);
    border-radius: 999px;
    padding: 0.125rem 0.625rem;
    color: var(--elkg-ink);
}
[data-testid="stMultiSelect"] [data-baseweb="tag"] span {
    max-width: none;
}
[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {
    color: var(--elkg-mute);
}
/* While a run shows its own progress (the bar of the mapping, a spinner in
   steps 1, 2 and 4), Streamlit would fade everything the script has not drawn
   again yet to a third: the sidebar, Back and Next, the part below the button.
   On a run of minutes the whole page looked switched off, the stop button's
   surroundings included. The bar or spinner says what is going on, so the
   page keeps its colours. Without a run, Streamlit's fade works as before. */
.stApp:has(.stProgress, .stSpinner) [data-stale="true"],
.stApp:has(.stProgress, .stSpinner) [data-testid="stExpander"] summary {
    opacity: 1 !important;
    transition: none !important;
}
/* Warnings: the text in ink, the warning colour as a line on the left, so
   the box reads as a note rather than an alarm. */
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
    border-left: 3px solid currentColor;
    border-radius: 0 var(--elkg-radius) var(--elkg-radius) 0;
}
[data-testid="stAlertContentWarning"] {
    color: var(--elkg-ink);
}
/* Expanders: a hairline frame around the row and, opened, around what it
   holds, the arrow in the accent, and under the pointer a light tint of the
   accent. Bare rows with a grey arrow are easy to miss as something to
   open. On the grey ground of a result they keep the page's own colour,
   so they stand out there too; the tint is the accent's, not the sunk grey,
   for the same reason. Their titles carry findings and stay as they are. */
[data-testid="stExpander"] details {
    border: 1px solid var(--elkg-line);
    border-radius: var(--elkg-radius);
    background: var(--elkg-ground);
}
[data-testid="stExpander"] summary {
    padding: 0.625rem 0.875rem;
    border-radius: var(--elkg-radius);
}
[data-testid="stExpander"] summary:hover {
    background: color-mix(in srgb, var(--elkg-accent) 6%, transparent);
}
[data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
    color: var(--elkg-accent);
}
[data-testid="stExpander"] details[open] > summary {
    border-radius: var(--elkg-radius) var(--elkg-radius) 0 0;
}
/* The explanations of the mapping step (key "explain-..."): plain folded
   rows like the other expanders, only their title in the accent, so they
   are still found, and a size smaller, so that the optional help does not
   outweigh the title of its part. No lightbulb, accent bar or tinted
   ground: that is the callout of generated pages. */
div[class*="st-key-explain-"] [data-testid="stExpander"] summary p,
div[class*="st-key-explain-"] [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
    color: var(--elkg-accent);
    font-size: 0.875rem;
    font-weight: 400;
}
/* What step 2 asks of the user, by icon (widgets.FINDING_ICONS): green for
   decided, the accent for optional, amber for a question. The icons stand
   above the boxes of the column roles, in the tabs of the checks and in the
   legend above both; the result lines (widgets.result_line) use the green
   and a grey one. Icons written into Markdown are span elements with role
   "img" and an inline vertical-align, hence the !important. Without this
   style the three icons still differ in shape. */
.st-key-findings-legend span[role="img"],
div[class*="st-key-line-"] span[role="img"] {
    font-size: 1.375rem;
    vertical-align: -0.3rem !important;
    margin-right: 0.15rem;
}
/* The name of a column role above its box (preprocessing._role_box), set
   like Streamlit's widget labels, 4 px above the box. */
[class*="st-key-rolebox-"] p {
    font-size: 0.875rem;
    line-height: 1.6;
    margin: 0 0 0.25rem;
}
/* Inline, not inline-block: only then does the no-break space after an icon
   keep it on the line of its first word on a narrow screen. Streamlit sets
   the display inline on the element, hence the !important. */
.st-key-findings-legend span[role="img"] {
    display: inline !important;
}
/* The legend stands inside the first part of step 2, between its sentence and
   the column boxes: a key, not content, so a size smaller and muted. */
.st-key-findings-legend p {
    font-size: 0.875rem;
    color: var(--elkg-mute);
}
.st-key-findings-legend span[role="img"] {
    font-size: 1.125rem;
    vertical-align: -0.25rem !important;
}
[class*="st-key-rolebox-"] span[role="img"],
[class*="st-key-finding-"] span[role="img"],
.st-key-checks [role="tab"] span[role="img"] {
    font-size: 1.25rem;
    vertical-align: -0.25rem !important;
    margin-right: 0.2rem;
}
.st-key-findings-legend span[aria-label="check_circle icon"],
[class*="st-key-rolebox-"] span[aria-label="check_circle icon"],
[class*="st-key-finding-"] span[aria-label="check_circle icon"],
.st-key-checks [role="tab"] span[aria-label="check_circle icon"],
div[class*="st-key-line-"] span[aria-label="check_circle icon"] {
    color: var(--elkg-green);
}
div[class*="st-key-line-"] span[aria-label="info icon"] {
    color: var(--elkg-mute);
}
.st-key-findings-legend span[aria-label="tune icon"],
[class*="st-key-rolebox-"] span[aria-label="tune icon"],
[class*="st-key-finding-"] span[aria-label="tune icon"],
.st-key-checks [role="tab"] span[aria-label="tune icon"] {
    color: var(--elkg-accent);
}
.st-key-findings-legend span[aria-label="help icon"],
[class*="st-key-rolebox-"] span[aria-label="help icon"],
[class*="st-key-finding-"] span[aria-label="help icon"],
.st-key-checks [role="tab"] span[aria-label="help icon"] {
    color: var(--elkg-amber);
}
/* One finding in a check's tab (widgets.finding_block): its icon and title on
   the first line, what it says and its control under the title, indented by
   the width of the icon, and air between two findings. */
div[class*="st-key-finding-"] {
    gap: 0.5rem;
    padding-left: 1.6rem;
}
/* Streamlit wraps a keyed container in a layout wrapper of its own, so the
   air goes between the wrappers. */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-finding-"])
    + [data-testid="stLayoutWrapper"]:has(> [class*="st-key-finding-"]) {
    margin-top: 1rem;
}
div[class*="st-key-finding-"] > div:first-child p {
    margin-left: -1.6rem;
}
/* The four checks of step 2 (widgets.check_tabs) as file tabs: each name in
   a box of its own on the recessed surface, the open one on the page ground
   with an accent line on top, joined to the framed panel below. Streamlit's
   underline under the open tab gives way to that. Without this style they
   are Streamlit's plain tabs again. The frame is the one box among the
   page's hairlines: as plain tab names, the four did not read as something
   to click. */
.st-key-checks {
    container: checks / inline-size;
}
.st-key-checks [role="tablist"] {
    gap: 0.375rem;
    flex-wrap: wrap;
    overflow: visible;
    align-items: flex-end;
    padding-left: 0.5rem;
}
.st-key-checks [data-testid="stTab"] {
    padding: 0.5rem 0.875rem;
    background: var(--elkg-sunk);
    border: 1px solid var(--elkg-line);
    border-bottom: 0;
    border-radius: var(--elkg-radius) var(--elkg-radius) 0 0;
    margin-bottom: -1px;
    position: relative;
}
.st-key-checks [data-testid="stTab"] p {
    color: var(--elkg-mute);
}
.st-key-checks [data-testid="stTab"]:hover {
    background: var(--elkg-accent-ground);
}
.st-key-checks [data-testid="stTab"]:hover p {
    color: var(--elkg-ink);
}
.st-key-checks [data-testid="stTab"][aria-selected="true"] {
    background: var(--elkg-ground);
    box-shadow: inset 0 3px 0 var(--elkg-accent);
    z-index: 1;
}
.st-key-checks [data-testid="stTab"][aria-selected="true"] p {
    color: var(--elkg-ink);
    font-weight: 600;
}
.st-key-checks [data-testid="stTab"]:focus-visible {
    outline: 2px solid var(--elkg-accent);
    outline-offset: -2px;
}
.st-key-checks [data-baseweb="tab-highlight"] {
    display: none;
}
.st-key-checks [data-baseweb="tab-border"] {
    height: 1px;
    background: var(--elkg-line);
}
.st-key-checks [role="tabpanel"] {
    border: 1px solid var(--elkg-line);
    border-top: 0;
    border-radius: 0 0 var(--elkg-radius) var(--elkg-radius);
    padding: 1.25rem;
}
/* Where the names do not fit on one line (a phone, a narrow column), a file
   tab on the second line would hang in the air: there each name is a button
   of its own, the open one tinted and outlined in the accent, above a panel
   framed on all sides. */
@container checks (max-width: 42rem) {
    .st-key-checks [role="tablist"] {
        padding-left: 0;
        padding-bottom: 0.75rem;
    }
    .st-key-checks [data-testid="stTab"] {
        border-bottom: 1px solid var(--elkg-line);
        border-radius: var(--elkg-radius);
        margin-bottom: 0;
    }
    .st-key-checks [data-testid="stTab"][aria-selected="true"] {
        background: var(--elkg-accent-ground);
        border-color: var(--elkg-accent);
        box-shadow: none;
    }
    .st-key-checks [data-baseweb="tab-border"] {
        display: none;
    }
    .st-key-checks [role="tabpanel"] {
        border-top: 1px solid var(--elkg-line);
        border-radius: var(--elkg-radius);
    }
}
/* The drawings (st.graphviz_chart): on the recessed surface, framed by a
   hairline; with no other boxes on the page, they are what the eye goes to. */
[data-testid="stGraphVizChart"] {
    background: var(--elkg-sunk);
    border: 1px solid var(--elkg-line);
    border-radius: var(--elkg-radius);
    padding: 0.875rem;
}
/* Graphviz measures their text in Helvetica, so it is set in Helvetica.
   Streamlit gives it the page's font, and IBM Plex Sans is wider: text ran out
   of its boxes and off the drawing. */
[data-testid="stGraphVizChart"] svg text {
    font-family: Helvetica, Arial, sans-serif;
}
/* The chains of the schema drawing (edges of the DOT class "chain", only
   while switched on): their dashes travel along the loop and so show its
   direction. Still for anyone whose system asks for less motion. */
[data-testid="stGraphVizChart"] g.edge.chain path {
    stroke-dasharray: 6 4;
    animation: elkg-flow 1.1s linear infinite;
}
@keyframes elkg-flow {
    to { stroke-dashoffset: -10; }
}
/* What the last change of the settings changed (DOT classes "changed" and
   "flash-0"/"flash-1"; no angle brackets in this sheet: st.html drops a style
   block with a tag-like text in it, and with it the whole page style) fades
   in, as a whole group and only its opacity. Don't turn its lines and text
   bold instead: that animates every path of the part while the browser is
   still laying out the new drawing, and the wider labels move every other
   box; both make the schema judder. The browser keeps the
   drawn elements between reruns, so a part changed twice in a row keeps its
   class; the flash classes alternate with every change and name two
   animations of their own, which makes the browser start the fade again. */
[data-testid="stGraphVizChart"] g.changed.flash-0 {
    animation: elkg-fade-0 0.8s ease-out;
}
[data-testid="stGraphVizChart"] g.changed.flash-1 {
    animation: elkg-fade-1 0.8s ease-out;
}
@keyframes elkg-fade-0 {
    from { opacity: 0.15; }
}
@keyframes elkg-fade-1 {
    from { opacity: 0.15; }
}
@media (prefers-reduced-motion: reduce) {
    [data-testid="stGraphVizChart"] g.edge.chain path,
    [data-testid="stGraphVizChart"] g.changed {
        animation: none !important;
    }
}
/* Turtle in the colours of the blueprint (report.turtle_html): set like a
   code block, the colours on the spans. */
pre.elkg-turtle {
    margin: 0;
    padding: 0.75rem 1rem;
    background: var(--elkg-sunk);
    border-radius: var(--elkg-radius);
    font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace;
    font-size: 0.8rem;
    line-height: 1.55;
    white-space: pre-wrap;
    /* break between terms; a term only where it does not fit on a line */
    overflow-wrap: anywhere;
    color: var(--elkg-ink);
}
/* In an explanation a little smaller, so that a line of the example fits
   the narrow column. */
div[class*="st-key-explain-"] pre.elkg-turtle {
    font-size: 0.7rem;
    padding: 0.6rem 0.75rem;
}
/* Each kind of value with its Turtle lines, closed off by a hairline so it
   is clear which lines belong to which choice. */
[class*="st-key-kind-"] {
    border-bottom: 1px solid var(--elkg-line);
    padding-bottom: 0.9rem;
    margin-bottom: 0.4rem;
}
.st-key-kind-attributes {
    border-bottom: none;
}
/* The attribute columns (mapping._attribute_selection): a column that goes
   into the graph is tinted, framed in the accent and ticked, one left out is
   pale and dashed. Streamlit's own pills differ only by a faint tint. */
[class*="st-key-pick_attrs_"] [data-testid="stBaseButton-pillsActive"] {
    background: var(--elkg-accent-ground);
    border-color: var(--elkg-accent);
}
[class*="st-key-pick_attrs_"] [data-testid="stBaseButton-pillsActive"] * {
    color: var(--elkg-accent);
}
[class*="st-key-pick_attrs_"] [data-testid="stBaseButton-pillsActive"] p::before {
    /* Streamlit's icon font: IBM Plex has no check mark, and the fallback
       drew it like a bold V. */
    content: "check";
    font-family: "Material Symbols Rounded";
    font-size: 1.1em;
    line-height: 1;
    vertical-align: -0.15em;
    margin-right: 0.3em;
}
[class*="st-key-pick_attrs_"] [data-testid="stBaseButton-pills"] {
    background: transparent;
    border-style: dashed;
}
[class*="st-key-pick_attrs_"] [data-testid="stBaseButton-pills"] * {
    color: var(--elkg-mute);
}
/* The last preview, faded while the next one is drawn in the background. */
.st-key-preview-stale {
    opacity: 0.4;
}
/* The preview at its natural size, scrolled sideways where it is wider than
   the page: its text is then 11 pt, about 15 px, as large as the page's.
   Shrunk to the column, a preview of two cases on BPI 2012 (1 616 pt)
   would come out at 46 %, its text at 7 px. The schema stays fitted:
   it is meant to be seen whole beside the switches. */
.st-key-preview-chart [data-testid="stGraphVizChart"],
.st-key-preview-stale [data-testid="stGraphVizChart"],
.st-key-preview-chart [data-testid="stImageContainer"],
.st-key-preview-stale [data-testid="stImageContainer"] {
    overflow-x: auto;
}
.st-key-preview-chart [data-testid="stGraphVizChart"] svg,
.st-key-preview-stale [data-testid="stGraphVizChart"] svg {
    max-width: none;
}
/* The picture Graphviz drew on the server (see mapping._preview_chart):
   Streamlit sets an image to the column's width inline, and its container, a
   column flexbox, stretches it to that width. */
.st-key-preview-chart [data-testid="stImageContainer"] img,
.st-key-preview-stale [data-testid="stImageContainer"] img {
    width: auto !important;
    max-width: none !important;
    align-self: flex-start;
}
/* The blueprint stays in view while the switches beside it scroll by, on
   windows wide and tall enough to hold both; elsewhere it scrolls along.
   Streamlit wraps the keyed blueprint container in a layout wrapper of its
   own height, the first child of the right column: that wrapper is what can
   travel down the column (which is as tall as the switches beside it).
   Plain descendant selectors, no :has(), which the browser would recheck on
   every change of the page. */
@media (min-height: 700px) {
    @container blocks (min-width: 701px) {
        .st-key-blocks [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:first-child {
            position: sticky;
            /* below Streamlit's fixed header (3.75rem), which hid its top */
            top: calc(3.75rem + 0.5rem);
            z-index: 2;
            /* never taller than the window: a schema with all its parts did
               not fit (948 px on a 900 px window) and lost its bottom while
               the settings scrolled by; now it scrolls on its own */
            max-height: calc(100vh - 3.75rem - 1rem);
            overflow-y: auto;
        }
    }
}
/* Settings and schema side by side need about 700 px; with less (a narrow
   window, or the sidebar open in a small one) the schema goes on top of the
   settings, in full width, instead of below all of them, where a change
   showed nowhere in sight. Measured on the container, not the window, so the
   sidebar counts. Streamlit itself only stacks columns below 640 px of
   window, and then the schema came last. */
.st-key-blocks {
    container: blocks / inline-size;
}
/* The forms (Literal, Per value, Per event) on one line; the quick select
   above them, four options in the full width, may still wrap on a phone. */
.st-key-blocks [data-testid="stRadio"] [role="radiogroup"] {
    flex-wrap: nowrap;
}
@container blocks (max-width: 700px) {
    .st-key-blocks > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100%;
    }
    .st-key-blocks > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
        order: -1;
    }
}
</style>
"""

#: Theme values the page style uses, as CSS custom properties. They are read
#: from ``.streamlit/config.toml``, so the CSS cannot drift from the theme; the
#: fallbacks are the same values (a test holds them equal).
_THEME_TOKENS = {
    "--elkg-ink": ("theme.textColor", "#171a1c"),
    "--elkg-accent": ("theme.primaryColor", "#1f5166"),
    "--elkg-line": ("theme.borderColor", "#e4e0d8"),
    "--elkg-mute": ("theme.grayTextColor", "#6e6a63"),
    "--elkg-ground": ("theme.backgroundColor", "#fbfaf7"),
    "--elkg-sunk": ("theme.secondaryBackgroundColor", "#f2f0ea"),
    "--elkg-green": ("theme.greenColor", "#2c6b58"),
    "--elkg-accent-ground": ("theme.blueBackgroundColor", "#e6eef1"),
    "--elkg-amber": ("theme.orangeColor", "#8a6420"),
    "--elkg-amber-ground": ("theme.orangeBackgroundColor", "#f6f0e3"),
    "--elkg-radius": ("theme.baseRadius", "0.5rem"),
    "--elkg-heading-font": ("theme.headingFont", "IBM Plex Sans, system-ui, sans-serif"),
}


def _theme_tokens() -> str:
    """A style block declaring :data:`_THEME_TOKENS` on ``:root``."""
    values = "".join(
        f"{name}: {st.get_option(option) or fallback}; "
        for name, (option, fallback) in _THEME_TOKENS.items()
    )
    return f"<style>:root {{ {values}}}</style>"


def render_page_style() -> None:
    """Spacing and forms the theme cannot set, see :data:`_PAGE_STYLE`.

    ``st.html`` with nothing but a style block goes to Streamlit's event
    container and takes no place on the page; ``st.markdown`` left an empty
    element there, one more gap between title and step bar.
    """
    st.html(_theme_tokens() + _PAGE_STYLE + _kind_style())


#: The controls of the mapping step and the colour of what they set in the
#: graph schema: the containers of the forms, then the switches by key.
_KIND_CONTROLS = {
    "activity": ("kind-activity", "w_map_activity_chain"),
    "resource": ("kind-resource", "w_map_resource_chain"),
    "timestamp": ("kind-timestamp", "w_map_timestamp_chain"),
    "value": ("kind-attributes", "w_map_attributes_chain"),
}


def _kind_style() -> str:
    """A style block that colours the mapping controls like their parts in the drawings.

    Each form and chain switch gets the colour its part has in the graph
    schema and the preview, so a change is found in both: the name and the
    chosen segment of a form, the name of a switch (its grey second line
    keeps its grey). The switches between case and events are blue, the one
    across cases violet.
    """
    rules = []
    for kind, (container, chain) in _KIND_CONTROLS.items():
        colour = _KIND_COLOURS[kind]
        rules += [
            f'.st-key-{container} [data-testid="stWidgetLabel"] p {{ color: {colour}; }}',
            f'.st-key-building-blocks .st-key-{container} [data-testid="stRadio"] '
            f'label[data-baseweb="radio"]:has(input:checked) {{ background: {colour}; }}',
            f".st-key-{chain} p {{ color: {colour}; }}",
        ]
    for key in ("w_map_event_chain", "w_map_back_edge", "w_map_case_order"):
        rules.append(f".st-key-{key} p {{ color: {_CONTROL_FLOW_COLOUR}; }}")
    rules.append(f".st-key-w_map_across_cases p {{ color: {_ACROSS_COLOUR}; }}")
    return "<style>\n" + "\n".join(rules) + "\n</style>"


#: The script of :func:`render_scroll_reset`. Streamlit's main area is what
#: scrolls; the outer container and the window are reset too, in case an
#: update moves the scrolling there.
_SCROLL_TO_TOP = """<script>
const page = window.parent.document;
for (const id of ["stMain", "stAppViewContainer"]) {
    const area = page.querySelector('[data-testid="' + id + '"]');
    if (area) area.scrollTo(0, 0);
}
window.parent.scrollTo(0, 0);
</script>"""


#: Brings an expander that the user opens into view, so the click shows an
#: effect: one at the bottom of the window, or of the graph schema that
#: scrolls on its own, unfolded out of sight. It waits for Streamlit's
#: unfolding (0.6 s, the inline height is cleared at its end), then scrolls
#: only as far as needed (``nearest``): an expander already in view stays
#: where it is. Only on a click on its title, so an expander drawn open by a
#: rerun never moves the page. Runs in the page itself, not in the iframe,
#: because Streamlit may remove the iframe and with it its timers.
_UNFOLD_INTO_VIEW = """
document.addEventListener("click", (event) => {
    const summary = event.target.closest && event.target.closest('[data-testid="stExpander"] summary');
    if (!summary || summary.parentElement.open) return;
    const box = summary.parentElement;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let tries = 0;
    function settle() {
        if (box.style.height && ++tries < 30) { setTimeout(settle, 50); return; }
        if (box.isConnected && box.open) {
            box.scrollIntoView({behavior: still ? "auto" : "smooth", block: "nearest"});
        }
    }
    setTimeout(settle, 50);  // after Streamlit's own click handler started the unfolding
}, true);
"""

#: Puts :data:`_UNFOLD_INTO_VIEW` into the page once, as a script of the page.
_INSTALL_UNFOLD = (
    "<script>\nconst host = window.parent.document;\n"
    'if (!host.getElementById("elkg-unfold")) {\n'
    '    const tag = host.createElement("script");\n'
    '    tag.id = "elkg-unfold";\n'
    f"    tag.textContent = {json.dumps(_UNFOLD_INTO_VIEW)};\n"
    "    host.head.appendChild(tag);\n"
    "}\n</script>"
)


def render_scroll_reset(step: int) -> None:
    """Open every step at the top of the page.

    Streamlit keeps the scroll position of its main area when a rerun shows
    another step, so "Next" at the bottom of a long step opened the next one
    halfway down. Only a script can scroll, and of Streamlit's elements only
    the component iframe runs one (``st.html`` drops scripts). The iframe's
    content names the step: Streamlit reloads it, and the script runs, only
    when the step changes, so a click within a step leaves the page where it
    is. The iframe takes no room (CSS in :data:`_PAGE_STYLE`).

    The same iframe installs :data:`_UNFOLD_INTO_VIEW` once in the page.
    """
    with st.container(key="scroll_reset"):
        components.html(f"<!-- step {step} -->{_SCROLL_TO_TOP}{_INSTALL_UNFOLD}", height=0)


#: The script of :func:`render_pending_scroll`; ``TARGET`` is a container's
#: key and ``BLOCK`` where it goes (``start`` or ``nearest``), both set by
#: :func:`widgets.request_scroll`. It waits up to two seconds for the section to be drawn, and glides
#: there unless the system asks for less motion.
_SCROLL_TO_SECTION = """<script>
const page = window.parent.document;
const still = window.parent.matchMedia("(prefers-reduced-motion: reduce)").matches;
let tries = 0;
(function go() {
    const target = page.querySelector(".st-key-TARGET");
    if (target) {
        target.scrollIntoView({behavior: still ? "auto" : "smooth", block: "BLOCK"});
    } else if (++tries < 20) {
        setTimeout(go, 100);
    }
})();
</script>"""


def render_pending_scroll(state: State) -> None:
    """Scroll to the section a run just filled, once.

    A run's result appears below its button, often under the bottom of the
    window, so a click seemed to do nothing and "Next" stayed out of sight.
    Called at the end of the page, so the section is there to scroll to. The
    script carries the time, so its iframe is new each time and runs.
    """
    target = state.get("elkg_scroll_to")
    if not target:
        return
    state["elkg_scroll_to"] = None
    key, block = target
    script = _SCROLL_TO_SECTION.replace("TARGET", key).replace("BLOCK", block)
    with st.container(key="scroll_to"):
        components.html(f"<!-- {time.time_ns()} -->{script}", height=0)


# Frame: step bar, navigation, sidebar
# ---------------------------------------------------------------------------
def render_environment_check() -> None:
    """Warn at the top when this Python is not the one the tool was measured with.

    Typically the GUI was started with ``streamlit run app.py`` from a Python
    other than the project's venv; the start scripts avoid that.
    """
    message = environment.mismatch_message(environment.version_mismatches())
    if message:
        st.warning(message)


def render_step_indicator(state: State) -> None:
    """One button per step: jump to any step whose input exists.

    Plain text in a row, the open step underlined (the CSS in
    :data:`_PAGE_STYLE` finds the row by its key); a locked step is greyed
    and its tooltip says what it waits for. Which steps are done shows the
    sidebar's list, so the row carries no icons.

    Each button is as wide as its label, in a row that wraps: where the page
    is narrow, a whole step moves to the next line. In four equal columns
    the label would break mid-word instead (``Preproc|essing``).
    """
    status = state_mod.step_status(state)
    current = state["elkg_step"]
    with st.container(
        horizontal=True, vertical_alignment="center", gap="small", key="step_bar"
    ):
        for step, title in _STEP_TITLES.items():
            locked = status[step] == "locked"
            st.button(
                f"{step} {title}",
                key=f"btn_step_{step}",
                type="primary" if step == current else "tertiary",
                disabled=locked,
                help=(
                    f"Opens once step {step - 1}, {_STEP_TITLES[step - 1]}, "
                    "has run."
                    if locked
                    else None
                ),
                width="content",
                on_click=state_mod.go_to_step,
                args=(state, step),
            )


def render_navigation(state: State) -> None:
    """Back and next buttons; the last step offers a restart instead of next."""
    allowed = state_mod.allowed_steps(state)
    current = state["elkg_step"]
    # "Load another log" needs more room than "Next": in a sixth of the page it
    # broke into three lines at a 1024 px window.
    last = current == state_mod.STEP_EXPORT
    back, _, forward = st.columns([1, 3, 2] if last else [1, 4, 1])
    back.button(
        "Back",
        key="btn_back",
        disabled=current == state_mod.STEP_UPLOAD,
        width="stretch",
        on_click=state_mod.go_to_step,
        args=(state, current - 1),
    )
    if current == state_mod.STEP_EXPORT:  # nothing comes after the export
        forward.button(
            "Load another log",
            key="btn_another_log",
            width="stretch",
            on_click=_restart,
            args=(st.session_state,),
            help="Starts over: discards the log, the settings and the results of this session.",
        )
        return
    forward.button(
        "Next",
        key="btn_next",
        type="primary" if (current + 1) in allowed else "secondary",
        disabled=(current + 1) not in allowed,
        width="stretch",
        on_click=state_mod.go_to_step,
        args=(state, current + 1),
    )


def render_sidebar(state: State) -> None:
    """The four steps as a list, each with the key figure of its result.

    The list is meant to be read at a glance, so everything else a run left
    behind (warnings, ``summary()``, file paths) sits in one expander below it.
    """
    with st.sidebar:
        st.header("Progress", anchor=False)
        status = state_mod.step_status(state)
        for step, title in _STEP_TITLES.items():
            _step_row(state, step, title, status[step])
        if state["elkg_raw_df"] is None:
            return
        with st.expander("Details of the runs"):
            _upload_details(state)
            _preprocessing_details(state)
            _mapping_details(state)
            _export_details(state)
        st.divider()
        st.button(
            "Start over",
            key="btn_restart",
            on_click=_restart,
            args=(st.session_state,),
            help="Discards the log, the settings and the results of this session.",
        )


def _restart(state: State) -> None:
    """"Start over": forget the log, every setting and every result."""
    state_mod.reset_state(state)


def _step_row(state: State, step: int, title: str, status: str) -> None:
    """Icon and title of one step, below them its result or why there is none."""
    current = step == state["elkg_step"]
    if current:
        name = f":blue[**{title}**]"
    elif status == "locked":
        name = f":gray[{title}]"
    else:
        name = f"**{title}**"
    # The icon column is as narrow as the icon: Streamlit's sidebar is 256
    # pixels wide, and every pixel here is one the file names below lack.
    icon, text = st.columns([1, 9], gap=None)
    icon.markdown(_LIST_ICONS["current" if current and status != "done" else status])
    with text.container(gap=None):
        st.markdown(name)
        if status == "done":
            _RESULT_LINES[step](state)
            if step in state_mod.stale_steps(state):
                st.badge("settings changed", icon=":material/edit:", color="orange")
        elif current:
            st.caption("current step")
        elif status == "open":
            st.caption("not run yet")
        else:
            st.caption(f"after step {step - 1}, {_STEP_TITLES[step - 1]}")


def _upload_line(state: State) -> None:
    """Sidebar caption of step 1: file name, rows and columns."""
    df = state["elkg_raw_df"]
    st.caption(
        f"{logic.wrappable_name(state['elkg_source_name'])}  \n"
        f"{_fmt_int(len(df))} rows, {df.shape[1]} columns"
    )


def _preprocessing_line(state: State) -> None:
    """Sidebar caption of step 2: events and cases left, a badge for warnings."""
    prep = state["elkg_prep_result"]
    after = prep.report_after
    st.caption(f"{_fmt_int(after.n_events)} events, {_fmt_int(after.n_cases)} cases")
    if prep.warnings:
        n = len(prep.warnings)
        st.badge(
            "1 warning" if n == 1 else f"{n} warnings",
            icon=":material/warning:",
            color="orange",
        )


def _mapping_line(state: State) -> None:
    """Sidebar caption of step 3: the triples, and whether they went into a file."""
    line = f"{_fmt_int(state['elkg_map_result'].n_triples)} triples"
    if state.get("elkg_map_file") is not None:
        line += ", straight into a file"
    st.caption(line)


def _export_line(state: State) -> None:
    """Sidebar caption of step 4: the graph file, its size and the other files."""
    result = state["elkg_export_result"]
    # The graph, plus whichever companions were ticked: the details list all
    # of them, so the line counts them too.
    extra = (
        (state["elkg_log_export_result"] is not None)
        + (state["elkg_vocab_export_path"] is not None)
        + (state["elkg_report_export_path"] is not None)
    )
    line = f"{logic.wrappable_name(result.path.name)}  \n{logic.human_size(result.file_size_bytes)}"
    if extra:
        line += f", {extra} more file{'s' if extra > 1 else ''}"
    st.caption(line)


_RESULT_LINES = {
    state_mod.STEP_UPLOAD: _upload_line,
    state_mod.STEP_PREPROCESSING: _preprocessing_line,
    state_mod.STEP_MAPPING: _mapping_line,
    state_mod.STEP_EXPORT: _export_line,
}


def _details(title: str, rows) -> None:
    """Show one step of the run details: its name, then a table of ``rows``.

    Name and value per row are set in the same small table as on the page (CSS
    for the sidebar in :data:`_PAGE_STYLE`). Names and paths may break after
    ``_``, ``-`` and ``/``.
    """
    st.markdown(f"**{title}**")
    plain_table([(name, logic.wrappable_name(str(value))) for name, value in rows])


def _upload_details(state: State) -> None:
    """The sidebar's table for step 1: file, folder and size of the loaded log."""
    df = state["elkg_raw_df"]
    path = Path(state["elkg_source_path"])
    _details("1 Load", [
        ("File", path.name),
        ("Folder", path.parent),
        ("Read", f"{_fmt_int(len(df))} rows, {df.shape[1]} columns"),
    ])


def _preprocessing_details(state: State) -> None:
    """The sidebar's table for step 2: figures, warnings, what was done."""
    prep = state["elkg_prep_result"]
    if prep is None:
        return
    before, after = prep.report_before, prep.report_after
    _details("2 Preprocessing", [
        ("Events", f"{_fmt_int(before.n_events)} → {_fmt_int(after.n_events)}"),
        ("Cases", f"{_fmt_int(before.n_cases)} → {_fmt_int(after.n_cases)}"),
        ("Activities", _fmt_int(after.n_activities)),
        ("Variants", _fmt_int(after.n_variants)),
    ])
    for warning in prep.warnings:
        st.warning(warning)
    # What the preprocessing did, as on the page: a list, smaller here (CSS by key).
    st.container(key="run-steps").markdown(
        "What the preprocessing did:\n\n"
        + "\n".join(f"- {logic.markdown_escape(line)}" for line in prep.actions_log)
    )


def _mapping_details(state: State) -> None:
    """The sidebar's table for step 3: the run's settings, size and duration."""
    result = state["elkg_map_result"]
    if result is None:
        return
    options = state["elkg_map_options"]
    on = {True: "on", False: "off"}
    rows = [
        ("Preset", PRESET_LABELS[options.preset_name() or logic.CUSTOM_PRESET]),
        ("Activity", LEVEL_LABELS[options.activity]),
        ("Resource", LEVEL_LABELS[options.resource]),
        ("Timestamp", LEVEL_LABELS[options.timestamp]),
        ("Attributes", LEVEL_LABELS[options.attributes]),
        ("Trace", on[options.event_chain]),
        ("Link back to case", on[options.case_back_edge]),
        ("Case order", on[options.case_order]),
        ("Across cases", on[options.chains_across_cases]),
        ("Triples", _fmt_int(result.n_triples)),
        ("Missing values", _fmt_int(sum(result.empty_cells.values()))),
    ]
    if result.durations:
        time = f"{_fmt_decimal(sum(result.durations.values()))} s"
        if result.n_blocks > 1:
            time += f", in {result.n_blocks} parts"
        rows.append(("Duration", time))
    _details("3 Mapping", rows)


def _export_details(state: State) -> None:
    """The sidebar's table for step 4: the files the export wrote."""
    result = state["elkg_export_result"]
    if result is None:
        return
    rows = [
        ("Graph", result.path.name),
        ("File size", logic.human_size(result.file_size_bytes)),
        ("Folder", result.path.parent),
    ]
    log_result = state["elkg_log_export_result"]
    if log_result is not None:
        rows.append(("Event log", Path(log_result.path).name))
    vocab_path = state["elkg_vocab_export_path"]
    if vocab_path is not None:
        rows.append(("Ontology", Path(vocab_path).name))
    report_path = state["elkg_report_export_path"]
    if report_path is not None:
        rows.append(("Report", Path(report_path).name))
    _details("4 Export", rows)
