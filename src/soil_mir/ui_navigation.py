"""Native, local navigation definitions for RC7."""
from __future__ import annotations

import inspect

import streamlit as st


# Material Symbols are shipped by Streamlit, not fetched from an external CDN.
PAGES = (
    ("home", "Home", None, "home"),
    ("qc", "Spectral QC", "pages/1_Spectral_QC.py", "document_scanner"),
    ("cleanup", "Cleanup", "pages/1_Cleanup.py", "cleaning_services"),
    ("data", "Modeling Data", "pages/1_Data.py", "database"),
    ("configuration", "Configuration", "pages/2_Configuration.py", "tune"),
    ("run", "Run", "pages/3_Run.py", "play_circle"),
    ("results", "Results", "pages/4_Results.py", "monitoring"),
    ("predict", "Predict", "pages/5_Predict.py", "my_location"),
    ("history", "Run History", "pages/6_Run_History.py", "history"),
)

ICONS = {
    "Input Data": "folder_open",
    "Data Overview": "dashboard",
    "Data Acceptance": "verified_user",
    "Setup": "settings",
    "Overview": "dashboard",
    "Diagnostics": "monitoring",
    "Review": "fact_check",
    "Export": "download",
    "Calibration": "science",
    "General": "settings",
    "Validation": "verified_user",
    "Preprocessing": "waves",
    "Advanced": "tune",
    "Profiles": "bookmark",
    "Preflight": "checklist",
    "Execution": "play_arrow",
    "Summary": "task",
    "Model Selection": "my_location",
    "Detailed Results": "table_chart",
    "Model": "layers",
    "Compatibility": "verified_user",
    "Prediction": "play_arrow",
    "Results": "bar_chart",
    "Run Library": "library_books",
    "Run Details": "description",
    "Saved Models": "layers",
    "Management": "settings",
}


def material(name):
    return f":material/{name}:"


def section_key(page, section):
    return f"rc7_nav_{page}_{section}"


def tile_label(label, icon, selected=False):
    """Use a Markdown hard break to place the label below the icon."""
    return f"{material(icon)}  \n" + (f"**{label}**" if selected else label)


def tile_button(container, label, icon, *, key, selected, on_click=None, args=()):
    kwargs = {
        "key": key, "help": label, "type": "primary" if selected else "secondary",
        "use_container_width": True, "on_click": on_click, "args": args,
    }
    # Older supported Streamlit versions wrap labels by default.
    if "wrap" in inspect.signature(st.button).parameters:
        kwargs["wrap"] = True
    return container.button(tile_label(label, icon, selected), **kwargs)


COMPACT_KEY = "sidebar_compact"
COMPACT_PARAM = ("nav", "compact")
COMPACT_WIDTH = 72
# Selectors for the Streamlit elements styled in the compact sidebar.
SIDEBAR_SELECTORS = {
    "sidebar": '[data-testid="stSidebar"]',
    "sidebar_content": '[data-testid="stSidebarContent"]',
    "content": '[data-testid="stSidebarUserContent"]',
    "element": '[data-testid="stElementContainer"]',
    "link": '[data-testid="stPageLink-NavLink"]',
    "link_text": '[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"]',
    "divider": "hr",
    "toggle": ".st-key-sidebar_compact_toggle button",
    "resize": '[data-testid="stSidebarResizeHandle"]',
}


def compact_css():
    """Narrow the icon-only sidebar and centre its links, toggle and dividers."""
    s = {key: f'{SIDEBAR_SELECTORS["sidebar"]} {value}' for key, value in
         SIDEBAR_SELECTORS.items() if key != "sidebar"}
    width = f"{COMPACT_WIDTH}px"
    return (
        "<style>"
        f'{SIDEBAR_SELECTORS["sidebar"]} {{width: {width} !important; '
        f"min-width: {width} !important; max-width: {width} !important;}}"
        f'{s["sidebar_content"]} {{padding-left: 0 !important; padding-right: 0 !important;}}'
        f'{s["content"]} {{padding-left: 0 !important; padding-right: 0 !important;}}'
        f'{s["content"]} {SIDEBAR_SELECTORS["element"]} {{display: flex !important; '
        "justify-content: center !important; width: 100% !important;}"
        f'{s["link_text"]} {{display: none !important;}}'
        f'{s["link"]} {{width: 40px !important; min-height: 32px; padding: 0 !important; '
        "justify-content: center !important; margin-left: auto !important; "
        "margin-right: auto !important; gap: 0 !important;}"
        f'{s["divider"]} {{width: 32px !important; margin-left: auto !important; '
        "margin-right: auto !important;}"
        f'{s["toggle"]} {{width: 40px !important; min-width: 40px !important; '
        "margin-left: auto !important; margin-right: auto !important; "
        "justify-content: center !important;}"
        f'{s["resize"]} {{display: none !important;}}'
        "</style>"
    )


def _sync_compact():
    """Session state holds the mode across pages; ?nav=compact keeps it after a refresh."""
    state, params = st.session_state, st.query_params
    if COMPACT_KEY not in state:
        state[COMPACT_KEY] = params.get(COMPACT_PARAM[0]) == COMPACT_PARAM[1]
    compact = state[COMPACT_KEY]
    if compact and params.get(COMPACT_PARAM[0]) != COMPACT_PARAM[1]:
        params[COMPACT_PARAM[0]] = COMPACT_PARAM[1]
    elif not compact and COMPACT_PARAM[0] in params:
        del params[COMPACT_PARAM[0]]
    return compact


def _toggle_compact():
    st.session_state[COMPACT_KEY] = not st.session_state.get(COMPACT_KEY, False)


def render_sidebar(home):
    """Register the original page paths; render a single native page-link menu."""
    pages = [
        (identifier, title, st.Page(home if path is None else path, title=title,
                                    default=path is None), icon)
        for identifier, title, path, icon in PAGES
    ]
    active = st.navigation([page for _, _, page, _ in pages], position="hidden")
    compact = _sync_compact()
    with st.sidebar:
        st.button("", key="sidebar_compact_toggle", type="tertiary", on_click=_toggle_compact,
                  icon=material("left_panel_open" if compact else "left_panel_close"),
                  help="Show page names" if compact else "Show icons only")
        if compact:
            st.markdown(compact_css(), unsafe_allow_html=True)
        else:
            st.markdown(f"### {material('eco')} Soil MIR Studio")
            st.caption("Workspace")
        for identifier, title, page, icon in pages:
            if identifier in ("cleanup", "predict"):
                st.divider()
            if identifier == "cleanup" and not compact:
                st.caption("Calibration")
            # Native page links handle active-page styling and routing.
            st.page_link(page, label=title, icon=material(icon),
                         help=title, use_container_width=True)
        st.divider()
        if not compact:
            st.caption(f"{material('hard_drive')} Local workspace")
    return active
