import re
from pathlib import Path

import streamlit
from streamlit.testing.v1 import AppTest

from soil_mir.ui_navigation import COMPACT_KEY, PAGES, SIDEBAR_SELECTORS, compact_css

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "app" / "Home.py"
TOGGLE = "sidebar_compact_toggle"
# The expanded sidebar as it was before the compact mode, after the toggle button.
EXPANDED = [
    ("markdown", "### :material/eco: Soil MIR Studio"), ("caption", "Workspace"),
    ("page_link", "Home"), ("page_link", "Spectral QC"), ("divider", "---"),
    ("caption", "Calibration"), ("page_link", "Cleanup"), ("page_link", "Modeling Data"),
    ("page_link", "Configuration"), ("page_link", "Run"), ("page_link", "Results"),
    ("divider", "---"), ("page_link", "Predict"), ("page_link", "Run History"),
    ("divider", "---"), ("caption", ":material/hard_drive: Local workspace"),
]


def _nodes(app):
    def walk(node):
        children = getattr(node, "children", None)
        if isinstance(children, dict):
            for child in children.values():
                yield from walk(child)
        elif children is None or not children:
            yield node
    return [node for node in walk(app.sidebar) if node is not app.sidebar]


def _sidebar(app):
    return [(node.type, node.proto.label if node.type == "page_link" else node.value)
            for node in _nodes(app)]


def _home():
    app = AppTest.from_file(HOME, default_timeout=30).run()
    assert not app.exception
    return app


def test_expanded_sidebar_is_unchanged_apart_from_the_toggle():
    app = _home()
    assert _nodes(app)[0].type == "button" and _nodes(app)[0].key == TOGGLE
    assert _sidebar(app)[1:] == EXPANDED
    assert "<style>" not in str(_sidebar(app))
    assert "nav" not in app.query_params


def test_compact_mode_shows_icons_only_and_keeps_every_page():
    app = _home()
    app.sidebar.button(key=TOGGLE).click().run()
    assert app.session_state[COMPACT_KEY] is True
    assert app.query_params["nav"] == "compact"
    items = _sidebar(app)
    links = [node for node in _nodes(app) if node.type == "page_link"]
    assert [link.proto.label for link in links] == [title for _, title, _, _ in PAGES]
    assert all(link.proto.help == link.proto.label and not link.proto.disabled
               for link in links)
    assert [kind for kind, _ in items].count("divider") == 3
    assert not any(kind == "caption" for kind, _ in items)
    assert not any("Soil MIR Studio" in str(value) for _, value in items)
    styles = [node.value for node in _nodes(app) if node.type == "markdown"]
    assert styles == [compact_css()]


def test_compact_mode_survives_page_switches_and_turns_off():
    app = _home()
    app.sidebar.button(key=TOGGLE).click().run()
    for _, _, path, _ in PAGES[1:]:
        app.switch_page(path).run()
        assert not app.exception
        assert app.session_state[COMPACT_KEY] is True
    # AppTest runs a switched page on its own; the sidebar is drawn again from Home.
    app.switch_page("Home.py").run()
    assert compact_css() in [n.value for n in _nodes(app) if n.type == "markdown"]
    app.sidebar.button(key=TOGGLE).click().run()
    assert app.session_state[COMPACT_KEY] is False
    assert "nav" not in app.query_params
    assert _sidebar(app)[1:] == EXPANDED


def test_refresh_with_query_parameter_opens_compact():
    app = AppTest.from_file(HOME, default_timeout=30)
    app.query_params["nav"] = "compact"
    app.run()
    assert app.session_state[COMPACT_KEY] is True
    other = AppTest.from_file(HOME, default_timeout=30)
    other.query_params["nav"] = "something-else"
    other.run()
    assert other.session_state[COMPACT_KEY] is False


def test_compact_style_uses_test_ids_this_streamlit_still_renders():
    # Guard the Streamlit test ids and key-generated class used by the compact style.
    static = Path(streamlit.__file__).parent / "static"
    bundle = "\n".join(path.read_text(encoding="utf-8", errors="ignore")
                       for path in static.rglob("*.js"))
    ids = {name for selector in SIDEBAR_SELECTORS.values()
           for name in re.findall(r'data-testid="([\w-]+)"', selector)}
    assert ids >= {"stSidebar", "stPageLink-NavLink", "stMarkdownContainer"}
    missing = [name for name in sorted(ids)
               if not re.search(rf"[`\"']{re.escape(name)}[`\"']", bundle)]
    assert not missing, f"Streamlit no longer renders data-testid {missing}"
    assert "st-key-" in bundle
    assert _nodes(_home())[0].key == TOGGLE
    assert SIDEBAR_SELECTORS["toggle"] == f".st-key-{TOGGLE} button"
    css = compact_css()
    assert "<script" not in css and all(selector in css for selector in
                                        SIDEBAR_SELECTORS.values())


def test_compact_style_centres_the_sidebar_items():
    css = compact_css().removeprefix("<style>")
    rules = {selector.strip(): body for selector, body in re.findall(r"([^{}]+)\{([^{}]+)\}", css)}
    sidebar = SIDEBAR_SELECTORS["sidebar"]
    expected = {
        '[data-testid="stSidebarContent"]': (
            "padding-left: 0 !important", "padding-right: 0 !important",
        ),
        '[data-testid="stSidebarUserContent"]': (
            "padding-left: 0 !important", "padding-right: 0 !important",
        ),
        '[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"]': (
            "display: flex !important", "justify-content: center !important",
            "width: 100% !important",
        ),
        '[data-testid="stPageLink-NavLink"]': (
            "width: 40px !important", "min-height: 32px", "padding: 0 !important",
            "justify-content: center !important",
            "margin-left: auto !important", "margin-right: auto !important",
            "gap: 0 !important",
        ),
        "hr": (
            "width: 32px !important", "margin-left: auto !important",
            "margin-right: auto !important",
        ),
        f".st-key-{TOGGLE} button": (
            "width: 40px !important", "min-width: 40px !important",
            "margin-left: auto !important", "margin-right: auto !important",
            "justify-content: center !important",
        ),
    }
    for selector, declarations in expected.items():
        rule = rules[f"{sidebar} {selector}"]
        assert set(declarations) <= {part.strip() for part in rule.split(";")}


def test_compact_style_preserves_vertical_spacing():
    declarations = re.findall(r"([\w-]+):\s*([^;}]+)", compact_css())
    for name, value in declarations:
        assert name not in {"margin-top", "margin-bottom", "padding-top", "padding-bottom"}
        # A margin shorthand would also reset the native top and bottom margins.
        assert name != "margin"
        if name == "padding":
            # The link's zero padding predates centring and keeps its native height.
            assert value.removesuffix("!important").strip() == "0"
