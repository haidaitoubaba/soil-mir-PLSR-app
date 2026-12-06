from datetime import date, time
from unittest.mock import Mock

import pytest

from soil_mir import ui_state
from soil_mir.ui_navigation import section_key
from test_cross_instrument_qc import _batch, _mixed
from test_expected_replicates import _open_setup


@pytest.mark.parametrize("stored", [False, True], ids=["first-render", "remembered"])
@pytest.mark.parametrize(
    ("kind", "kwargs", "remembered", "rendered", "default_arg", "widget_default"),
    [
        ("number_input", {"value": 11}, 13, 13, "value", 13),
        ("number_input", {"min_value": 2}, 3, 3, "value", 3),
        ("text_input", {"value": "First"}, "Edited", "Edited", "value", "Edited"),
        ("text_area", {"value": "First"}, "Line\nTwo", "Line\nTwo", "value", "Line\nTwo"),
        ("slider", {"value": (0, 10)}, (2, 8), (2, 8), "value", (2, 8)),
        ("checkbox", {"value": True}, False, False, "value", False),
        ("toggle", {"value": False}, True, True, "value", True),
        ("date_input", {"value": date(2026, 1, 1)}, date(2026, 2, 1),
         date(2026, 2, 1), "value", date(2026, 2, 1)),
        ("time_input", {"value": time(9)}, time(10), time(10), "value", time(10)),
        ("color_picker", {"value": "#000000"}, "#ffffff", "#ffffff", "value", "#ffffff"),
        ("selectbox", {"options": ["A", "B"], "index": 0}, "B", "B", "index", 1),
        ("radio", {"options": ("A", "B"), "index": 0}, "B", "B", "index", 1),
        ("multiselect", {"options": ["A", "B"], "default": ["A"]},
         ["B", "stale"], ["B"], "default", ["B"]),
        ("selectbox", {"options": ["A", "B"], "index": 1}, "stale", "A", "index", 0),
        ("selectbox", {"options": ["A", "B"], "index": None}, None, None, "index", None),
        ("selectbox", {"options": ["A", None], "index": 0}, None, None, "index", 1),
    ],
)
def test_remember_widget_passes_default(
    monkeypatch, stored, kind, kwargs, remembered, rendered, default_arg, widget_default,
):
    saved_key, widget_key = "rc6_value_example", "_rc6_value_example"
    state = {saved_key: remembered} if stored else {}
    monkeypatch.setattr(ui_state.st, "session_state", state)
    container = Mock()
    widget = getattr(container, kind)
    widget.return_value = rendered

    result = ui_state.remember_widget(container, kind, "Example", key="example", **kwargs)

    assert widget.call_count == 1
    args, passed = widget.call_args
    assert args == ("Example",)
    assert passed.pop("key") == widget_key
    assert callable(passed.pop("on_change"))
    assert passed == ({**kwargs, default_arg: widget_default} if stored else kwargs)
    if stored:
        assert state[widget_key] == rendered
    assert state[saved_key] == result == rendered


def test_qc_setup_values_survive_hidden_widgets(tmp_path, monkeypatch):
    _batch(tmp_path, monkeypatch, _mixed(), expected=None)
    app = _open_setup(tmp_path)
    bruker_key = "_rc6_value_qc_expected_bruker"
    count_mode_key = "_rc6_value_qc_count_mode"
    similarity_key = "_rc6_value_qc_similarity"

    assert app.number_input(key=bruker_key).value == 3
    app.number_input(key=bruker_key).set_value(4).run()
    app.selectbox(key=count_mode_key).set_value("Planned count unknown").run()
    assert not app.exception
    assert all(widget.key != bruker_key for widget in app.number_input)
    app.selectbox(key=count_mode_key).set_value("Batch default with sample exceptions").run()
    assert not app.exception
    assert app.number_input(key=bruker_key).value == 4

    app.number_input(key=similarity_key).set_value(98.7).run()
    app.button(key=section_key("qc", "Overview")).click().run()
    assert not app.exception
    assert all(widget.key != similarity_key for widget in app.number_input)
    app.button(key=section_key("qc", "Setup")).click().run()
    assert not app.exception
    assert app.number_input(key=similarity_key).value == 98.7
