from pathlib import Path

from streamlit.testing.v1 import AppTest

from soil_mir.methods import VALIDATION_METHOD_LABELS
from soil_mir.preprocessing import LEGACY_PREPROCESSING_NAMES
from soil_mir.services import local_paths
from soil_mir.services.model_catalog import model_file_identity
from soil_mir.services.profiles import save_profile
from soil_mir.ui_navigation import section_key

from test_model_catalog import create_run

PAGES = Path(__file__).resolve().parents[1] / "app" / "pages"


def test_configuration_sections_preserve_drafts(tmp_path):
    app = AppTest.from_file(PAGES / "2_Configuration.py", default_timeout=20)
    app.session_state["soil_mir_properties"] = ["TC", "TN"]
    app.session_state["soil_mir_output_dir"] = str(tmp_path)
    app.run()
    assert not app.exception
    app.multiselect(key="_rc6_cfg_cfg_selected_properties").set_value(["TC"]).run()
    app.number_input(key="_rc6_cfg_cfg_wn_min").set_value(650.0).run()
    app.button(key=section_key("configuration", "Validation")).click().run()
    assert not app.exception
    app.multiselect(key="_rc6_cfg_cfg_validation_methods").set_value(["kfold"]).run()
    app.number_input(key="_rc6_cfg_cfg_random_seed").set_value(100).run()
    app.button(key=section_key("configuration", "Advanced")).click().run()
    assert not app.exception
    app.text_input(key="_rc6_cfg_ref_min_TC").set_value("0.2").run()
    app.button(key=section_key("configuration", "General")).click().run()
    assert app.multiselect(key="_rc6_cfg_cfg_selected_properties").value == ["TC"]
    assert app.number_input(key="_rc6_cfg_cfg_wn_min").value == 650.0
    next(b for b in app.button if b.label == "Validate and save configuration").click().run()
    assert not app.exception
    assert app.session_state["soil_mir_selected_properties"] == ["TC"]
    assert app.session_state["soil_mir_random_seed"] == 100
    assert app.session_state["soil_mir_reference_ranges"]["TC"]["min"] == 0.2
    assert not app.session_state["rc6_configuration_dirty"]


def test_profile_load_updates_inactive_configuration_sections(tmp_path):
    save_profile(tmp_path, "test", {
        "soil_mir_selected_properties": ["TN"],
        "soil_mir_wn_range": (700.0, 3900.0),
        "soil_mir_random_seed": 100,
        "soil_mir_reference_ranges": {"TN": {"min": 0.5, "max": 10.0}},
    })
    app = AppTest.from_file(PAGES / "2_Configuration.py", default_timeout=20)
    app.session_state["soil_mir_properties"] = ["TC", "TN"]
    app.session_state["soil_mir_output_dir"] = str(tmp_path)
    app.session_state["soil_mir_validation_methods"] = ["kfold"]
    app.run()
    app.button(key=section_key("configuration", "Profiles")).click().run()
    next(b for b in app.button if b.label == "Load selected profile").click().run()
    assert not app.exception
    app.button(key=section_key("configuration", "General")).click().run()
    assert app.multiselect(key="_rc6_cfg_cfg_selected_properties").value == ["TN"]
    assert app.number_input(key="_rc6_cfg_cfg_wn_min").value == 700.0
    app.button(key=section_key("configuration", "Validation")).click().run()
    assert app.number_input(key="_rc6_cfg_cfg_random_seed").value == 100
    assert app.multiselect(key="_rc6_cfg_cfg_validation_methods").value == []
    app.button(key=section_key("configuration", "Advanced")).click().run()
    assert app.text_input(key="_rc6_cfg_ref_min_TN").value == "0.5"


def test_standalone_msc_and_second_derivative_are_manual_preprocessing_choices(tmp_path):
    app = AppTest.from_file(PAGES / "2_Configuration.py", default_timeout=20)
    app.session_state["soil_mir_properties"] = ["TC"]
    app.session_state["soil_mir_output_dir"] = str(tmp_path)
    app.run()
    app.multiselect(key="_rc6_cfg_cfg_selected_properties").set_value(["TC"]).run()

    app.button(key=section_key("configuration", "Validation")).click().run()
    validation = app.multiselect(key="_rc6_cfg_cfg_validation_methods")
    assert validation.options == list(VALIDATION_METHOD_LABELS.values())
    assert validation.value == []
    original_validation = list(VALIDATION_METHOD_LABELS)
    validation.set_value(original_validation).run()
    app.button(key=section_key("configuration", "Preprocessing")).click().run()
    preprocessing = app.multiselect(key="_rc6_cfg_cfg_preprocessing_methods")
    assert preprocessing.value == list(LEGACY_PREPROCESSING_NAMES)
    assert "MSC" in preprocessing.options
    assert "2nd Derivative (high-rank grouped CV differences)" in preprocessing.options
    assert not any("first exceeded" in item.value for item in app.caption)

    preprocessing.set_value(["MSC", "2nd Derivative"]).run()
    assert any("first exceeded" in item.value for item in app.caption)
    next(b for b in app.button if b.label == "Validate and save configuration").click().run()
    assert not app.exception
    assert app.session_state["soil_mir_preprocessing_methods"] == ["MSC", "2nd Derivative"]
    assert app.session_state["soil_mir_validation_methods"] == original_validation


def test_run_summary_accessible_without_current_configuration():
    app = AppTest.from_file(PAGES / "3_Run.py", default_timeout=20)
    app.session_state["soil_mir_last_run_outcome"] = {
        "status": "completed", "message": "Finished", "run_dir": "/example/results"
    }
    app.run()
    app.button(key=section_key("run", "Summary")).click().run()
    assert not app.exception
    assert any("Finished" in w.value for w in app.success)


def test_fresh_and_rc4_upgrade_sessions_start_blank(tmp_path, monkeypatch):
    reads = []
    read_preferences = local_paths.load_path_preferences

    def read_last_used():
        reads.append(True)
        return read_preferences(home=tmp_path)

    def data_values(app):
        return [app.text_input(key=f"_rc6_value_soil_mir_{name}_input").value
                for name in ("spectra", "reference", "output")]

    monkeypatch.setattr(local_paths, "load_path_preferences", read_last_used)
    fresh = AppTest.from_file(PAGES / "1_Data.py", default_timeout=20).run()
    assert data_values(fresh) == ["", "", ""]
    fresh.button(key="restore_last_used_paths").click().run()
    assert any("No previously inspected paths" in item.value for item in fresh.info)
    reads.clear()

    spectra = tmp_path / "old spectra"
    spectra.mkdir()
    reference = tmp_path / "moved workbook.xlsx"
    output = tmp_path / "old results"
    output.mkdir()
    saved = local_paths.save_path_preferences(spectra, reference, output, home=tmp_path)
    original = saved.read_bytes()
    for _ in range(2):
        upgrade = AppTest.from_file(PAGES / "1_Data.py", default_timeout=20).run()
        assert not upgrade.exception
        assert data_values(upgrade) == ["", "", ""]
        assert upgrade.text_input(key="_rc6_value_archive_method_path").value == ""
    assert not reads
    upgrade.button(key="restore_last_used_paths").click().run()
    assert data_values(upgrade) == list(map(str, (spectra, reference, output)))
    assert any("Reference workbook" in item.value for item in upgrade.warning)
    upgrade.button(key=section_key("data", "Data Overview")).click().run()
    upgrade.button(key=section_key("data", "Input Data")).click().run()
    assert data_values(upgrade) == list(map(str, (spectra, reference, output)))
    assert len(reads) == 1
    assert saved.read_bytes() == original


def test_other_pages_reuse_project_paths_only_when_requested(tmp_path):
    paths = {
        "5_Predict.py": ("_rc6_predict_path_rc6_predict_root_input",),
        "6_Run_History.py": ("_rc6_value_history_root",),
        "1_Spectral_QC.py": ("_rc6_value_qc_dir", "_rc6_value_qc_output"),
    }
    for page, fields in paths.items():
        app = AppTest.from_file(PAGES / page, default_timeout=20)
        app.session_state["soil_mir_output_dir"] = str(tmp_path)
        app.session_state["soil_mir_reference_excel"] = str(tmp_path / "training.xlsx")
        app.session_state["rc7_data_applied_spectra_dir"] = str(tmp_path)
        app.run()
        assert not app.exception
        assert all(app.text_input(key=field).value == "" for field in fields)
        if page == "5_Predict.py":
            key = "rc6_predict_root_input"
            app.button(key=f"project_results_{key}").click().run()
            assert app.text_input(key=f"_rc6_predict_path_{key}").value == str(tmp_path)
            run, _ = create_run(tmp_path, "calibration", "TC")
            model = run / "model.joblib"
            app.session_state["soil_mir_predict_model_input"] = str(model)
            app.session_state["rc6_predict_model_identity"] = (model_file_identity(model), None)
            app.button(key=section_key("predict", "Input Data")).click().run()
            keys = ("soil_mir_predict_spectra_input", "soil_mir_predict_reference_input")
            assert all(not app.text_input(key=f"_rc6_predict_path_{key}").value for key in keys)
            app.button(key=section_key("predict", "Prediction")).click().run()
            key = "soil_mir_predict_output_input"
            assert app.text_input(key=f"_rc6_predict_path_{key}").value == ""
            app.button(key=f"project_results_{key}").click().run()
            assert app.text_input(key=f"_rc6_predict_path_{key}").value == str(tmp_path)
        elif page == "6_Run_History.py":
            app.button(key="history_use_project_results").click().run()
            assert app.text_input(key="_rc6_value_history_root").value == str(tmp_path)
        else:
            app.button(key="rc7_qc_linked").click().run()
            assert app.session_state["rc7_qc_source_mode"] == "linked"
            assert app.text_input(key="_rc6_value_qc_output").value == ""
        assert not app.exception


def test_clearing_validation_invalidates_preflight_and_pending_resume(tmp_path):
    app = AppTest.from_file(PAGES / "2_Configuration.py", default_timeout=20)
    app.session_state["soil_mir_properties"] = ["TC"]
    app.session_state["soil_mir_selected_properties"] = ["TC"]
    app.session_state["soil_mir_validation_methods"] = ["kfold"]
    app.session_state["soil_mir_output_dir"] = str(tmp_path)
    app.session_state["soil_mir_resume_run_dir"] = str(tmp_path / "run")
    app.session_state["soil_mir_preflight_signature"] = "prior review"
    app.session_state["soil_mir_preflight_passed"] = True
    app.run()
    app.button(key=section_key("configuration", "Validation")).click().run()
    validation = app.multiselect(key="_rc6_cfg_cfg_validation_methods")
    assert validation.value == ["kfold"]
    validation.set_value([]).run()
    assert not app.exception
    assert app.session_state["rc6_configuration_dirty"]
    assert "soil_mir_resume_run_dir" not in app.session_state
    assert "soil_mir_preflight_signature" not in app.session_state
    assert "soil_mir_preflight_passed" not in app.session_state
    save = next(item for item in app.button if item.label == "Validate and save configuration")
    save.click().run()
    assert any("Select at least one validation method" in item.value for item in app.error)
