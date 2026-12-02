from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from soil_mir.ui_state import remember_widget, request_section, reset_remembered, section_navigation
from soil_mir.services.run_alias import alias_info, run_display_label

from soil_mir.methods import (
    validation_method_label,
)

from soil_mir.plotting import (
    measured_vs_predicted_figure,
    residual_distribution_figure,
    residual_figure,
    selected_rank_path,
)
from soil_mir.general_a_settings import GENERAL_A_METHODS, is_general_a_version, method_option_label
from soil_mir.reporting import read_run_manifest
from soil_mir.services.model_catalog import catalog_options, list_model_catalog
from soil_mir.ui_models import use_in_predict
from soil_mir.regions import (
    build_tolerance_comparison,
)
from soil_mir.services.history import (
    load_run_config,
)
from soil_mir.services.local_paths import (
    open_local_folder,
)
from soil_mir.services.refit import (
    refit_saved_run_rank,
)

st.title("Results")
st.caption(
    "Outer validation results and final all-data model selection."
)

section = section_navigation("results")
results = st.session_state.get(
    "soil_mir_results"
)
if not results:
    st.warning(
        "No validation run is available in this session."
    )
    st.stop()

last_run = st.session_state.get(
    "soil_mir_last_run_dir"
)
if last_run:
    try:
        saved_qc = load_run_config(last_run).get("qc_manifest")
        if saved_qc:
            st.caption(f"Frozen spectral QC selection: {saved_qc['manifest_id']}")
    except (OSError, ValueError, KeyError):
        pass
    alias, alias_error = alias_info({"run_dir": last_run})
    st.caption(f"Run: {run_display_label(Path(last_run).name, alias)}")
    if alias_error:
        st.warning(f"Run display name unavailable: {alias_error}")
    st.success(f"Saved locally: {last_run}")

run_key = hashlib.sha256(str(last_run or "session").encode()).hexdigest()[:16]
property_options = list(dict.fromkeys(item["property"] for item in results.values()))
selected_property = remember_widget(
    st, "selectbox", "Soil property", key=f"result_property_{run_key}",
    options=property_options,
)
method_options = list(dict.fromkeys(
    item["method"] for item in results.values() if item["property"] == selected_property
))
selected_method = remember_widget(
    st, "selectbox", "Validation method", key=f"result_method_{run_key}_{selected_property}",
    options=method_options, format_func=validation_method_label,
)
result = next(item for item in results.values()
              if item["property"] == selected_property and item["method"] == selected_method)
method_label = validation_method_label(result["method"])
final_settings = result["final_settings"]
st.caption(f"Selected analysis: {selected_property} / {method_label}")

if section == "Overview":
    selected_result = result
    summary_rows = []
    for result in results.values():
        summary = result["summary"].set_index(
            "Metric"
        )
        final_settings = result[
            "final_settings"
        ]
        summary_rows.append(
            {
                "Property": result["property"],
                "Method": validation_method_label(
                    result["method"]
                ),
                "R²": float(
                    summary.loc["R2", "Value"]
                ),
                "RMSE": float(
                    summary.loc["RMSE", "Value"]
                ),
                "RPIQ": float(
                    summary.loc["RPIQ", "Value"]
                ),
                "Bias": float(
                    summary.loc["Bias", "Value"]
                ),
                "RPD": float(
                    summary["Value"].get("RPD", float("nan"))
                ),
                "MAE": float(
                    summary["Value"].get("MAE", float("nan"))
                ),
                "CCC": float(
                    summary["Value"].get("CCC", float("nan"))
                ),
                "Final preprocessing": (
                    final_settings[
                        "Preprocessing"
                    ]
                ),
                "Final region": (
                    final_settings["Region"]
                ),
                "Final rank": int(
                    final_settings["Rank"]
                ),
                "Validation samples": int(
                    result[
                        "unique_validation_samples"
                    ]
                ),
                "Elapsed (s)": round(
                    float(
                        result["elapsed_seconds"]
                    ),
                    1,
                ),
            }
        )

    st.subheader("Validation comparison")
    st.dataframe(
        pd.DataFrame(summary_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "Validation metrics come from outer predictions. "
        "Final model settings are selected separately on "
        "all eligible data and are not themselves a held-out score."
    )
    result = selected_result
    summary = result["summary"].set_index(
        "Metric"
    )
    a, b, c, d = st.columns(4)
    a.metric(
        "R²",
        f"{summary.loc['R2', 'Value']:.3f}",
    )
    b.metric(
        "RMSE",
        f"{summary.loc['RMSE', 'Value']:.4g}",
    )
    c.metric(
        "RPIQ",
        f"{summary.loc['RPIQ', 'Value']:.3f}",
    )
    d.metric(
        "Bias",
        f"{summary.loc['Bias', 'Value']:.4g}",
    )
    # Older saved runs only contain the original four metrics.
    extra_metrics = (
        ("RPD", ".3f"),
        ("MAE", ".4g"),
        ("CCC", ".3f"),
    )
    for column, (metric, precision) in zip(
        st.columns(3),
        extra_metrics,
    ):
        value = summary["Value"].get(metric, float("nan"))
        column.metric(
            metric,
            f"{value:{precision}}" if pd.notna(value) else "N/A",
        )

    final_settings = result[
        "final_settings"
    ]
    st.write(
        "**Final model:** "
        f"{final_settings['Preprocessing']} | "
        f"{final_settings['Region']} | "
        f"rank {int(final_settings['Rank'])}"
    )
    split_info = result.get(
        "split_info",
        {},
    )
    if "group_stratification_used" in split_info:
        group_setting = (
            "Required"
            if result["method"] == "logo"
            else (
                "Enabled"
                if result.get(
                    "config",
                    {},
                ).get(
                    "use_group_stratification",
                    True,
                )
                else "Disabled"
            )
        )
        outer_used = (
            "Yes"
            if split_info.get(
                "group_stratification_used",
                False,
            )
            else "No"
        )
        inner_used = (
            "Yes"
            if split_info.get(
                "inner_group_stratification_used",
                False,
            )
            else "No"
        )
        st.caption(
            f"Group setting: **{group_setting}** · "
            f"outer Group stratification used: **{outer_used}** · "
            f"inner CV Group stratification used: **{inner_used}**"
        )

elif section == "Model Selection":
    summary = result["summary"].set_index(
        "Metric"
    )
    a, b, c, d = st.columns(4)
    a.metric(
        "R²",
        f"{summary.loc['R2', 'Value']:.3f}",
    )
    b.metric(
        "RMSE",
        f"{summary.loc['RMSE', 'Value']:.4g}",
    )
    c.metric(
        "RPIQ",
        f"{summary.loc['RPIQ', 'Value']:.3f}",
    )
    d.metric(
        "Bias",
        f"{summary.loc['Bias', 'Value']:.4g}",
    )
    # Older saved runs only contain the original four metrics.
    extra_metrics = (
        ("RPD", ".3f"),
        ("MAE", ".4g"),
        ("CCC", ".3f"),
    )
    for column, (metric, precision) in zip(
        st.columns(3),
        extra_metrics,
    ):
        value = summary["Value"].get(metric, float("nan"))
        column.metric(
            metric,
            f"{value:{precision}}" if pd.notna(value) else "N/A",
        )

    final_settings = result[
        "final_settings"
    ]
    st.write(
        "**Final model:** "
        f"{final_settings['Preprocessing']} | "
        f"{final_settings['Region']} | "
        f"rank {int(final_settings['Rank'])}"
    )
    split_info = result.get(
        "split_info",
        {},
    )
    if "group_stratification_used" in split_info:
        group_setting = (
            "Required"
            if result["method"] == "logo"
            else (
                "Enabled"
                if result.get(
                    "config",
                    {},
                ).get(
                    "use_group_stratification",
                    True,
                )
                else "Disabled"
            )
        )
        outer_used = (
            "Yes"
            if split_info.get(
                "group_stratification_used",
                False,
            )
            else "No"
        )
        inner_used = (
            "Yes"
            if split_info.get(
                "inner_group_stratification_used",
                False,
            )
            else "No"
        )
        st.caption(
            f"Group setting: **{group_setting}** · "
            f"outer Group stratification used: **{outer_used}** · "
            f"inner CV Group stratification used: **{inner_used}**"
        )
    if is_general_a_version(result.get("config", {}).get("algorithm_version")):
        model = result.get("final_model") or {}
        settings = result["final_settings"]
        trials = model.get("general_a_trials", result.get("general_a_trials", pd.DataFrame()))
        windows = model.get("window_comparison", result.get("window_comparison", pd.DataFrame()))
        roster = model.get(
            "inner_fold_assignments", result.get("inner_fold_assignments", pd.DataFrame())
        )
        metadata = model or result.get("model_metadata", {})
        step = metadata.get("grid_step_cm1")
        window = metadata.get("selected_sg_window")
        requested_window = metadata.get("selected_requested_sg_window")
        if window and requested_window and requested_window != window:
            st.caption(f"The selected recipe uses {window} points for the "
                       f"global request of {requested_window} points.")
        if metadata.get("smoothing_applicable", True) and step and window and window > 1:
            st.caption(
                f"Final grid spacing {step:.4f} cm⁻¹ · {window} points span "
                f"{(window - 1) * step:.3f} cm⁻¹ on the method grid."
            )
        elif metadata.get("smoothing_applicable") is False:
            st.caption("Smoothing is inapplicable to the selected preprocessing.")
        if "requested_max_rank" in metadata:
            st.caption(f"Requested maximum rank {metadata['requested_max_rank']} · "
                       f"evaluated up to {metadata.get('effective_max_rank', '—')} "
                       "for the selected candidate.")
        cols = st.columns(3)
        for col, (label, field) in zip(
            cols,
            (
                ("Optimization rank", "optimization_rank"),
                ("Validation recommended rank", "recommended_rank"),
                ("Saved rank", "selected_rank"),
            ),
        ):
            col.metric(label, metadata.get(field, settings.get("Rank", "—")))
        scoring = metadata.get("scoring_unit", "spectrum")
        st.caption(
            "App extension · inverse-transformed, soil-level PRESS in original units."
            if scoring == "soil"
            else "General A · method-scale PRESS per validation spectrum."
        )
        if model.get("contains_app_extensions") or metadata.get("contains_app_extensions"):
            st.caption("The General A search included App extension preprocessing.")
        st.subheader("General A candidate sequence")
        st.dataframe(trials, use_container_width=True, hide_index=True)
        if len(windows) > 1:
            st.subheader("Smoothing window comparison")
            st.dataframe(windows, use_container_width=True, hide_index=True)
        with st.expander("Rank curves and calibration roster"):
            st.dataframe(result["final_search"], use_container_width=True, hide_index=True)
            st.dataframe(roster, use_container_width=True, hide_index=True)
        if last_run:
            with st.expander("Refit and save a final model"):
                selection_key = f"saved_refit_{run_key}_{selected_property}_{selected_method}"
                with st.form(f"refit_{run_key}_{selected_property}_{result['method']}"):
                    save_rank = st.number_input(
                        "Rank to save (0 uses the validation recommendation)",
                        min_value=0,
                        max_value=int(metadata.get("requested_max_rank", settings["Rank"])),
                        value=0,
                    )
                    prep = st.selectbox(
                        "Final preprocessing", ["Optimization winner", *GENERAL_A_METHODS],
                        format_func=lambda m: m if m == "Optimization winner"
                        else method_option_label(m),
                    )
                    regions = st.text_area("Final regions (optional, one high low pair per line)")
                    exclusions = st.text_area(
                        "Calibration scans to exclude (optional, one ID per line)"
                    )
                    reason = st.text_input("Adjustment note")
                    submitted = st.form_submit_button("Fit and save final model")
                if submitted:
                    try:
                        pairs = [
                            [float(v) for v in row.split()]
                            for row in regions.splitlines()
                            if row.strip()
                        ]
                        if any(len(row) != 2 for row in pairs):
                            raise ValueError(
                                "Each spectral region needs a high and a low wavenumber."
                            )
                        refit = refit_saved_run_rank(
                            last_run,
                            property_name=selected_property,
                            method=result["method"],
                            saved_rank=int(save_rank) or None,
                            fixed_preprocessing=None if prep == "Optimization winner" else prep,
                            fixed_regions_cm1=pairs or None,
                            excluded_scans=[
                                n.strip() for n in exclusions.splitlines() if n.strip()
                            ],
                            reason=reason,
                        )
                    except (OSError, ValueError, RuntimeError) as exc:
                        st.error(str(exc))
                    else:
                        saved_path = str(Path(refit["artifacts"]["model"]).resolve())
                        reset_remembered(selection_key, saved_path)
                        st.success(f"Saved final refit: {saved_path}")
                run_dir = Path(last_run).resolve()
                try:
                    catalog = list_model_catalog(run_dir.parent, [read_run_manifest(run_dir)])
                except (OSError, ValueError) as exc:
                    st.warning(f"Cannot read saved refits: {exc}")
                    catalog = []
                refits = {item["path"]: item for item in catalog_options(
                    catalog, run_dir.name, selected_property, selected_method
                ) if item["model_role"] == "final_only_refit"}
                if refits:
                    selected = remember_widget(
                        st, "selectbox", "Saved refit for prediction", key=selection_key,
                        options=list(refits), format_func=lambda path: refits[path]["variant"],
                    )
                    item = refits[selected]
                    saved = item["final_model"]
                    st.write(f"{selected_property} · {saved.get('preprocessing', '—')} · "
                             f"saved rank {saved.get('rank', '—')}")
                    st.code(selected)
                    st.caption("Outer-validation metrics belong to the original run.")
                    if st.button("Use this refit in Predict"):
                        use_in_predict(item)
    else:
        table = result.get("tolerance_comparison")
        if table is None:
            table = build_tolerance_comparison(
                result["final_search"],
                float(result.get("config", {}).get("rmsecv_tolerance_pct", 0.0)),
            )
        st.subheader("Historical tolerance comparison")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("Use this run’s settings from Run History to start a new General A calibration.")

elif section == "Diagnostics":
    predictions = result["predictions"][
        [
            "Measured",
            "Predicted",
        ]
    ]
    st.subheader("Measured vs predicted")
    measured_plot = measured_vs_predicted_figure(
        predictions["Measured"],
        predictions["Predicted"],
        title=(f"{result['property']} — {method_label}"),
        predicted_label=("Validation predicted"),
    )
    st.pyplot(
        measured_plot,
        clear_figure=True,
        use_container_width=False,
    )

    residuals = result["predictions"][
        ["Predicted", "Residual"]
    ]
    st.subheader("Residuals")
    residual_plot = residual_figure(
        residuals["Predicted"],
        residuals["Residual"],
        title=(
            f"{result['property']} — "
            f"{method_label} residuals"
        ),
        predicted_label=(
            "Validation predicted"
        ),
    )
    st.pyplot(
        residual_plot,
        clear_figure=True,
        use_container_width=False,
    )

    st.subheader(
        "Residual distribution"
    )
    residual_histogram = (
        residual_distribution_figure(
            residuals["Residual"],
            title=(
                f"{result['property']} — "
                f"{method_label} residual distribution"
            ),
        )
    )
    st.pyplot(
        residual_histogram,
        clear_figure=True,
        use_container_width=False,
    )

    selected_path = selected_rank_path(result["final_search"], final_settings)
    if not selected_path.empty:
        st.subheader("Selected model rank path")
        st.line_chart(
            selected_path,
            x="Rank",
            y="RMSECV",
        )

    folds = result["folds"]
    if (
        "Validation RMSE" in folds.columns
        and folds["Validation RMSE"].notna().any()
    ):
        st.subheader("Outer-split RMSE")
        st.bar_chart(
            folds,
            x="Outer Split",
            y="Validation RMSE",
        )

elif section == "Detailed Results":
    st.subheader(
        "Validation summary"
    )
    st.dataframe(
        result["summary"],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Outer split details"
    )
    st.dataframe(
        result["folds"],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Validation predictions"
    )
    st.dataframe(
        result["predictions"],
        use_container_width=True,
        hide_index=True,
    )

    with st.expander(
        "Final calibration search"
    ):
        st.dataframe(
            result["final_search"],
            use_container_width=True,
            hide_index=True,
        )

elif section == "Export":
    if last_run:
        if st.button(
            "Open results folder",
            key="open_validation_results_folder",
            type="secondary",
        ):
            try:
                open_local_folder(
                    last_run
                )
            except Exception as exc:
                st.error(
                    f"Could not open results folder: {exc}"
                )
        comparison = st.session_state.get(
            "soil_mir_last_comparison"
        )
        if comparison:
            comparison_path = Path(comparison)
            if comparison_path.is_file():
                st.download_button(
                    "Download validation comparison workbook",
                    data=comparison_path.read_bytes(),
                    file_name=comparison_path.name,
                    mime=(
                        "application/vnd.openxmlformats-"
                        "officedocument.spreadsheetml.sheet"
                    ),
                )
    st.subheader(
        "Saved artifacts"
    )
    artifacts = result.get(
        "artifacts",
        {},
    )
    if artifacts:
        st.code(
            artifacts["directory"]
        )
        workbook = Path(
            artifacts["workbook"]
        )
        model = Path(
            artifacts["model"]
        )
        plots_pdf = Path(
            artifacts.get("plots_pdf", "")
        )
        metadata = Path(
            artifacts.get("metadata", "")
        )
        if workbook.is_file():
            st.download_button(
                "Download results workbook",
                data=workbook.read_bytes(),
                file_name=workbook.name,
                mime=(
                    "application/vnd.openxmlformats-"
                    "officedocument.spreadsheetml.sheet"
                ),
                key=(
                    f"workbook_{result['property']}_"
                    f"{result['method']}"
                ),
            )
        if model.is_file():
            st.download_button(
                "Download final model",
                data=model.read_bytes(),
                file_name=model.name,
                mime="application/octet-stream",
                key=(
                    f"model_{result['property']}_"
                    f"{result['method']}"
                ),
            )
        if plots_pdf.is_file():
            st.download_button(
                "Download validation plots PDF",
                data=plots_pdf.read_bytes(),
                file_name=plots_pdf.name,
                mime="application/pdf",
                key=(
                    f"plots_{result['property']}_"
                    f"{result['method']}"
                ),
            )
        if metadata.is_file():
            st.download_button(
                "Download model metadata",
                data=metadata.read_bytes(),
                file_name=metadata.name,
                mime="application/json",
                key=(
                    f"metadata_{result['property']}_"
                    f"{result['method']}"
                ),
            )

        if model.is_file() and st.button("Use original final model in Predict"):
            if last_run:
                use_in_predict({
                    "root": str(Path(last_run).resolve().parent), "run_id": Path(last_run).name,
                    "property": result["property"], "method": result["method"],
                    "path": str(model.resolve()), "model_role": "validated_final_model",
                })
            else:
                reset_remembered("predict_source", "Browse model file")
                st.session_state.rc6_predict_manual_path = str(model.resolve())
                st.session_state.pop("soil_mir_predict_selected_history_model", None)
                st.session_state.pop("rc6_predict_incoming", None)
                request_section("predict", "Model")
                st.switch_page("pages/5_Predict.py")
