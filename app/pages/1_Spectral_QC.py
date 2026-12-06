from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import hashlib
import io
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from soil_mir.ui_navigation import tile_button
from soil_mir.ui_qc_source import (
    applied_directory, canonical_directory, choose_source, completed_batch,
    default_qc_output, effective_directory, guard_source, invalidate_source, source_mode,
)
from soil_mir.ui_state import (
    browse_button, remember_widget, request_section, reset_remembered, section_navigation,
)

from soil_mir.io.spectra import csv_identities
from soil_mir.qc import match_filename, plan_completeness
from soil_mir.qc import COMPARISON_METHODS, DECISION_STRATEGIES, Criteria, REGIONS, group_issues
from soil_mir.preprocessing import NO_SG_METHODS, PREPROCESSING_NAMES
from soil_mir.services.local_paths import choose_local_path, open_local_folder
from soil_mir.services.spectral_qc import (
    cross_instrument_spectra, evaluate_batch, file_inventory, instrument_mean_difference,
    prepare_batch, preview_spectra, recommended_reviews, report_bytes,
)

from soil_mir.services.metric_guide import (
    BAND_COLORS, BAND_COLUMN, RATIO_COLUMN, column_help, guide_markdown,
)
from soil_mir.services.qc_manifest import (
    DECISION_ORDER, apply_review_edits, batch_instruments, build_manifest,
    decision_export_rows, detect_expected, export_decision_spectra, read_mapping,
    resolve_expected, resolve_groups, review_history_push, review_history_undo,
    review_matches_criteria, review_matches_inputs, review_selection, save_manifest,
    saved_score_method, validate_manifest,
)

SCORE_COLUMNS = (
    "USDA score (%)", "USDA min score (%)", "USDA-style min similarity (%)",
)
DISPLAY_METHODS = ["Raw Spectra"] + [m for m in PREPROCESSING_NAMES if m != "Raw Spectra"]


def score_format(frame):
    config = {name: st.column_config.NumberColumn(name, format="%.2f")
              for name in SCORE_COLUMNS if name in frame}
    if "Min similarity (%)" in frame:
        config["Min similarity (%)"] = st.column_config.NumberColumn("Min all-pairwise Pearson (%)")
    return config


def display_scores(frame):
    st.dataframe(frame, hide_index=True, column_config=score_format(frame))


def sample_scores(tables, sample):
    rows = tables["USDA Scan Scores"]
    rows = rows.loc[rows["Sample ID"] == sample]
    if rows.empty:
        return
    reference = rows.iloc[0]
    st.write("**Reference**", reference["Reference file"] or "Unavailable")
    usable = rows.dropna(subset=["Used minimum", "Used maximum"])
    if not usable.empty:
        span = usable.iloc[0]
        st.caption(f"{span['Points']} retained reference points · "
                   f"{span['Used minimum']:.4f}–{span['Used maximum']:.4f} cm⁻¹")
    columns = ["File Name", "Replicate ID", "USDA score (%)", "Score status", "Self comparison",
               "Required comparison", "Advanced status", "Reason", "Advanced reason"]
    if reference["Reference mode"] == "Sample average":
        st.caption(f"Weighting · {reference['Weighting']}")
        columns[4:4] = ["Weight", "Weight source"]
    if not rows["Advanced status"].eq("Not enabled").all():
        columns.extend(["Advanced NRMSE (%)", "Advanced regional RMSE (AU)"])
    display_scores(rows[columns])


def set_review_state(updated, notice, *, history=None):
    """Commit a shared review transaction and invalidate stale frozen selections."""
    state = st.session_state
    if updated == state.qc_reviews:
        return False
    if history is None:
        history = review_history_push(
            state.qc_reviews, updated, state.get("qc_review_history", [])
        )
    state.qc_review_history = history
    state.qc_reviews = updated
    if state.pop("qc_frozen", None):
        notice += " Previous frozen selection is no longer current; freeze again if needed."
    state.qc_review_revision = state.get("qc_review_revision", 0) + 1
    state.qc_review_notice = notice
    return True


def save_review_edits(edits, file_table):
    try:
        updated = apply_review_edits(file_table, st.session_state.qc_reviews, edits)
    except ValueError as exc:
        st.error(str(exc))
        return
    if set_review_state(updated, "Review decisions saved and synchronized."):
        st.rerun()
    else:
        st.info("No review changes to save.")


def review_editor(frame, key, file_table):
    """All tables edit the same saved decisions; submit before switching views."""
    if frame.empty:
        st.dataframe(frame, hide_index=True)
        return
    frame = frame.copy().reset_index(drop=True)
    if "Manual reason" not in frame:
        reasons = file_table.set_index("File Name")["Manual reason"]
        frame["Manual reason"] = frame["File Name"].map(reasons).fillna("")
    revision = st.session_state.get("qc_review_revision", 0)
    identity = hashlib.sha256(
        json.dumps(frame["File Name"].tolist(), ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    with st.form(f"qc_editor_{key}_{revision}_{identity}"):
        edited = st.data_editor(
            frame, hide_index=True, num_rows="fixed",
            disabled=[c for c in frame.columns if c not in ("Manual decision", "Manual reason")],
            column_config={
                **score_format(frame),
                "Manual decision": st.column_config.SelectboxColumn(
                    "Manual decision", options=list(DECISION_ORDER), required=True
                ),
                "Manual reason": st.column_config.TextColumn("Reason (optional)"),
            },
            key=f"qc_table_{key}_{revision}_{identity}",
        )
        if st.form_submit_button("Save table decisions"):
            save_review_edits(edited.to_dict("records"), file_table)


def metric_guide(cross=False):
    with st.expander("How to read these metrics"):
        st.markdown(guide_markdown(criteria, cross=cross))


def metric_table(frame, colour=False):
    """Metric tables with header help; optional ratio-band colouring."""
    config = {column: st.column_config.Column(help=text) for column in frame.columns
              if (text := column_help(column))}
    shown = frame
    if colour and BAND_COLUMN in frame:
        def paint(row):
            fill = BAND_COLORS.get(row[BAND_COLUMN])
            return [f"background-color: {fill}" if fill and name in (RATIO_COLUMN, BAND_COLUMN)
                    else "" for name in row.index]
        shown = frame.style.apply(paint, axis=1)
    st.dataframe(shown, hide_index=True, column_config=config)


INSTRUMENT_COLORS = {"Bruker": "tab:blue", "PerkinElmer": "tab:orange"}
LINE_STYLES = ("-", "--", ":", "-.")


def display_controls(container, prefix: str, disabled: bool = False) -> tuple[str, int, int]:
    method = remember_widget(
        container, "selectbox", "Display preprocessing", key=f"{prefix}_method",
        options=DISPLAY_METHODS, disabled=disabled,
    )
    window, poly = 11, 2
    if method not in NO_SG_METHODS:
        window_column, poly_column = st.columns(2)
        window = remember_widget(window_column, "number_input", "SG window (points)",
                                 key=f"{prefix}_window", min_value=3, value=11, step=2)
        poly = remember_widget(poly_column, "number_input", "SG polynomial order",
                               key=f"{prefix}_poly", min_value=1, value=2)
    return method, window, poly


def display_unit(method: str) -> str:
    if "SNV" in method:
        return "Normalized signal"
    if "Deriv" in method:
        return "Second derivative (per point²)" if "2nd" in method else "Derivative (per point)"
    return "Absorbance (AU)"


def show_cross_instrument_plots(data):
    """Overlay both instruments' scans of one sample and their mean difference."""
    samples = sorted(data.cross_instrument)
    a, b = st.columns(2)
    sample = remember_widget(a, "selectbox", "Sample scanned on both instruments",
                             key="qc_cross_sample", options=samples)
    method, window, poly = display_controls(b, "qc_cross")
    try:
        axis, spectra, instruments = cross_instrument_spectra(data, sample, method, window, poly)
        difference = instrument_mean_difference(spectra, instruments)
    except ValueError as exc:
        st.warning(f"Cannot plot {sample}: {exc}")
        return
    unit = display_unit(method)
    fig, ax = plt.subplots()
    counts = {}
    for name, values in spectra.items():
        kind = instruments[name]
        style = LINE_STYLES[counts.get(kind, 0) % len(LINE_STYLES)]
        counts[kind] = counts.get(kind, 0) + 1
        ax.plot(axis, values, color=INSTRUMENT_COLORS[kind], linestyle=style, linewidth=1,
                label=f"{kind}: {name}")
    ax.set_title(f"{sample} — Bruker and PerkinElmer scans ({method})")
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel(unit)
    ax.invert_xaxis()
    ax.legend(fontsize="small")
    st.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(axis, difference, color="black", linewidth=1)
    ax.axhline(0, color="grey", linewidth=.8, linestyle="--")
    ax.set_title(f"{sample} — Bruker mean minus PerkinElmer mean ({method})")
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel(f"Difference: {unit}")
    ax.invert_xaxis()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        f"Both plots use the wavenumber range the two instruments share "
        f"({axis.min():.0f}–{axis.max():.0f} cm⁻¹). The QC report lists the mean "
        "difference by region for every sample in the sheet Cross-instrument mean diff. "
        "Preprocessing changes the display only. The tables use raw absorbance. "
        "MSC uses the mean of all scans shown."
    )


st.title("Spectral QC")
st.caption("Standalone OPUS, CSV and PerkinElmer .sp replicate consistency checks. "
           "No reference values required.")
st.info(
    "Use one measurement batch per folder. A consistency pass is not proof of chemical "
    "accuracy or correct sample identity. Original spectra are never changed."
)

section = section_navigation("qc")
if section == "Setup":
    # An invalid draft must not leave a previously valid setup masquerading as current.
    st.session_state.pop("rc6_qc_setup", None)

    state = st.session_state
    st.subheader("Spectral data source")
    a, b = st.columns(2)
    mode = source_mode(state)
    tile_button(a, "Use current project spectra", "link", key="rc7_qc_linked",
                selected=mode == "linked", on_click=choose_source, args=(state, "linked"))
    tile_button(b, "Independent", "folder_open", key="rc7_qc_independent",
                selected=mode == "independent", on_click=choose_source, args=(state, "independent"))
    if mode == "linked":
        directory = applied_directory(state)
        st.text_input("Spectra source folder (linked)", value=directory, disabled=True)
        st.caption("QC uses the spectra folder applied in Modeling Data.")
        if not directory or not Path(directory).is_dir():
            invalidate_source(state, "The linked Modeling Data directory is unavailable.")
            st.warning(
                "Inspect the directory again in Modeling Data or choose an independent folder."
            )
            st.stop()
    else:
        if not applied_directory(state):
            st.caption(
                "Use Independent to check an OPUS, CSV or PerkinElmer .sp folder. "
                "Apply inputs in Modeling Data to link its spectra source folder."
            )
        a, b = st.columns([5, 1], vertical_alignment="bottom")
        if b.button("Browse", key="qc_browse"):
            try:
                chosen = choose_local_path("directory", prompt="Choose the spectra source folder")
                if chosen:
                    reset_remembered("qc_dir", str(chosen))
                    state.rc7_qc_source_mode = "independent"
            except RuntimeError as exc:
                st.warning(str(exc))
        directory = remember_widget(a, "text_input",
                                    "Spectra source folder (OPUS / CSV / PerkinElmer .sp)",
                                    key="qc_dir")
        if directory.strip():
            state.rc7_qc_source_mode = "independent"
        st.caption("CSV spectra need a wavenumber column in cm⁻¹ and an absorbance column. "
                   "Long tables also need a scan ID column (e.g. spectrum_id).")
    stale = guard_source(state, directory)
    if stale:
        st.warning(f"{stale} Run QC again before reviewing, exporting or freezing.")
    text_col, browse_col, reset_col = st.columns([5, 1, 1.4], vertical_alignment="bottom")
    selected = browse_button(browse_col, key="qc_browse_output", kind="directory",
                             prompt="Choose the QC output directory")
    if selected is not None:
        reset_remembered("qc_output", str(selected))
    suggested = default_qc_output(directory.strip())
    if reset_col.button("Use suggested folder", key="qc_default_output",
                        disabled=not suggested, help=suggested or None):
        reset_remembered("qc_output", suggested)
    output = remember_widget(
        text_col, "text_input", "QC output directory", key="qc_output",
        help="Choose where to save QC reports and calibration manifests.",
    ).strip()
    batch_label = remember_widget(st, "text_input", "Lab / instrument / batch label (optional)",
                                  key="qc_batch_label")
    mapping = None
    with st.expander("Optional identity mapping (CSV / Excel)"):
        epoch = st.session_state.get("qc_mapping_epoch", 0)
        upload = st.file_uploader("Identity mapping table", type=["csv", "xlsx"],
                                  key=f"qc_mapping_upload_{epoch}")
        if upload is not None:
            st.session_state.rc6_qc_mapping = (upload.name, upload.getvalue())
        saved_mapping = st.session_state.get("rc6_qc_mapping")
        if saved_mapping is not None:
            st.caption(f"Selected mapping: {saved_mapping[0]}")
            if st.button("Remove identity mapping"):
                st.session_state.pop("rc6_qc_mapping", None)
                st.session_state.qc_mapping_epoch = st.session_state.get("qc_mapping_epoch", 0) + 1
                st.rerun()
            try:
                excel = saved_mapping[0].lower().endswith(".xlsx")
                sheet = 0
                if excel:
                    with pd.ExcelFile(io.BytesIO(saved_mapping[1])) as book:
                        sheet = remember_widget(st, "selectbox", "Mapping worksheet",
                                                key="qc_mapping_sheet", options=book.sheet_names)
                mapping = read_mapping(io.BytesIO(saved_mapping[1]), excel=excel, sheet_name=sheet)
            except Exception as exc:
                st.error(f"Invalid mapping: {exc}")
                st.stop()
    a, b = st.columns(2)
    pattern = remember_widget(a, "selectbox", "Filename pattern", key="qc_pattern",
                              options=["Auto", "Sample_Replicate", "Custom"])
    count_mode = remember_widget(b, "selectbox", "Replicate plan", key="qc_count_mode",
                                 options=["Batch default with sample exceptions",
                                          "Planned count unknown"])
    if pattern == "Custom":
        if ("rc6_value_qc_custom_pattern" in state and "rc6_value_qc_custom_syntax" not in state):
            reset_remembered("qc_custom_syntax", "Advanced regular expression")
        syntax = remember_widget(st, "radio", "Custom rule", key="qc_custom_syntax",
                                 options=["Field template", "Advanced regular expression"])
        if syntax == "Field template":
            pattern = remember_widget(
                st, "text_input", "Filename template", key="qc_filename_template",
                value="{sample}-{well}-{rep}",
                help="Examples: {sample}-{well}-{rep} or {sample}XS{rep}. "
                     "Numeric OPUS, .csv and .sp extensions are ignored.",
            )
        else:
            pattern = remember_widget(
                st, "text_input", "Regular expression with sample and replicate named groups",
                key="qc_custom_pattern", value=r"(?P<sample>.+)_(?P<replicate>[0-9]+)\.[0-9]+",
            )
    range_mode = remember_widget(
        st, "radio", "Pearson and diagnostic spectral range", key="qc_range_mode",
        options=["auto", "manual"],
        format_func=lambda mode: (
            "Automatic — use the common measured range"
            if mode == "auto" else "Manual — require complete measured coverage"
        ),
    )
    if range_mode == "manual":
        a, b = st.columns(2)
        lower = remember_widget(a, "number_input", "Diagnostic minimum (cm⁻¹)",
                                key="qc_lower", value=600., format="%.4f")
        upper = remember_widget(b, "number_input", "Diagnostic maximum (cm⁻¹)",
                                key="qc_upper", value=4000., format="%.4f")
    else:
        lower, upper = None, None
        st.caption(
            "Uses OPUS absorbance metadata, the PerkinElmer .sp wavenumber range or the measured "
            "CSV wavenumber column. "
            "Uses the common measured interval across readable, matched scans, without nominal "
            "bounds or extrapolation for pairwise Pearson and regional diagnostics."
        )
    exclude_co2 = remember_widget(st, "checkbox",
                                  "Exclude 2300–2400 cm⁻¹ from global pairwise diagnostics",
                                  key="qc_exclude_co2")
    st.caption("USDA Quick Compare uses its own fixed spectral bands and each sample’s "
               "native reference grid.")
    with st.expander("Advanced regional diagnostics"):
        st.caption(
            "Regional RMSE identifies where spectra disagree. Enable Advanced to apply additional "
            "diagnostic limits."
        )
        region_input = remember_widget(
            st, "text_input", "Diagnostic regions (lower-upper, comma separated)",
            key="qc_region_input",
            value=", ".join(f"{a}-{b}" for a, b in REGIONS),
        )
    try:
        regions = tuple(tuple(map(float, token.strip().split("-")))
                        for token in region_input.split(",") if token.strip())
        if any(len(region) != 2 or region[0] >= region[1] for region in regions):
            raise ValueError("Use increasing lower-upper bounds.")
    except ValueError as exc:
        st.error(f"Invalid diagnostic regions: {exc}")
        st.stop()

    if st.button("Reset acceptance defaults"):
        for key, value in {
            "qc_mode": "USDA-inspired", "qc_similarity": 99.6,
            "qc_nrmse_pass": 2., "qc_nrmse_fail": 5.,
            "qc_strategy": "Routine QC", "qc_method": "USDA-style",
            "qc_reference_mode": "Replicate 1",
        }.items():
            reset_remembered(key, value)
        for key in list(st.session_state):
            if key.startswith(("rc6_value_qc_reg_", "_rc6_value_qc_reg_")):
                del st.session_state[key]
    strategy = remember_widget(st, "selectbox", "Decision strategy", key="qc_strategy",
                               options=DECISION_STRATEGIES)
    if strategy == "Routine QC":
        comparison_method = remember_widget(
            st, "radio", "Active comparison method", options=COMPARISON_METHODS,
            key="qc_method", horizontal=True
        )
    else:
        comparison_method = "All-pairwise"
        st.caption("Spectral screening uses all-pairwise comparisons.")
    quick_active = comparison_method == "USDA-style"
    reference_mode = st.session_state.get("rc6_value_qc_reference_mode", "Replicate 1")
    if quick_active:
        reference_mode = remember_widget(
            st, "radio", "Reference spectrum", key="qc_reference_mode",
            options=["Replicate 1", "Sample average"], horizontal=True,
        )
        if reference_mode == "Replicate 1":
            st.caption("Each scan is scored against the unique replicate 1. Its self-score is "
                       "shown separately and excluded from the required comparisons.")
        else:
            st.caption("Each scan is scored against the sample average on the shared measured "
                       "range. The average uses measured scan counts (ASS), with weight 1 for "
                       "missing counts. Results list each member and its weight.")
        st.caption("Quick Compare uses 600–4000 cm⁻¹, excludes 660–680 and 2275–2400 cm⁻¹, "
                   "and extends each retained band by one native reference point on either side.")
    else:
        st.caption(f"USDA scores in Diagnostics use {reference_mode} as reference.")
    mode = remember_widget(
        st, "radio", "Acceptance criteria", options=["USDA-inspired", "Advanced"], key="qc_mode",
        format_func=lambda value: "Similarity only" if value == "USDA-inspired" else value,
        horizontal=True,
    )
    similarity = remember_widget(
        st, "number_input", "Similarity threshold (%)",
        min_value=0., max_value=99.9999, value=99.6, step=.1, format="%.4f", key="qc_similarity",
    )
    st.caption(
        "Quick Compare passes at or above the threshold (≥). All-pairwise Pearson passes "
        "strictly above it (>). Decisions use unrounded values. Displayed Quick Compare "
        "scores have two decimals, so a displayed score of 99.60 can fall below 99.6%."
    )
    nrmse_pass, nrmse_fail = 2., 5.
    regional_limits = {}
    if mode == "Advanced":
        a, b = st.columns(2)
        nrmse_pass = remember_widget(a, "number_input", "NRMSE pass limit (%)",
                                     value=2., key="qc_nrmse_pass")
        nrmse_fail = remember_widget(b, "number_input", "NRMSE fail limit (%)",
                                     value=5., key="qc_nrmse_fail")
        st.caption("Advanced limits add a separate diagnostic decision. The pure similarity "
                   "result remains visible alongside the active decision.")
        with st.expander("Optional validated regional RMSE thresholds"):
            for low, high in regions:
                region_key = f"{low}_{high}"
                if remember_widget(st, "checkbox", f"Enforce {low:g}–{high:g} cm⁻¹",
                                   key=f"qc_reg_on_{region_key}"):
                    a, b = st.columns(2)
                    p = remember_widget(a, "number_input", "Pass limit (AU)", value=.01,
                                        key=f"qc_reg_p_{region_key}")
                    f = remember_widget(b, "number_input", "Fail limit (AU)", value=.03,
                                        key=f"qc_reg_f_{region_key}")
                    regional_limits[(low, high)] = (p, f)
    try:
        criteria = Criteria(
            similarity, mode == "Advanced", nrmse_pass, nrmse_fail, regional_limits,
            strategy, comparison_method, reference_mode=reference_mode,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if not directory.strip():
        st.info("Choose an OPUS, CSV or PerkinElmer .sp folder to preview sample grouping.")
        st.stop()
    try:
        directory = str(Path(directory).expanduser().resolve())
        inventory = file_inventory(directory)
        names = [row[0] for row in inventory]
        embedded = csv_identities(directory, names)
        labs = sorted({embedded.get(name, {}).get("laboratory", "") for name in names})
        laboratory = None
        if len(labs) > 1:
            laboratory = remember_widget(
                st, "selectbox", "Source laboratory", key="qc_source_lab",
                options=labs, format_func=lambda lab: lab or "Unlabelled scans",
                help="Each QC run compares scans from one laboratory.",
            )
            inventory = file_inventory(directory, laboratory)
            names = [row[0] for row in inventory]
            embedded = {name: embedded[name] for name in names if name in embedded}
        groups, unmatched, detected = resolve_groups(names, pattern, mapping, embedded=embedded)
        scope = hashlib.sha256(repr((directory, inventory, pattern, mapping)).encode()).hexdigest()
        expected, instrument_expected = None, None
        if count_mode != "Planned count unknown":
            guesses = detect_expected(groups)
            new_scope = state.get("qc_expected_scope") != scope
            chosen_targets = {}
            for instrument, guess in sorted(guesses.items(), key=lambda item: item[0] or ""):
                key = f"qc_expected_{instrument.lower()}" if instrument else "qc_expected"
                label = "Expected replicates per sample"
                if instrument:
                    label += f" — {instrument}"
                if new_scope:
                    reset_remembered(key, guess.count)
                target = remember_widget(
                    st, "number_input", label, key=key, min_value=2, step=1,
                )
                chosen_targets[instrument] = target
                if guess.consistent:
                    samples = f"{instrument} samples" if instrument else "samples"
                    st.caption(f"Most {samples} have {guess.count} scans.")
                else:
                    st.caption(f"Suggested target from this folder is {guess.count} scans.")
                    counts = "; ".join(
                        f"{count} {'scan' if count == 1 else 'scans'}: "
                        f"{frequency} {'sample' if frequency == 1 else 'samples'}"
                        for count, frequency in sorted(guess.counts.items())
                    )
                    samples = f"{instrument} samples" if instrument else "Samples"
                    observations = ("have different numbers of scans" if len(guess.counts) > 1
                                    else "have fewer than two scans each")
                    st.info(
                        f"{samples} {observations} ({counts}). The target is set to {target}. "
                        "If this batch was planned with different numbers of scans per sample, "
                        "set Replicate plan to Planned count unknown."
                    )
            state.qc_expected_scope = scope
            if None in chosen_targets:
                expected = chosen_targets[None]
            elif chosen_targets:
                instrument_expected = chosen_targets
        if state.get("qc_override_scope") != scope:
            state.qc_override_scope = scope
            state.qc_sample_overrides = {}
        overrides = state.qc_sample_overrides
        defaults = resolve_expected(
            groups, expected, mapping, instrument_expected=instrument_expected,
        )
        with st.expander("Edit expected replicates by sample"):
            st.caption("Blank override uses the mapping or the applicable replicate target. "
                       "The identity table can also include an Expected replicates column.")
            if groups:
                rows = [{"Sample ID": sample, "Default": defaults[sample],
                         "Override": overrides.get(sample)} for sample in sorted(groups)]
                editor_key = f"qc_overrides_{scope}_{state.get('qc_override_revision', 0)}"
                with st.form("qc_sample_plans"):
                    edits = st.data_editor(pd.DataFrame(rows).astype({"Override": "Int64"}),
                                           key=editor_key, hide_index=True,
                                           disabled=["Sample ID", "Default"],
                                           column_config={"Override": st.column_config.NumberColumn(
                                               min_value=2, step=1, format="%d")})
                    if st.form_submit_button("Apply sample targets"):
                        updated = {row["Sample ID"]: int(row["Override"])
                                   for row in edits.to_dict("records") if pd.notna(row["Override"])}
                        resolve_expected(groups, expected, mapping, updated, instrument_expected)
                        state.qc_sample_overrides = updated
                        state.qc_override_revision = state.get("qc_override_revision", 0) + 1
                        st.rerun()
        targets = resolve_expected(groups, expected, mapping, overrides, instrument_expected)
        preview, details = [], []
        for sample, scans in groups.items():
            target = targets[sample]
            issues = group_issues(scans, target)
            preview.append({
                "Sample ID": sample, "Scans found": len(scans), "Expected": target,
                "Plan completeness": plan_completeness(scans, target),
                **{key: str(value) for key, value in issues.items()},
            })
            for scan in scans:
                details.append({"File / scan ID": scan.filename, "Sample ID": sample,
                                "Replicate": scan.replicate or None, "Well": scan.well,
                                "Rule": scan.rule or "Explicit mapping"})
    except (OSError, ValueError) as exc:
        invalidate_source(st.session_state, "The spectral source is unavailable.")
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Unable to preview naming pattern: {exc}")
        st.stop()
    st.subheader("Grouping preview")
    st.write(f"Detected rule: {detected} | {len(names)} scans | {len(groups)} identified samples")
    st.dataframe(pd.DataFrame(preview), hide_index=True)
    if details:
        with st.expander("Scan identities and matched rules"):
            st.dataframe(pd.DataFrame(details), hide_index=True)
    if unmatched:
        st.warning(f"{len(unmatched)} unmatched files; these will not be treated as passing.")
        with st.expander("Unmatched files"):
            reasons = (["Absent from mapping"] * len(unmatched) if mapping is not None
                       else [match_filename(n, pattern)[1] for n in unmatched])
            st.dataframe(pd.DataFrame({"File / scan ID": unmatched, "Reason": reasons}),
                         hide_index=True)
    previous_config = st.session_state.get("qc_config")
    if previous_config and previous_config[1] != inventory:
        invalidate_source(st.session_state, "Input files have changed.")
    config = (directory, inventory, pattern, batch_label, expected, lower, upper,
              exclude_co2, regions, mapping, range_mode, overrides, laboratory,
              criteria.usda_algorithm, instrument_expected)
    st.session_state.rc6_qc_setup = (config, criteria, output)
    if st.button("Run QC", type="primary", disabled=not groups):
        progress = st.progress(0., text="Reading spectra")
        try:
            data = prepare_batch(
                directory, pattern=pattern, batch_label=batch_label, expected=expected,
                lower=lower, upper=upper, exclude_co2=exclude_co2, regions=regions,
                cache_root=Path.home() / ".soil_mir_app" / "qc_cache",
                progress=lambda fraction, message: progress.progress(fraction, text=message),
                mapping=mapping, range_mode=range_mode, expected_overrides=overrides,
                laboratory=laboratory, instrument_expected=instrument_expected,
            )
            if data.inventory != inventory or file_inventory(directory, laboratory) != inventory:
                raise ValueError("Input files changed during QC. Run QC again.")
            completed_batch(st.session_state)
            st.session_state.qc_data = data
            st.session_state.qc_config = config
            st.session_state.qc_reviews = {}
            st.session_state.qc_review_history = []
            st.session_state.qc_review_revision = st.session_state.get("qc_review_revision", 0) + 1
            st.session_state.pop("qc_frozen", None)
            reset_remembered("qc_calibration_instrument", None)
            st.session_state.qc_review_criteria = criteria
            progress.progress(1., text="QC complete")
            request_section("qc", "Overview")
            st.rerun()
        except Exception as exc:
            invalidate_source(st.session_state, "QC did not complete successfully.")
            st.session_state.pop("qc_data", None)
            st.error(f"QC failed: {exc}")

else:
    state = st.session_state
    current_directory = effective_directory(state)
    stale = guard_source(state, current_directory)
    if source_mode(state) == "linked" and (
            not current_directory or not Path(current_directory).is_dir()):
        invalidate_source(state, "The linked Modeling Data directory is unavailable.")
        stale = "The linked Modeling Data directory is unavailable."
    if stale:
        st.warning(f"{stale} Previous QC results are not current. Run QC again in Setup.")
        previous = state.get("qc_config")
        if previous:
            st.caption(f"Previous source: {previous[0]}")
        st.caption(f"Current source: {current_directory or 'Not selected'}")
        if st.button("Go to Setup"):
            request_section("qc", "Setup")
            st.rerun()
        st.stop()
    context = st.session_state.get("rc6_qc_setup")
    if context is None:
        st.info("Complete Setup and run QC first.")
        st.stop()
    config, criteria, output = context
    directory, inventory, _, batch_label, *_ = config
    try:
        if canonical_directory(directory) != canonical_directory(current_directory):
            invalidate_source(state, "The spectral source changed.")
            st.warning("The spectral source changed. Return to Setup and run QC again.")
            st.stop()
        if file_inventory(directory, config[12] if len(config) > 12 else None) != inventory:
            invalidate_source(state, "Input files have changed.")
            st.warning("Input files have changed. Return to Setup and run QC again.")
            st.stop()
    except (OSError, ValueError) as exc:
        invalidate_source(state, "The spectral source is unavailable.")
        st.error(str(exc))
        st.stop()
if len(config) < 14 or config[13] != criteria.usda_algorithm:
    st.session_state.pop("qc_frozen", None)
    st.warning("This session contains scores from the earlier Pearson method. Open Setup and "
               "run QC to score the original spectra with Quick Compare.")
    if section != "Setup" and st.button("Go to Setup"):
        request_section("qc", "Setup")
        st.rerun()
    st.stop()
strategy = criteria.decision_strategy
comparison_method = criteria.comparison_method
if "qc_data" not in st.session_state:
    if section != "Setup":
        st.info("Run QC in Setup to populate this section.")
    st.stop()
if st.session_state.get("rc7_qc_stale_reason") or st.session_state.get("qc_config") != config:
    st.session_state.pop("qc_frozen", None)
    st.warning("Inputs or files have changed. Run QC again to refresh metrics.")
    st.stop()
data = st.session_state.qc_data
if st.session_state.get("qc_review_criteria") != criteria:
    # Archive review decisions rather than silently applying them under a new rule.
    archive = st.session_state.setdefault("qc_review_archive", [])
    if st.session_state.qc_reviews:
        archive.append((st.session_state.qc_review_criteria, st.session_state.qc_reviews.copy()))
    st.session_state.qc_reviews = {}
    st.session_state.qc_review_history = []
    st.session_state.qc_review_revision = st.session_state.get("qc_review_revision", 0) + 1
    st.session_state.pop("qc_frozen", None)
    st.session_state.qc_review_criteria = criteria
    st.session_state.qc_review_notice = (
        "The scoring method, reference spectrum or acceptance criteria changed. "
        "Review the new results before applying decisions again."
    )
    st.info(st.session_state.qc_review_notice)

cache_key = (st.session_state.get("qc_review_revision", 0),
             criteria.usda_algorithm, criteria.reference_mode)
if st.session_state.get("rc6_qc_table_revision") != cache_key or (
    "rc6_qc_tables" not in st.session_state
):
    try:
        refreshed = evaluate_batch(data, criteria, st.session_state.qc_reviews)
    except (ValueError, OSError) as exc:
        invalidate_source(st.session_state, str(exc))
        st.session_state.pop("rc6_qc_tables", None)
        st.session_state.pop("rc6_qc_table_revision", None)
        st.error(f"QC could not evaluate the current inputs. {exc} Run QC again in Setup.")
        if section != "Setup" and st.button("Go to Setup"):
            request_section("qc", "Setup")
            st.rerun()
        st.stop()
    st.session_state.rc6_qc_tables = refreshed
    st.session_state.rc6_qc_table_revision = cache_key
tables = st.session_state.rc6_qc_tables

if section == "Setup":
    st.success("QC results are current. Open Overview or another section.")
    st.stop()
if not output and section == "Calibration":
    st.warning("Choose a QC output directory in Setup.")
    st.stop()
if data.instrument_expected:
    plan_label = "Targets " + " · ".join(
        f"{instrument} {count}" for instrument, count in sorted(data.instrument_expected.items())
    )
else:
    plan_label = (f"Batch target {data.expected}" if data.expected is not None
                  else "Planned count unknown")
if data.expected_overrides:
    plan_label += f" · {len(data.expected_overrides)} sample-specific targets"
source_name = batch_label or data.laboratory or Path(directory).name
active_method = (f"USDA Quick Compare · {criteria.reference_mode}"
                 if comparison_method == "USDA-style" else "All-pairwise Pearson")
operator = "≥" if comparison_method == "USDA-style" else ">"
st.caption(f"{source_name} · {strategy} · {active_method} · {operator} {criteria.similarity:g}% "
           f"· {plan_label}")
if st.session_state.get("qc_review_notice"):
    st.success(st.session_state.pop("qc_review_notice"))
summary = tables["Sample QC"]
comparison = tables["Method Comparison"]
timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

if section == "Overview":
    overview = tables["Overview"].set_index("Metric")["Value"]
    st.subheader(f"QC summary — {strategy} / {active_method}")
    keys = ["Consistent", "Inconsistent", "Incomplete"] if strategy == "Routine QC" else [
        "Pass", "Review", "Fail", "Incomplete",
    ]
    for col, key in zip(st.columns(len(keys)), keys):
        col.metric(key, int(overview[key]))
    st.caption(
        f"Identified samples: {int(overview['Identified samples'])}; "
        f"evaluable samples: {int(overview['Evaluable samples'])}; "
        f"unmatched files: {int(overview['Unmatched files'])}; "
        f"read errors: {int(overview['Read errors'])}; "
        f"input validation errors: {int(overview['Input validation errors'])}."
    )
    if data.effective_lower is not None:
        st.write(
            f"**Shared pairwise diagnostic range:** {data.effective_lower:.4f}–"
            f"{data.effective_upper:.4f} cm⁻¹ (no extrapolation)."
        )
        if data.range_mode == "auto" and data.native_range_count > 1:
            st.warning(
                f"{data.native_range_count} distinct native ranges found; the full envelope is "
                f"{data.native_envelope_lower:.4f}–{data.native_envelope_upper:.4f} cm⁻¹. "
                "The common interval is used for pairwise diagnostics. See the sample inspector "
                "for the points and range used by Quick Compare."
            )
    metadata_warnings = tables.get("Spectrum metadata warnings")
    if metadata_warnings is not None:
        flagged = metadata_warnings["File Name"].nunique()
        st.warning(
            f"{flagged} PerkinElmer .sp {'scan needs' if flagged == 1 else 'scans need'} a check: "
            "the sample name stored in the file, the atmospheric correction or the wavenumber "
            "spacing differs. "
            "QC results are not changed by these checks."
        )
        with st.expander("PerkinElmer file checks"):
            st.dataframe(metadata_warnings, hide_index=True)
    if int(overview["Evaluable samples"]) == 0:
        st.metric("Sample pass rate", "N/A")
        st.warning(
            "No samples had an evaluable repeatability result. Inspect scan IDs and coverage."
        )
    else:
        a, b = st.columns(2)
        a.metric("Pass rate (all identified)", f"{overview['Sample pass rate (%)']:.2f}%")
        b.metric("Pass rate (evaluable only)", f"{overview['Evaluable sample pass rate (%)']:.2f}%")
    st.caption("All identified includes incomplete groups. Evaluable only excludes incomplete "
               "groups. With an unknown plan, a repeatability result describes observed scans.")
    if not summary.empty:
        statuses = remember_widget(
            st, "multiselect", "Show sample statuses", key="qc_status_filter",
            options=["Pass", "Review", "Fail", "Incomplete"],
            default=["Pass", "Review", "Fail", "Incomplete"],
        )
        plan_statuses = sorted(summary["Plan completeness"].unique())
        included = remember_widget(
            st, "multiselect", "Filter by plan completeness", key="qc_plan_filter",
            options=plan_statuses, default=[],
            help="Leave empty to include all plan statuses.",
        )
        filtered = summary[summary["Sample QC"].isin(statuses)]
        if included:
            filtered = filtered[filtered["Plan completeness"].isin(included)]
        display_scores(filtered)

    pending_count = (tables["File QC"]["Manual decision"] == "Pending review").sum()
    st.write(f"Pending review: {pending_count} files")
    for col, target in zip(st.columns(3), ("Review", "Diagnostics", "Export")):
        if col.button(f"Open {target}"):
            request_section("qc", target)
            st.rerun()

elif section == "Diagnostics":
    st.subheader("USDA Quick Compare and all-pairwise Pearson")
    st.caption(f"USDA uses {criteria.reference_mode} as reference and accepts scores ≥ "
               f"{criteria.similarity:g}%. Pearson requires every pair to score > "
               f"{criteria.similarity:g}%. This comparison uses similarity alone.")
    metric_guide()
    sensitivity = tables["Threshold Sensitivity"]
    current = sensitivity.loc[sensitivity["Threshold (%)"] == criteria.similarity].iloc[0]
    n = int(current["Comparable samples"])
    a, b, c = st.columns(3)
    for col, label, rate, count in [
        (a, "USDA pass rate", "USDA-style pass rate (%)", "USDA evaluable"),
        (b, "Pearson pass rate", "All-pairwise pass rate (%)", "All-pairwise evaluable"),
    ]:
        count_value = int(current[count])
        col.metric(label, f"{current[rate]:.2f}%" if count_value else "N/A")
        col.caption(f"{count_value} evaluable samples")
    c.metric("Method agreement", f"{current['Agreement (%)']:.2f}%" if n else "N/A")
    c.caption(f"{n} samples evaluable by both methods")
    a, b, c = st.columns(3)
    a.metric("Only USDA passed", int(current["USDA pass / all-pair not pass"]))
    b.metric("Only all-pairwise passed", int(current["All-pair pass / USDA not pass"]))
    c.metric("Not comparable", int(current["Not comparable"]))

    @st.fragment
    def method_comparison():
        st.subheader("Method comparison and threshold sensitivity")
        view = remember_widget(st, "radio", "Comparison view",
                               options=["Both", "Disagreements", "Only USDA passed",
                                        "Only all-pairwise passed", "Not comparable"],
                               horizontal=True, key="qc_comparison_view")
        displayed = comparison
        if view == "Disagreements":
            displayed = comparison.loc[comparison["Method agreement"] == "Disagree"]
        elif view in ("Only USDA passed", "Only all-pairwise passed"):
            method = ("USDA-style status" if view == "Only USDA passed"
                      else "All-pairwise Pearson status")
            displayed = comparison.loc[(comparison["Method agreement"] == "Disagree")
                                       & (comparison[method] == "Pass")]
        elif view == "Not comparable":
            displayed = comparison.loc[comparison["Method agreement"] == "Not comparable"]
        display_scores(displayed)
        st.download_button(
            "Export Method Comparison", comparison.to_csv(index=False).encode("utf-8-sig"),
            file_name="Method_Comparison.csv", mime="text/csv",
        )
        st.dataframe(sensitivity, hide_index=True)
        st.download_button(
            "Export Threshold Sensitivity", sensitivity.to_csv(index=False).encode("utf-8-sig"),
            file_name="Threshold_Sensitivity.csv", mime="text/csv",
        )
    method_comparison()

    if not summary.empty:
        a, b = st.columns(2)
        min_score = ("USDA min score (%)" if comparison_method == "USDA-style"
                     else "Min similarity (%)")
        for col, metric in [(a, min_score), (b, "Max NRMSE (%)")]:
            values = summary[metric].dropna()
            if not values.empty:
                fig, ax = plt.subplots()
                ax.hist(values, bins=min(20, len(values)))
                ax.set_xlabel(metric)
                ax.set_ylabel("Samples")
                col.pyplot(fig)
                plt.close(fig)
        cross_summary = tables.get("Cross-instrument summary")
        if cross_summary is not None:
            st.subheader("Cross-instrument comparison")
            st.caption(
                "Samples scanned on both Bruker (OPUS .0) and PerkinElmer (.sp). Each sample's "
                "scans are compared on their common wavenumber range. The ratio divides the "
                "cross-instrument difference by the replicate difference on the same range. "
                "These values are for comparison only and do not affect pass/fail results."
            )
            metric_guide(cross=True)
            colour = remember_widget(st, "toggle", "Colour ratio bands", key="qc_cross_colour",
                                     value=True)
            metric_table(cross_summary, colour)
            with st.expander("Cross-instrument and replicate pairs"):
                metric_table(tables["Cross-instrument QC"], colour)
            show_cross_instrument_plots(data)
        st.subheader("Sample inspector")
        sample = remember_widget(st, "selectbox", "Sample ID", key="qc_sample",
                                 options=summary["Sample ID"].tolist())
        sample_row = summary.loc[summary["Sample ID"] == sample].iloc[0]
        st.write("**Pairwise diagnostic suspect**",
                 sample_row["Suspected File"] or "None uniquely identified")
        st.write("**Recommended action:**", sample_row["Recommended Action"])
        st.write("**USDA-style:**", sample_row["USDA-style status"],
                 "| **All-pairwise Pearson:**", sample_row["All-pairwise Pearson status"])
        display_scores(comparison.loc[comparison["Sample ID"] == sample])
        st.markdown("**Quick Compare scans and reference**")
        sample_scores(tables, sample)
        st.caption("The score status uses the unrounded Quick Compare value. Advanced status "
                   "reports the additional diagnostic result. Self-comparisons are shown for "
                   "verification and do not count as independent comparisons.")
        pair_frame = tables["Pairwise QC"]
        if not pair_frame.empty:
            with st.expander("All-pairwise Pearson and diagnostic metrics"):
                shown_pairs = pair_frame.loc[pair_frame["Sample ID"] == sample].rename(
                    columns={"Reference comparison": "Pair includes replicate 1",
                             "Similarity (%)": "All-pairwise Pearson (%)"}
                )
                metric_table(shown_pairs)
        regional_frame = tables["Regional QC"]
        if not regional_frame.empty:
            with st.expander("Regional QC"):
                st.dataframe(regional_frame.loc[regional_frame["Sample ID"] == sample],
                             hide_index=True)
        filenames = [scan.filename for scan in data.groups[sample]]
        visible = remember_widget(st, "multiselect", "Show spectra", options=filenames,
                                  default=filenames, key=f"qc_plot_{sample}")
        st.subheader("Spectral visualization")
        st.caption(
            "QC classification uses raw absorbance. Display derivatives are per spectral point. "
            "The MSC preview uses the mean of all aligned replicates of the selected sample."
        )
        method, window, poly = display_controls(
            st, "qc_preview", disabled=sample not in data.aligned
        )
        plot_axis, processed = None, {}
        if sample in data.aligned:
            try:
                plot_axis, processed = preview_spectra(data, sample, method, window, poly)
            except ValueError as exc:
                st.warning(f"Cannot preview {method}: {exc}")
        unit = display_unit(method)
        fig, ax = plt.subplots()
        for i, name in enumerate(filenames):
            if name not in visible:
                continue
            if name in processed:
                values, axis = processed[name], plot_axis
            elif method == "Raw Spectra" and name in data.raw:
                values, axis = data.raw[name]
            else:
                continue
            ax.plot(axis, values, label=name, color=f"C{i%10}",
                    linewidth=2 if name == sample_row["Suspected File"] else 1)
        if method == "Raw Spectra" and criteria.reference_mode == "Sample average":
            group = data.quick_groups[criteria.reference_mode].get(sample)
            if group is not None and group.reference_spectrum is not None:
                reference_values, reference_axis = group.reference_spectrum
                ax.plot(reference_axis, reference_values, color="black", linestyle="--",
                        label="Quick Compare sample average")
        ax.set_title(f"Spectral overlay — {method}")
        ax.set_xlabel("Wavenumber (cm⁻¹)")
        ax.set_ylabel(unit)
        ax.invert_xaxis()
        if ax.lines:
            ax.legend(fontsize="small")
        st.pyplot(fig)
        plt.close(fig)
        if processed:
            fig, ax = plt.subplots()
            for i, name in enumerate(filenames):
                for other in filenames[i+1:]:
                    if (name in visible and other in visible
                            and name in processed and other in processed):
                        ax.plot(
                            plot_axis, processed[name] - processed[other], label=f"{name} - {other}"
                        )
            ax.axhline(0, color="gray", linewidth=.8)
            ax.invert_xaxis()
            ax.set_title(f"Pairwise difference — {method}")
            ax.set_xlabel("Wavenumber (cm⁻¹)")
            ax.set_ylabel(f"Difference: {unit}")
            if len(ax.lines) > 1:
                ax.legend(fontsize="small")
            st.pyplot(fig)
            plt.close(fig)

        if st.button("Review selected sample"):
            request_section("qc", "Review")
            st.rerun()
    with st.expander("Exploratory MAD thresholds"):
        st.dataframe(tables["Threshold diagnostics"], hide_index=True)

elif section == "Review":
    file_table = tables["File QC"]
    cols = st.columns(4)
    for col, choice in zip(cols, DECISION_ORDER):
        col.metric(choice, int((file_table["Manual decision"] == choice).sum()))
    st.dataframe(file_table["Recommended decision"].value_counts().rename("Recommended files"))
    if strategy == "Routine QC":
        display_scores(summary)
    st.subheader("Batch review decisions")
    st.caption(
        "Apply the active policy to unreviewed files only. Routine QC recommends Keep all "
        "or Rescan all for valid samples. Existing manual decisions remain untouched; "
        "input issues and ambiguous screening cases stay pending. No source files are changed."
    )
    pending_files = tables["File QC"].loc[
        tables["File QC"]["Manual decision"] == "Pending review"
    ].copy()
    st.write(f"Pending review: {len(pending_files)} files")
    if not pending_files.empty:
        pending_files["Pending cause"] = pending_files.apply(
            lambda row: "Explicitly saved Pending" if row["Decision source"] != "Not reviewed"
            else "Awaiting batch application" if row["Recommended decision"] != "Pending review"
            else row["Recommendation reason"], axis=1,
        )
        st.dataframe(pending_files["Pending cause"].value_counts().rename("Files"),
                     hide_index=False)
    if strategy == "Routine QC":
        conflicts = tables["File QC"].loc[
            (tables["File QC"]["Manual decision"] != "Pending review")
            & (tables["File QC"]["Manual decision"] != tables["File QC"]["Recommended decision"])
        ]
        if not conflicts.empty:
            st.warning(
                f"{len(conflicts)} saved decisions differ from Routine QC recommendations. "
                "Resolve overrides before freezing a whole-sample calibration selection."
            )
    if st.button("Apply recommended decisions to unreviewed files"):
        updated = recommended_reviews(tables, st.session_state.qc_reviews)
        count = len(updated) - len(st.session_state.qc_reviews)
        if set_review_state(updated, f"Applied {count} recommended decisions."):
            st.rerun()
        st.info("No additional unreviewed files have an actionable recommendation.")
    st.caption(
        "Decision source: Not reviewed = no saved decision. Manual = explicitly saved "
        "by you. Applied recommendation = saved by the batch action."
    )
    history = st.session_state.get("qc_review_history", [])
    revision = st.session_state.get("qc_review_revision", 0)
    with st.expander("Reset or undo review decisions"):
        st.caption(
            "Clear removes all saved decisions and reasons, not QC metrics or spectra. "
            "Undo restores the preceding saved state (up to 20 actions in this session). "
            "History resets after Run QC or a criteria change. Exported files and saved "
            "manifests are not modified; a changed selection must be frozen again."
        )
        confirmed_clear = st.checkbox(
            "Confirm clearing all manual and applied decisions",
            key=f"qc_confirm_clear_{revision}",
            disabled=not st.session_state.qc_reviews,
        )
        clear_col, undo_col = st.columns(2)
        if clear_col.button(
            "Clear all decisions", disabled=not confirmed_clear or not st.session_state.qc_reviews
        ):
            count = len(st.session_state.qc_reviews)
            if set_review_state({}, f"Cleared {count} decisions. Use Undo to restore them."):
                st.rerun()
        if undo_col.button("Undo last decision change", disabled=not history):
            updated, remaining = review_history_undo(st.session_state.qc_reviews, history)
            if set_review_state(updated, "Restored previous review state.", history=remaining):
                st.rerun()
    with st.expander("All files and unresolved inputs", expanded=True):
        file_table = tables["File QC"]
        selected = remember_widget(
            st, "multiselect", "Filter file diagnosis", key="qc_file_filter",
            options=["Consistent", "Suspected", "Needs review", "Invalid", "Unmatched"],
            default=["Consistent", "Suspected", "Needs review", "Invalid", "Unmatched"],
        )
        show_pending = remember_widget(st, "checkbox", "Pending decisions only", key="qc_pending")
        decisions_filter = remember_widget(
            st, "multiselect", "Filter saved decisions", key="qc_decision_filter",
            options=list(DECISION_ORDER), default=list(DECISION_ORDER),
        )
        sample_options = sorted(file_table["Sample ID"].dropna().astype(str).unique().tolist())
        chosen_samples = remember_widget(
            st, "multiselect", "Filter sample IDs (empty = all)", key="qc_sample_filter",
            options=sample_options,
        )
        display = file_table.loc[file_table["File Diagnosis"].isin(selected)
                                 & file_table["Manual decision"].isin(decisions_filter)]
        if chosen_samples:
            display = display.loc[display["Sample ID"].isin(chosen_samples)]
        if show_pending:
            display = display.loc[display["Manual decision"] == "Pending review"]
        detailed = remember_widget(st, "checkbox", "Show detailed metrics and error messages",
                                   key="qc_detailed")
        columns = ["Sample ID", "Replicate ID", "File Name", "File Diagnosis"]
        if comparison_method == "USDA-style":
            columns += ["Reference mode", "Reference file", "USDA score (%)", "Score status",
                        "Advanced status"]
        columns += ["Recommended decision", "Manual decision", "Decision source",
                    "Recommendation reason"]
        review_editor(display if detailed else display.reindex(columns=columns),
                      "all_files", file_table)

    if not summary.empty:
        st.subheader("Review individual sample")
        sample = remember_widget(st, "selectbox", "Sample ID", key="qc_sample",
                                 options=summary["Sample ID"].tolist())
        filenames = [scan.filename for scan in data.groups[sample]]
        file_rows = tables["File QC"]
        concise = ["Replicate ID", "File Name", "File Diagnosis"]
        if comparison_method == "USDA-style":
            concise += ["Reference mode", "Reference file", "USDA score (%)", "Score status",
                        "Advanced status"]
        else:
            concise += ["Min similarity (%)"]
        concise += ["Recommended decision", "Manual decision", "Decision source",
                    "Recommendation reason"]
        review_editor(file_rows.loc[file_rows["Sample ID"] == sample, concise],
                      "sample", tables["File QC"])
        st.subheader("Review decision")
        name = remember_widget(st, "selectbox", "Exact file / scan ID", options=filenames,
                               key=f"qc_file_{sample}")
        previous = st.session_state.qc_reviews.get(name, {})
        choices = list(DECISION_ORDER)
        revision = st.session_state.get("qc_review_revision", 0)
        with st.form(f"qc_review_{name}_{criteria}_{revision}"):
            decision = st.radio("Decision", choices,
                                index=choices.index(previous.get("decision", choices[0])))
            reason = st.text_area("Reason (optional)", value=previous.get("reason", ""))
            if st.form_submit_button("Save review decision"):
                save_review_edits([{
                    "File Name": name, "Manual decision": decision, "Manual reason": reason,
                }], tables["File QC"])
    if data.unmatched:
        with st.expander("Resolve unmatched files for optional calibration"):
            unmatched_name = st.selectbox("Unmatched filename", data.unmatched)
            unmatched_reason = st.text_input("Reason for excluding unmatched file (optional)")
            if st.button("Confirm exclusion of unmatched file"):
                save_review_edits([{
                    "File Name": unmatched_name, "Manual decision": "Exclude",
                    "Manual reason": unmatched_reason,
                }], tables["File QC"])

elif section == "Export":
    st.subheader("Export QC results")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    export_view = remember_widget(st, "radio", "Export view", key="qc_export_view",
                                  options=["Agreed spectra", "Review decisions", "Rescan list",
                                           "USDA scan scores"],
                                  horizontal=True)
    if export_view == "USDA scan scores":
        scores = tables["USDA Scan Scores"]
        display_scores(scores)
        st.caption("The CSV includes the unrounded scores used for classification, the "
                   "reference, coverage, weights and threshold.")
        st.download_button(
            "Export USDA scan scores", scores.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"USDA_Scan_Scores_{timestamp}.csv", mime="text/csv",
        )
    elif export_view == "Agreed spectra":
        agreed = tables["Agreed Spectra"]
        st.caption(
            "Keep recommendations under the active policy, not an approved PLSR selection. "
            "Manual decisions remain separate."
        )
        st.write(f"{len(agreed)} agreed spectra across {agreed['Sample ID'].nunique()} samples.")
        review_editor(agreed, "agreed", tables["File QC"])
        st.download_button("Export Agreed Spectra", agreed.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"Agreed_Spectra_{timestamp}.csv", mime="text/csv")
    elif export_view == "Review decisions":
        review = tables["Review decisions"]
        st.caption("Recorded manual or applied-recommendation decisions. Pending is not approval.")
        review_editor(review, "export_review", tables["File QC"])
        kept = review.loc[review["Manual decision"] == "Keep"]
        st.download_button("Export Reviewed Keep List",
                           kept.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"Reviewed_Keep_{timestamp}.csv", mime="text/csv")
    else:
        sample_rescans = tables["Sample Rescan List"]
        st.markdown("**Sample-level rescan list**")
        st.dataframe(sample_rescans, hide_index=True)
        st.download_button(
            "Export Sample Rescan List", sample_rescans.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"Sample_Rescan_List_{timestamp}.csv", mime="text/csv",
        )
        st.markdown("**Replicate-level rescan list**")
        rescan = tables["Rescan List"]
        rescan_mode = remember_widget(st, "radio", "Rescan export",
                                     options=["All", "Confirmed only", "Suggestions only"],
                                     horizontal=True, key="qc_rescan_mode")
        if rescan_mode == "Confirmed only":
            rescan = rescan.loc[rescan["Type"] == "Confirmed rescan"]
        elif rescan_mode == "Suggestions only":
            rescan = rescan.loc[rescan["Type"] != "Confirmed rescan"]
        st.dataframe(rescan, hide_index=True)
        st.caption(
            "Edit exact filenames below. Whole-sample or missing-replicate suggestions "
            "are not individual files and cannot be edited directly."
        )
        file_table = tables["File QC"]
        affected_samples = set(rescan["Sample ID"].dropna()) - {""}
        affected_files = set(rescan["File Name"].dropna()) - {""}
        related = file_table.loc[
            file_table["Sample ID"].isin(affected_samples)
            | file_table["File Name"].isin(affected_files)
        ]
        review_editor(related.reindex(columns=[
            "Sample ID", "File Name", "File Diagnosis", "Recommended decision",
            "Manual decision", "Manual reason",
        ]), "rescan", file_table)
        st.download_button("Export Rescan List", rescan.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"Rescan_List_{timestamp}.csv", mime="text/csv")
    if not output:
        st.info("Choose a QC output directory in Setup to save reports and snapshots.")
    if st.button("Save Excel QC report", disabled=not output):
        try:
            folder = Path(output).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"Spectral_QC_Report_{timestamp}.xlsx"
            with path.open("xb") as stream:
                stream.write(report_bytes(tables, criteria))
            st.success(f"Saved {path}")
            st.session_state.qc_saved_folder = str(folder)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if st.session_state.get("qc_saved_folder") and st.button("Open QC results folder"):
        try:
            open_local_folder(st.session_state.qc_saved_folder)
        except (OSError, RuntimeError) as exc:
            st.warning(str(exc))
    st.subheader("Save or restore review")
    restore = st.file_uploader("Inspect a QC manifest from this spectral source", type=["json"])
    if restore is not None:
        try:
            signature = (hashlib.sha256(restore.getbuffer()).hexdigest(), directory, inventory)
            if state.get("qc_snapshot_signature") != signature:
                payload = json.loads(restore.getvalue())
                validate_manifest(payload, directory)
                state.qc_snapshot_payload = payload
                state.qc_snapshot_signature = signature
            payload = state.qc_snapshot_payload
            st.markdown(f"**Saved method** · {saved_score_method(payload)}")
            frozen = payload["selection"]["frozen"]
            kind = "Frozen selection" if frozen else "Review snapshot"
            st.caption(f"{payload['created_utc']} · {kind}")
            with st.expander("Saved results and decisions"):
                results = payload["automatic_results"]
                table = st.selectbox("Saved result table", options=list(results),
                                     key=f"qc_snapshot_table_{payload['manifest_id']}")
                display_scores(pd.DataFrame(results[table]))
                saved_decisions = pd.DataFrame.from_dict(payload["decisions"], orient="index")
                if len(saved_decisions):
                    st.dataframe(saved_decisions.rename_axis("File Name").reset_index(),
                                 hide_index=True)
                else:
                    st.caption("No manual or applied decisions were recorded.")
                if frozen:
                    choice = payload["selection"]
                    st.caption(f"Frozen spectra · {len(choice['retained'])} retained · "
                               f"{len(choice['excluded'])} excluded.")
            if review_matches_inputs(payload, data) and review_matches_criteria(payload, criteria):
                if st.button("Restore saved review"):
                    validate_manifest(payload, directory)
                    if set_review_state(payload["decisions"], "Restored saved review."):
                        st.rerun()
                    st.info("Saved review already matches the current decisions.")
            else:
                st.info("This snapshot is read-only under the current input and scoring settings. "
                        "Its original results and recorded decisions are shown above.")
        except (ValueError, OSError, TypeError, KeyError) as exc:
            st.error(f"Cannot open this snapshot: {exc}")
    else:
        state.pop("qc_snapshot_signature", None)
        state.pop("qc_snapshot_payload", None)

    if st.button("Save review snapshot", disabled=not output):
        try:
            folder = Path(output).expanduser() / f"QC_{timestamp}"
            folder.mkdir(parents=True, exist_ok=False)
            payload = build_manifest(data, criteria, tables, st.session_state.qc_reviews)
            save_manifest(folder / "QC_Manifest.json", payload)
            (folder / "Spectral_QC_Report.xlsx").write_bytes(report_bytes(tables, criteria))
            st.session_state.qc_saved_folder = str(folder)
            st.success(f"Review saved in {folder}")
        except Exception as exc:
            st.error(str(exc))
    st.markdown("**Export spectra by review decision**")
    st.caption(
        "Copy original single-scan files or export selected table scans as two-column CSV. "
        "This uses saved decisions, not unconfirmed recommendations. Apply recommended "
        "decisions first if you want to export those files as Keep. Pending files are "
        "not approved for calibration. This export does not freeze a calibration manifest."
    )
    export_choices = remember_widget(
        st, "multiselect", "Decisions to export", key="qc_export_choices",
        options=["Keep", "Exclude", "Rescan required", "Pending review"],
        default=["Keep"],
    )
    destination_col, browse_col, reset_col = st.columns([5, 1, 2], vertical_alignment="bottom")
    selected = browse_button(browse_col, key="qc_browse_export", kind="directory",
                             prompt="Choose a parent folder for this export")
    if selected is not None:
        reset_remembered("qc_export_parent", str(selected))
    if reset_col.button("Use QC output directory", key="qc_default_export", disabled=not output):
        reset_remembered("qc_export_parent", output)
    export_parent = remember_widget(
        destination_col, "text_input", "Export folder", key="qc_export_parent",
    ).strip()
    try:
        export_rows = decision_export_rows(
            tables["File QC"], st.session_state.qc_reviews, export_choices
        ) if export_choices else []
        count = len(export_rows)
        st.write(f"{count} {'spectrum' if count == 1 else 'spectra'} selected for copying.")
        if st.button("Export selected spectra", disabled=not export_rows or not export_parent):
            try:
                target, count = export_decision_spectra(
                    data, tables, st.session_state.qc_reviews, export_choices,
                    Path(export_parent).expanduser() / f"QC_Spectra_{timestamp}", criteria,
                )
                st.session_state.qc_export_folder = str(target)
                reset_remembered("qc_export_parent", "")
                state.qc_export_notice = f"Exported {count} spectra to {target}"
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(f"Export failed: {exc}")
    except ValueError as exc:
        st.error(str(exc))
    if "qc_export_notice" in state:
        st.success(state.pop("qc_export_notice"))
    if st.session_state.get("qc_export_folder"):
        st.code(st.session_state.qc_export_folder)
        if st.button("Open exported spectra folder"):
            try:
                open_local_folder(st.session_state.qc_export_folder)
            except (OSError, RuntimeError) as exc:
                st.warning(str(exc))

elif section == "Calibration":
    st.subheader("Optional: use reviewed spectra for calibration")
    st.warning(
        "QC does not change PLSR inputs unless you explicitly freeze and select a manifest "
        "on the Run page. All pending non-passing files must be resolved."
    )
    st.caption(f"This selection uses {active_method} with threshold {operator} "
               f"{criteria.similarity:g}%. The manifest records the rule and review decisions.")
    st.divider()
    instruments = batch_instruments(data)
    instrument = None
    if instruments:
        instrument = remember_widget(
            st, "radio", "Instrument for calibration", key="qc_calibration_instrument",
            options=instruments, index=None, horizontal=True,
        )
        st.caption("This folder holds scans from more than one instrument. Calibration uses one "
                   "instrument; the other instrument's scans are not included.")
        if instrument is None:
            st.info("Choose the instrument for calibration.")
    min_retained = remember_widget(st, "number_input", "Minimum retained scans per sample",
                                   key="qc_min_retained", min_value=2, value=2)
    allow_single = remember_widget(
        st, "checkbox", "Allow explicitly reviewed single-scan exceptions", key="qc_allow_single"
    )
    frozen_options = (min_retained, allow_single)
    if instruments:
        frozen_options += (instrument,)
    if (st.session_state.get("qc_frozen") and
            st.session_state.get("rc6_qc_frozen_options") != frozen_options):
        st.session_state.pop("qc_frozen", None)
        settings = "Calibration settings" if instruments else "Calibration retention settings"
        st.info(f"{settings} changed; freeze the selection again.")
    try:
        _, selection_preview = review_selection(
            data, tables, st.session_state.qc_reviews, min_retained=min_retained,
            instrument=instrument,
        )
        omitted = len(selection_preview.get("not_included", []))
        omitted_count = f"; not included (other instrument): {omitted}" if omitted else ""
        st.write(
            f"Retained: {len(selection_preview['retained'])}; "
            f"excluded: {len(selection_preview['excluded'])}; "
            f"pending: {len(selection_preview['pending'])}{omitted_count}"
        )
        with st.expander("Retained scans by sample"):
            st.dataframe(pd.DataFrame(list(selection_preview["retained_counts"].items()),
                                      columns=["Sample ID", "Retained scans"]), hide_index=True)
    except ValueError as exc:
        st.warning(str(exc))
    confirmed = st.checkbox(
        "Confirm suggested Keep for passing groups and all recorded manual decisions",
        key=f"qc_freeze_confirm_{st.session_state.get('qc_review_revision', 0)}"
            f"_{min_retained}_{allow_single}" + (f"_{instrument}" if instruments else ""),
    )
    if st.button("Freeze reviewed spectra for calibration",
                 disabled=not confirmed or (bool(instruments) and instrument is None)):
        try:
            payload = build_manifest(
                data, criteria, tables, st.session_state.qc_reviews, freeze=True,
                min_retained=min_retained, allow_single=allow_single, instrument=instrument,
            )
            folder = Path(output).expanduser() / f"QC_Frozen_{timestamp}"
            folder.mkdir(parents=True, exist_ok=False)
            path = save_manifest(folder / "QC_Manifest.json", payload)
            (folder / "Spectral_QC_Report.xlsx").write_bytes(report_bytes(tables, criteria))
            selection = payload["selection"]
            pd.DataFrame([
                {"File Name": name, "Sample": payload["groups"][name]["sample"]}
                for name in selection["retained"]
            ]).to_csv(folder / "Reviewed_Spectra.csv", index=False, encoding="utf-8-sig")
            st.session_state.qc_frozen = str(path)
            st.session_state.rc6_qc_frozen_options = frozen_options
            st.session_state.qc_saved_folder = str(folder)
            st.success(f"Frozen manifest: {path}")
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.get("qc_frozen"):
        st.code(st.session_state.qc_frozen)
        st.caption("Select this manifest explicitly on the Run page.")
