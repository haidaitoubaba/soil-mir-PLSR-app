from io import BytesIO
from pathlib import Path

import joblib
import streamlit as st

from soil_mir.general_a_settings import (
    GENERAL_A_METHODS, SMOOTHING_WINDOWS, method_option_label, uses_window,
)
from soil_mir.io.quant2 import companion_file, load_quant2
from soil_mir.ui_state import (
    browse_button, remember_widget, reset_remembered, show_effective_windows,
)


def archive_input():
    with st.expander("OPUS QUANT2 method archive"):
        text_col, browse_col = st.columns([5, 1], vertical_alignment="bottom")
        chosen = browse_button(browse_col, key="archive_browse_method", kind="file",
                               prompt="Choose the OPUS QUANT2 method (.q2)")
        if chosen is not None:
            reset_remembered("archive_method_path", str(chosen))
        path = remember_widget(
            text_col, "text_input", "Method file (.q2)", key="archive_method_path",
        )
        if not path.strip():
            return
        from soil_mir.services.quant2_archive import (
            compare_archived_validation,
            rebuild_method,
            search_defaults,
        )

        path = Path(path.strip().strip('"')).expanduser()
        try:
            method = load_quant2(path)
            default_low, default_high = search_defaults(method)
            files = [path, companion_file(path, ".q2v"), companion_file(path, ".q2o")]
            identity = (
                str(path.resolve()),
                tuple(
                    (p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None for p in files
                ),
            )
        except (OSError, ValueError, KeyError) as exc:
            st.error(str(exc))
            return
        st.write(
            f"{method.component} · {len(method.filenames)} spectra · "
            f"{method.error_label} · recommended rank {method.recommended_rank} · "
            f"saved rank {method.stored_rank}"
        )
        st.caption(
            "The matching .q2v provides the saved validation. "
            "An available .q2o supplies the historical search table."
        )
        with st.container():
            action = st.radio(
                "Calibration operation", ["Reconstruct saved method", "Run General A"]
            )
            search = action == "Run General A"
            text_col, browse_col = st.columns([5, 1], vertical_alignment="bottom")
            chosen = browse_button(browse_col, key="archive_browse_folder", kind="directory",
                                   prompt="Choose the original acquisition folder")
            if chosen is not None:
                reset_remembered("archive_acquisition_folder", str(chosen))
            folder = remember_widget(
                text_col, "text_input", "Original acquisition folder (optional)",
                key="archive_acquisition_folder",
            ).strip()
            st.caption(f"Calibration source: {folder}" if folder
                       else "Calibration source: spectra embedded in the method.")
            transform = st.selectbox(
                "Inverse transform for prediction", ["none", "sqrt", "log", "log10", "cbrt"]
            )
            candidates = st.multiselect(
                "Search preprocessing", GENERAL_A_METHODS, default=list(GENERAL_A_METHODS[:4]),
                format_func=method_option_label, disabled=not search,
            )
            a, b = st.columns(2)
            low = a.number_input("Search minimum (cm⁻¹)", value=default_low, format="%.8f",
                                 disabled=not search)
            high = b.number_input("Search maximum (cm⁻¹)", value=default_high, format="%.8f",
                                  disabled=not search)
            points = st.selectbox(
                "Search smoothing points",
                sorted(set(SMOOTHING_WINDOWS) | {method.smoothing}),
                index=sorted(set(SMOOTHING_WINDOWS) | {method.smoothing}).index(method.smoothing),
                disabled=not search or not any(uses_window(name) for name in candidates),
            )
            if search:
                show_effective_windows(candidates, [points])
            rank = st.number_input("Search maximum rank", 1, 50, min(len(method.rmse), 50),
                                   disabled=not search)
            override = st.number_input(
                "Rank to save after search (0 uses recommendation)", 0, 50, 0, disabled=not search
            )
            submit = st.button("Build from archive")
        identity += (folder, action, transform, tuple(candidates), low, high,
                     points, rank, override)
        if submit:
            try:
                bundle, table = rebuild_method(
                    path,
                    source_folder=folder or None,
                    optimize=action == "Run General A",
                    transform=transform,
                    methods=candidates,
                    bounds=(low, high),
                    max_rank=rank,
                    window=points,
                    saved_rank=override or None,
                )
                buffer = BytesIO()
                joblib.dump(bundle, buffer, compress=3)
                comparison = (
                    compare_archived_validation(method, bundle)
                    if action == "Reconstruct saved method"
                    else None
                )
                st.session_state.archive_built = {
                    "identity": identity,
                    "action": action,
                    "top": bundle["optimization_rank"],
                    "recommended": bundle["recommended_rank"],
                    "actual": bundle["selected_rank"],
                    "archived_recommendation": bundle["archived_recommended_rank"],
                    "table": table,
                    "curves": bundle["calibration_search_results"],
                    "comparison": comparison,
                    "data": buffer.getvalue(),
                    "source": bundle["spectral_source"],
                    "native": bundle["archive_validation_file"],
                }
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                st.session_state.pop("archive_built", None)
                st.error(str(exc))
        cached = st.session_state.get("archive_built")
        if isinstance(cached, dict) and cached.get("identity") == identity:
            action, table = cached["action"], cached["table"]
            top = cached["top"] if cached["top"] is not None else "unknown (.q2o unavailable)"
            st.write(
                f"{action} · optimization rank {top} · validation rank {cached['recommended']} · "
                f"saved rank {cached['actual']}"
            )
            st.caption(f"Reconstruction source · {cached['source']}")
            if table is not None:
                label = (
                    "Historical optimization"
                    if action == "Reconstruct saved method"
                    else "New optimization"
                )
                st.write(label)
                st.dataframe(table)
                st.download_button(
                    "Download candidate table", table.to_csv(index=False), "candidates.csv"
                )
            if cached["comparison"] is not None:
                ranks, scans = cached["comparison"]
                st.write("Native and recomputed validation by rank")
                st.caption(
                    f"Native reference · {cached['native']} · archived recommendation "
                    f"{cached['archived_recommendation']}. Errors and predictions use the method "
                    "response scale. Differences are recomputed minus native."
                )
                st.dataframe(ranks)
                st.download_button(
                    "Download rank validation comparison",
                    ranks.to_csv(index=False),
                    f"{path.stem}_rank_validation.csv",
                    mime="text/csv",
                )
                choice = st.selectbox(
                    "Rank for spectrum comparison",
                    ranks.Rank.tolist(),
                    index=ranks.Rank.tolist().index(cached["actual"]),
                )
                st.dataframe(scans.loc[scans.Rank == choice])
                st.download_button(
                    "Download spectrum comparison for all ranks",
                    scans.to_csv(index=False),
                    f"{path.stem}_spectrum_validation.csv",
                    mime="text/csv",
                )
            else:
                st.dataframe(cached["curves"])
                st.download_button(
                    "Download candidate rank curves",
                    cached["curves"].to_csv(index=False),
                    f"{path.stem}_candidate_ranks.csv",
                    mime="text/csv",
                )
            st.download_button(
                "Download model for Predict", cached["data"], f"{path.stem}_PLSR.joblib"
            )
