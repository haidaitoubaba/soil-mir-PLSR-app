"""How to read Spectral QC metrics, shared by the app and the Excel QC report."""
from __future__ import annotations

import math
import re

import pandas as pd

from soil_mir.qc import REGIONS

# Cross-instrument NRMSE ÷ replicate NRMSE bands, upper edges inclusive.
# App heuristics, not a published standard; they never change pass/fail results.
RATIO_BANDS = (
    (1.5, "Consistent",
     "The instruments agree about as well as repeat scans on one instrument."),
    (3.0, "Systematic offset",
     "The instruments differ noticeably more than repeat scans; check Pearson r and Mean "
     "difference to see whether the gap is mainly a baseline shift."),
    (math.inf, "Large difference",
     "Inspect this sample in the overlay plot before merging data from both instruments."),
)
# Translucent fills stay readable on light and dark backgrounds.
BAND_COLORS = {
    "Consistent": "rgba(46, 160, 67, 0.28)",
    "Systematic offset": "rgba(219, 171, 9, 0.32)",
    "Large difference": "rgba(218, 54, 51, 0.28)",
}
BAND_EXCEL_FILLS = {
    "Consistent": "C6EFCE", "Systematic offset": "FFEB9C", "Large difference": "FFC7CE",
}
RATIO_COLUMN = "Cross ÷ replicate NRMSE"
BAND_COLUMN = "Ratio band"

REGION_NOTES = {
    (3600, 4000): "O–H stretching, mainly hydroxyl in clay minerals.",
    (3000, 3600): "Broad O–H and N–H stretching, strongly affected by soil moisture.",
    (2800, 3000): "C–H stretching, mainly associated with soil organic matter.",
    (2300, 2400): "Atmospheric CO₂ in the instrument's light path. Differences between "
                  "instruments or scans are expected here; do not judge mainly on this region.",
    (1500, 1800): "C=O, amide and water bending; mainly organic matter and adsorbed water, "
                  "with some carbonate.",
    (600, 1500): "Main fingerprint region: mainly Si–O of quartz and silicate clays, "
                 "carbonates and C–O groups.",
    (400, 600): "Low-wavenumber mineral bands at the end of the measured range; often "
                "noisier than other regions.",
}
assert set(REGION_NOTES) == set(REGIONS), "Describe every QC region."

METRICS = (
    ("Pearson r (%)",
     "How closely the shapes of two spectra match, ignoring baseline shift and overall "
     "signal strength.",
     "Higher is better; 100 means the same shape.",
     "Check the overlay for a mislabelled file, a tilted baseline or a noisy spectrum edge."),
    ("RMSE (AU)",
     "Typical absorbance difference across the spectrum, in absorbance units (AU).",
     "Lower is better; 0 means identical.",
     "Check Mean difference: a large value there means one spectrum is mainly shifted up "
     "or down."),
    ("NRMSE (%)",
     "RMSE as a percentage of the sample's overall signal strength (RMS of the mean "
     "spectrum), so different samples can be compared.",
     "Lower is better.",
     "Compare it with the repeat-scan (replicate) NRMSE of the same sample."),
    ("SAM (degrees)",
     "Spectral angle between two scans: compares the peak pattern regardless of overall "
     "intensity.",
     "Lower is better; 0 means the same peak pattern.",
     "Look in the overlay for shifted peaks, changed peak ratios or a tilted baseline."),
    ("Mean difference (AU)",
     "Average absorbance of File A minus File B. In cross-instrument rows File A is "
     "Bruker, so a negative value means PerkinElmer reads higher.",
     "Closer to 0 is better; the sign shows which scan reads higher.",
     "A steady shift often comes from baseline drift or sample packing; the SNV display "
     "removes it."),
    ("Regional RMSE (AU)",
     "RMSE within one wavenumber region (the column name shows the range used), to show "
     "where scans differ.",
     "Lower is better.",
     "High in most samples points to an instrument difference; high in one sample points "
     "to that sample."),
    (RATIO_COLUMN,
     "Cross-instrument NRMSE divided by replicate NRMSE. Summary: median NRMSE of the "
     "sample's cross-instrument pairs ÷ median NRMSE of all its replicate pairs (Bruker and "
     "PerkinElmer together). Pair table: that pair's NRMSE ÷ the same replicate median. A "
     "sample with no replicate pair uses the batch median of all replicate pairs, as the "
     "Replicate basis column shows.",
     "Closer to 1 is better; below 1 can happen when repeat scans are noisy.",
     "See the bands below."),
)


def ratio_band(value):
    """Band name for a cross ÷ replicate NRMSE ratio, or None when unavailable."""
    if value is None or not math.isfinite(value) or value < 0:
        return None
    return next(name for edge, name, _ in RATIO_BANDS if value <= edge)


def band_ranges():
    lower = 0.
    for edge, name, meaning in RATIO_BANDS:
        text = f"> {lower:g}" if math.isinf(edge) else (
            f"≤ {edge:g}" if lower == 0 else f"> {lower:g} to ≤ {edge:g}")
        yield name, text, meaning
        lower = edge


def replicate_thresholds(criteria):
    """Thresholds the app already applies to replicate pairs, read from the criteria."""
    rows = [(
        "Pearson similarity",
        f"All-pairwise Pearson passes above {criteria.similarity:g}%; USDA Quick Compare "
        f"passes at or above {criteria.similarity:g}%.",
    )]
    state = "in use" if criteria.advanced else "used only with Advanced acceptance criteria"
    rows.append((
        "NRMSE",
        f"Pass at or below {criteria.nrmse_pass:g}%, Review above "
        f"{criteria.nrmse_pass:g}% up to "
        f"{criteria.nrmse_fail:g}%, Fail above {criteria.nrmse_fail:g}% ({state}).",
    ))
    for (low, high), (passed, failed) in sorted(criteria.regional_limits.items()):
        rows.append((f"RMSE {low:g}–{high:g} cm⁻¹",
                     f"Pass at or below {passed:g} AU, Fail above {failed:g} AU."))
    return rows


def guide_table(criteria):
    """One table for the report sheet "How to read"."""
    rows = [{"Section": "Metric", "Item": name, "Meaning": meaning,
             "Better": better, "If it looks wrong": check}
            for name, meaning, better, check in METRICS]
    rows += [{"Section": "Region", "Item": f"{low:g}–{high:g} cm⁻¹", "Meaning": note,
              "Better": "", "If it looks wrong": ""}
             for (low, high), note in sorted(REGION_NOTES.items(), reverse=True)]
    rows += [{"Section": "Replicate threshold", "Item": name, "Meaning": text,
              "Better": "", "If it looks wrong": ""}
             for name, text in replicate_thresholds(criteria)]
    rows += [{"Section": "Cross-instrument band", "Item": f"{name} ({text})",
              "Meaning": meaning, "Better": "",
              "If it looks wrong": f"Colour {BAND_EXCEL_FILLS[name]}"}
             for name, text, meaning in band_ranges()]
    rows.append({"Section": "Note", "Item": "Cross-instrument bands",
                 "Meaning": "App rules of thumb, not a published standard. Cross-instrument "
                            "values never change pass/fail results.",
                 "Better": "", "If it looks wrong": ""})
    return pd.DataFrame(rows)


def guide_markdown(criteria, cross=False):
    """Text for the app's "How to read these metrics" panel."""
    lines = ["| Metric | What it measures | Better | If it looks wrong |", "|---|---|---|---|"]
    lines += [f"| {name} | {meaning} | {better} | {check} |"
              for name, meaning, better, check in METRICS
              if cross or name != RATIO_COLUMN]
    lines += ["", "**Repeat-scan thresholds (pass/fail rules in use)**", ""]
    lines += [f"- **{name}:** {text}" for name, text in replicate_thresholds(criteria)]
    lines += ["", "**Wavenumber regions (what they mainly reflect)**", ""]
    lines += [f"- **{low:g}–{high:g} cm⁻¹:** {note}"
              for (low, high), note in sorted(REGION_NOTES.items(), reverse=True)]
    if cross:
        lines += ["", f"**{RATIO_COLUMN} bands** — app rules of thumb, not a published "
                      "standard; they never change pass/fail results.", ""]
        lines += [f"- **{name} ({text}):** {meaning}" for name, text, meaning in band_ranges()]
    return "\n".join(lines)


_HELP = {
    "Pearson r (%)": "How closely the two spectral shapes match; higher is better.",
    "Similarity (%)": "Shape similarity used for pass/fail; higher is better.",
    "All-pairwise Pearson (%)": "Shape similarity used for pass/fail; higher is better.",
    "RMSE (AU)": "Typical absorbance difference across the spectrum; lower is better.",
    "NRMSE (%)": "RMSE as a % of the sample's overall signal strength; lower is better.",
    "SAM (degrees)": "Spectral angle, peak pattern regardless of intensity; lower is better.",
    "Mean difference (AU)": "File A minus File B; negative cross-instrument values mean "
                            "PerkinElmer reads higher.",
    RATIO_COLUMN: "Cross-instrument NRMSE ÷ repeat-scan NRMSE; near 1 matches repeat scans.",
    BAND_COLUMN: "; ".join(f"{text} {name.lower()}" for name, text, _ in band_ranges()) + ".",
    "Replicate basis": "Whether the ratio uses this sample's repeat scans or the batch median.",
    "Median cross-instrument Pearson r (%)": "Median shape match between instruments; "
                                             "higher is better.",
    "Median cross-instrument NRMSE (%)": "Median difference between instruments; "
                                         "lower is better.",
    "Median cross-instrument SAM (degrees)": "Median spectral angle between instruments; "
                                             "lower is better.",
    "Median Bruker replicate NRMSE (%)": "Median difference between Bruker repeat scans.",
    "Median PerkinElmer replicate NRMSE (%)": "Median difference between PerkinElmer repeat "
                                              "scans.",
    "Median replicate NRMSE (%)": "Median difference between repeat scans, both instruments.",
    "Cross ÷ replicate SAM": "Cross-instrument SAM ÷ repeat-scan SAM; near 1 matches repeats.",
    "Median replicate SAM (degrees)": "Median spectral angle between repeat scans.",
}
_REGION_LABEL = re.compile(r"^RMSE (\d+)–(\d+) cm⁻¹ \(AU\)$")


def column_help(column):
    """One short sentence for a metric column header, or None."""
    if column in _HELP:
        return _HELP[column]
    match = _REGION_LABEL.match(column)
    if match:
        low, high = map(float, match.groups())
        note = next((text for (a, b), text in REGION_NOTES.items()
                     if a <= low and high <= b), "")
        return f"RMSE in this range; lower is better. {note}".strip()
    return None
