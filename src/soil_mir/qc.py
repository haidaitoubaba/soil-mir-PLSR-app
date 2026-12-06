"""Independent, reference-free spectral repeatability diagnostics."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from string import Formatter
from urllib.parse import unquote

import numpy as np

from soil_mir.io.opus import resample_spectrum, validate_wavenumbers
from soil_mir.quick_compare import ALGORITHM_VERSION as QUICK_COMPARE_VERSION
from soil_mir.quick_compare import REPLICATE_1, SAMPLE_AVERAGE

LEGACY_PEARSON_VERSION = "legacy_pearson_v1"

PATTERNS = {
    "NSSH": "{sample}_{rep}_{well}",
    "Sample_Replicate": "{sample}_{rep}",
    "Sample-Well-Replicate": "{sample}-{well}-{rep}",
    "SampleXSReplicate": "{sample}XS{rep}",
}
REGIONS = (
    (3600, 4000), (3000, 3600), (2800, 3000),
    (2300, 2400), (1500, 1800), (600, 1500), (400, 600),
)


@dataclass(frozen=True)
class Scan:
    filename: str
    sample: str
    replicate: int
    well: str = ""
    rule: str = field(default="", compare=False)


DECISION_STRATEGIES = ("Routine QC", "Conservative screening", "Best passing pair")
COMPARISON_METHODS = ("USDA-style", "All-pairwise")


@dataclass(frozen=True)
class Criteria:
    similarity: float = 99.6
    advanced: bool = False
    nrmse_pass: float = 2.0
    nrmse_fail: float = 5.0
    regional_limits: dict = field(default_factory=dict)
    # Old programmatic callers and manifests retain RC4 semantics.
    decision_strategy: str = "Conservative screening"
    comparison_method: str = "All-pairwise"
    reference_mode: str = REPLICATE_1
    usda_algorithm: str = QUICK_COMPARE_VERSION

    def __post_init__(self):
        if self.reference_mode not in (REPLICATE_1, SAMPLE_AVERAGE):
            raise ValueError("Unknown USDA reference spectrum.")
        if self.usda_algorithm not in (QUICK_COMPARE_VERSION, LEGACY_PEARSON_VERSION):
            raise ValueError("Unknown USDA similarity algorithm.")
        if self.usda_algorithm == LEGACY_PEARSON_VERSION and self.reference_mode != REPLICATE_1:
            raise ValueError("Legacy Pearson uses replicate ID 1.")
        if self.decision_strategy not in DECISION_STRATEGIES:
            raise ValueError("Unknown QC decision strategy.")
        if self.comparison_method not in COMPARISON_METHODS:
            raise ValueError("Unknown QC comparison method.")
        if self.decision_strategy != "Routine QC" and self.comparison_method != "All-pairwise":
            raise ValueError("Spectral screening requires all-pairwise comparisons.")
        if not np.isfinite(self.similarity) or not 0 <= self.similarity < 100:
            raise ValueError("Similarity must be in [0, 100).")
        if not 0 < self.nrmse_pass < self.nrmse_fail < np.inf:
            raise ValueError("NRMSE thresholds must be positive, finite and ordered.")
        for region, limits in self.regional_limits.items():
            if not isinstance(region, tuple) or len(region) != 2:
                raise ValueError("Region must be a (lower, upper) tuple.")
            if not 0 < limits[0] < limits[1] < np.inf:
                raise ValueError("Regional thresholds must be positive, finite and ordered.")


@lru_cache(maxsize=128)
def _identity_expression(rule):
    """Compile a filename-stem template or a legacy named-group regular expression."""
    template = PATTERNS.get(rule, rule)
    if "(?P<" in template:
        try:
            expression = re.compile(template)
        except re.error as exc:
            raise ValueError(f"Invalid filename regular expression: {exc}") from exc
        if not {"sample", "replicate"} <= expression.groupindex.keys():
            raise ValueError("Pattern must contain named sample and replicate groups.")
        return expression, True

    fields = {"sample": ".+", "rep": "[0-9]+", "well": "[A-Za-z]+[0-9]+"}
    parts = []
    used = set()
    adjacent_variable = False
    for literal, name, width, conversion in Formatter().parse(template):
        parts.append(re.escape(literal))
        adjacent_variable = adjacent_variable and not literal
        if name is None:
            continue
        if name not in fields or name in used or conversion:
            raise ValueError("Use {sample}, {rep}, and optionally {well}, each once.")
        if adjacent_variable and not width:
            raise ValueError("Separate adjacent fields or specify a width such as {rep:02}.")
        group = "replicate" if name == "rep" else name
        value = fields[name]
        if width:
            if name != "rep" or not re.fullmatch("0?[1-9][0-9]?", width):
                raise ValueError("Only the replicate field accepts a width, for example {rep:02}.")
            value = f"[0-9]{{{int(width)}}}"
        parts.append(f"(?P<{group}>{value})")
        used.add(name)
        adjacent_variable = not width
    if not {"sample", "rep"} <= used:
        raise ValueError("Filename template must contain {sample} and {rep}.")
    return re.compile("".join(parts)), False


def _scan_name_parts(filename):
    """Keep the source key intact while parsing only the scan's own name."""
    source, separator, identifier = filename.partition("::")
    matrix = bool(separator and source.lower().endswith(".csv"))
    name = unquote(identifier) if matrix else filename
    extension = re.search(r"\.(?:[0-9]+|csv|sp)$", name, re.IGNORECASE)
    if extension:
        return name, name[:extension.start()]
    return (name, name) if matrix else (name, "")


def _rule_matches(filename, name, stem, rule):
    expression, regex = _identity_expression(rule)
    # Existing custom expressions often include the numeric OPUS extension.
    subjects = (name, stem) if regex and name != stem else (stem,)
    for subject in subjects:
        match = expression.fullmatch(subject)
        if not match:
            continue
        sample, replicate = match.group("sample", "replicate")
        if not sample or not sample.strip() or not re.fullmatch("[0-9]+", replicate or ""):
            continue
        if match.end("replicate") > len(stem):
            continue
        well = match.groupdict().get("well") or ""
        return Scan(filename, sample, int(replicate), well, rule)
    return None


def match_filename(filename: str, pattern: str = "Auto") -> tuple[Scan | None, str]:
    """Return a unique identity and rule, or the reason the scan needs review."""
    name, stem = _scan_name_parts(filename)
    if not stem:
        return None, "No scan identifier or supported spectral file extension"
    rules = PATTERNS if pattern == "Auto" else (pattern,)
    matches = []
    for rule in rules:
        scan = _rule_matches(filename, name, stem, rule)
        if scan is not None:
            matches.append(scan)
    if not matches:
        return None, "No matching filename rule"
    if len(set(matches)) > 1:
        candidates = [
            f"{scan.rule} (sample={scan.sample}, rep={scan.replicate}, well={scan.well or '—'})"
            for scan in matches
        ]
        return None, "Ambiguous filename: " + "; ".join(candidates)
    scan = matches[0]
    if scan.replicate < 1:
        return None, f"{scan.rule}: replicate ID must be greater than zero"
    return scan, scan.rule


def parse_filename(filename: str, pattern: str) -> Scan | None:
    """Numeric OPUS extensions never supply replicate IDs."""
    scan, _ = match_filename(filename, pattern)
    return scan


def group_filenames(filenames, pattern="Auto"):
    """Group each unambiguous scan independently and keep every unresolved file visible."""
    if pattern != "Auto":
        _identity_expression(pattern)
    groups = defaultdict(list)
    unmatched = []
    rules = set()
    for filename in sorted(set(filenames)):
        scan, rule = match_filename(filename, pattern)
        if scan is None:
            unmatched.append(filename)
        else:
            groups[scan.sample].append(scan)
            rules.add(rule)
    detected = pattern
    if pattern == "Auto":
        if not rules:
            detected = "No rule detected"
        elif len(rules) == 1:
            detected = next(iter(rules))
        else:
            detected = "Mixed: " + ", ".join(sorted(rules))
    return dict(groups), unmatched, detected


def validate_expected(expected):
    if expected is not None and (type(expected) is not int or expected < 2):
        raise ValueError("Expected replicates must be an integer >= 2.")


def _well_identity(label):
    value = label.strip().casefold()
    if value in {"", "n/a", "na", "nan", "unknown", "none"}:
        return ""
    # A01 and A1 identify the same physical plate position.
    match = re.fullmatch(r"([a-z]+)0*([0-9]+)", value)
    return "".join(match.groups()) if match else value


def group_issues(scans, expected=3):
    validate_expected(expected)
    ids = [scan.replicate for scan in scans if scan.replicate > 0]
    wanted = set(range(1, expected + 1)) if expected is not None else set(ids)
    missing = sorted(wanted - set(ids))
    extra = sorted(set(ids) - wanted)
    duplicate = sorted({rep for rep in ids if ids.count(rep) > 1})
    issues = {"missing": missing, "extra": extra, "duplicate": duplicate}
    invalid = [s.filename for s in scans if s.replicate < 0]
    if invalid:
        issues["invalid replicate ID"] = invalid
    unnumbered = [s.filename for s in scans if s.replicate == 0]
    if unnumbered:
        # Distinct physical positions identify scans without inventing a sequence.
        wells = [_well_identity(s.well) for s in scans]
        distinct_wells = all(wells) and len(set(wells)) == len(wells)
        if expected is not None or not distinct_wells:
            issues["unknown replicate ID"] = unnumbered
        if expected is not None and missing:
            issues["unverified planned IDs"] = missing
            issues["missing"] = []
    return issues


def plan_completeness(scans, expected):
    if expected is None:
        return "Unknown"
    issues = group_issues(scans, expected)
    if issues["duplicate"]:
        return "Conflicting IDs"
    if "unknown replicate ID" in issues or "invalid replicate ID" in issues:
        return "Unverified IDs"
    if issues["missing"] and issues["extra"]:
        return "Missing and extra"
    if issues["missing"]:
        return "Missing"
    if issues["extra"]:
        return "Extra"
    return "Complete"


def align_group(spectra, lower=600., upper=4000.):
    """Align only within full requested coverage, never extrapolate."""
    if not np.isfinite([lower, upper]).all() or lower >= upper or not spectra:
        raise ValueError("Invalid QC range or empty group.")
    axes = {}
    steps = []
    for name, (values, raw_axis) in sorted(spectra.items()):
        axis = validate_wavenumbers(raw_axis)
        values = np.asarray(values, dtype=float)
        if values.shape != axis.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid spectrum: {name}")
        if axis.min() > lower or axis.max() < upper:
            raise ValueError(f"Requested range not fully covered: {name}")
        if axis[0] > axis[-1]:
            axis = axis[::-1]
        intervals = np.diff(axis)
        step = float(np.median(intervals))
        if not np.allclose(intervals, step, rtol=1e-5, atol=1e-8):
            raise ValueError(f"Irregular wavenumber grid: {name}")
        steps.append(step)
        axes[name] = axis
    if max(steps) > 2 * min(steps):
        raise ValueError("Resolution differs by more than 2x; review required.")
    first = next(iter(axes.values()))
    if all(np.array_equal(first, axis) for axis in axes.values()):
        grid = first[(first >= lower) & (first <= upper)]
    else:
        # Select the coarsest spacing and never oversample.
        count = int(np.floor((upper - lower) / max(steps))) + 1
        grid = np.linspace(lower, upper, count)
    if len(grid) < 2:
        raise ValueError("Insufficient points in requested range.")
    aligned = {
        name: resample_spectrum(values, axis, grid)
        for name, (values, axis) in spectra.items()
    }
    return grid, aligned


def pair_metrics(x, y, axis, *, exclude_co2=False, regions=REGIONS):
    axis = validate_wavenumbers(axis)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.shape != axis.shape or y.shape != axis.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid paired spectra.")
    regional = {}
    regional_info = {}
    for low, high in regions:
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("Invalid regional bounds.")
        mask = (axis >= low) & (axis <= high)
        complete = axis.min() <= low and axis.max() >= high
        # Same-grid cropping can omit less than one native step at each end.
        step = float(np.median(np.abs(np.diff(axis))))
        complete = complete or (axis.min() - low < step and high - axis.max() < step)
        regional_info[(low, high)] = (
            float(axis[mask].min()) if mask.any() else None,
            float(axis[mask].max()) if mask.any() else None,
            int(mask.sum()),
        )
        regional[(low, high)] = (
            float(np.sqrt(np.mean((x[mask] - y[mask]) ** 2)))
            if complete and mask.sum() >= 2 else None
        )
    if exclude_co2:
        keep = (axis < 2300) | (axis > 2400)
        x, y = x[keep], y[keep]
    if len(x) < 2:
        raise ValueError("Insufficient global QC points.")
    xc, yc = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(xc) * np.linalg.norm(yc)
    rms_mean = float(np.sqrt(np.mean(((x + y) / 2) ** 2)))
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if min(denom, norm, rms_mean) <= 1e-12:
        raise ValueError("Constant spectrum or near-zero metric denominator.")
    delta = x - y
    rmse = float(np.sqrt(np.mean(delta**2)))
    return {
        "r": float(np.clip(np.dot(xc, yc) / denom, -1, 1)),
        "rmse": rmse,
        "nrmse": 100 * rmse / rms_mean,
        "sam": float(np.degrees(np.arccos(np.clip(np.dot(x, y) / norm, -1, 1)))),
        "mean_difference": float(delta.mean()),
        "points": len(x),
        "regional": regional,
        "regional_info": regional_info,
    }


def classify_pair(metrics, criteria):
    """Classify unrounded metrics; retain all triggered reasons."""
    if metrics is None:
        return "Invalid", ["Metrics unavailable"]
    if not np.isfinite([metrics["r"], metrics["nrmse"]]).all():
        return "Invalid", ["Non-finite metrics"]
    reasons = []
    status = "Pass"
    if metrics["r"] <= criteria.similarity / 100:
        status = "Fail"
        reasons.append("Similarity at or below threshold")
    if criteria.advanced:
        extra, details = classify_advanced(metrics, criteria)
        reasons += details
        if extra == "Invalid" or status == "Pass":
            status = extra
    return status, reasons


def classify_advanced(metrics, criteria):
    """Evaluate only diagnostic NRMSE and regional RMSE limits."""
    if metrics is None or not np.isfinite(metrics["nrmse"]):
        return "Invalid", ["Diagnostic metrics unavailable"]
    nrmse = metrics["nrmse"]
    reasons = []
    status = "Pass"
    if nrmse > criteria.nrmse_pass:
        reasons.append("NRMSE exceeds pass threshold")
        status = "Fail" if nrmse > criteria.nrmse_fail else "Review"
    for region, (pass_limit, fail_limit) in criteria.regional_limits.items():
        value = metrics.get("regional", {}).get(region)
        if value is None or not np.isfinite(value):
            return "Invalid", reasons + [f"Region {region} unavailable"]
        if value > pass_limit:
            reasons.append(f"Region {region} exceeds pass threshold")
            if value > fail_limit:
                status = "Fail"
            elif status == "Pass":
                status = "Review"
    return status, reasons


def quick_outcome(group, filenames, reference_mode, threshold, expected):
    """Classify unrounded native scores. Self is displayed but never votes."""
    names = list(filenames)
    target = expected if expected is not None else len(names)
    required = target if reference_mode == SAMPLE_AVERAGE else max(0, target - 1)
    considered = [name for name in names
                  if reference_mode == SAMPLE_AVERAGE or name != group.reference]
    values = [group.scores.get(name) for name in considered]
    valid = [value for value in values if value is not None and np.isfinite(value)]
    passed = sum(value >= threshold for value in valid)
    complete = (not group.reason and not group.errors and target >= 2 and len(names) == target
                and len(considered) == len(valid) == required)
    status = ("Pass" if passed == required else "Not pass") if complete else "Incomplete"
    return status, passed, required, min(valid) if valid else None


def compare_strategies(scans, entries, threshold, expected=3):
    """Same raw Pearson coefficients; only the required edge sets differ.

    Reference is replicate ID 1, never the first filename or first readable scan.
    An incomplete group is not silently accepted under either strategy.
    """
    ref = [s.filename for s in scans if s.replicate == 1]
    reference = ref[0] if len(ref) == 1 else ""
    names = {s.filename for s in scans}
    target = expected if expected is not None else len(scans)
    wanted = {tuple(sorted(pair)) for pair in combinations(names, 2)}
    metrics = {}
    for a, b, m, _ in entries:
        value = None if m is None else m.get("r")
        metrics[tuple(sorted((a.filename, b.filename)))] = (
            float(value) if value is not None and np.isfinite(value) else None
        )
    complete = (target >= 2 and len(scans) == len(names) == target and not any(
        group_issues(scans, expected).values()
    ) and len(entries) == len(metrics) and set(metrics) == wanted)
    reference_edges = [key for key in metrics if reference and reference in key]
    valid = complete and all(v is not None for v in metrics.values())
    ref_pairs = max(0, target - 1)
    ref_valid = complete and bool(reference) and len(reference_edges) == ref_pairs and all(
        metrics[key] is not None for key in reference_edges
    )
    ref_passes = sum(metrics[key] is not None and metrics[key] > threshold / 100
                     for key in reference_edges)
    all_passes = sum(v is not None and v > threshold / 100 for v in metrics.values())
    ref_status = ("Pass" if ref_passes == ref_pairs else "Not pass") if ref_valid else (
        "Incomplete"
    )
    all_status = ("Pass" if all_passes == len(wanted) else "Not pass") if valid else (
        "Incomplete"
    )
    comparable = valid and ref_valid
    agreement = ("Agree" if ref_status == all_status else "Disagree") if comparable else (
        "Not comparable"
    )
    ref_values = [metrics[key] for key in reference_edges if metrics[key] is not None]
    all_values = [v for v in metrics.values() if v is not None]
    return {
        "Reference file": reference,
        "USDA-style status": ref_status,
        "USDA-style pairs passed": ref_passes,
        "USDA-style expected pairs": ref_pairs,
        "USDA-style min similarity (%)": 100 * min(ref_values) if ref_valid else None,
        "All-pairwise Pearson status": all_status,
        "All-pairwise Pearson pairs passed": all_passes,
        "All-pairwise expected pairs": target * (target - 1) // 2,
        "All-pairwise Pearson min similarity (%)": 100 * min(all_values) if valid else None,
        "Method agreement": agreement,
        "Replicate 1 suspected (Pearson)": bool(
            valid and expected == 3 and all_passes == 1 and ref_passes == 0
        ),
    }


def diagnose(scans, pairs, expected=3):
    """Return shared sample and file-level decisions from classified edges.

    Each edge is (filename_a, filename_b, status). No unique attribution for
    incomplete, invalid, or non-triple groups.
    """
    names = sorted(scan.filename for scan in scans)
    target = expected if expected is not None else len(scans)
    issues = group_issues(scans, expected)
    wanted = {tuple(sorted(pair)) for pair in combinations(names, 2)}
    edges = {tuple(sorted((a, b))): status for a, b, status in pairs}
    allowed = {"Pass", "Review", "Fail", "Invalid"}
    complete = (target >= 2 and len(names) == target and len(set(names)) == len(names)
                and not any(issues.values()) and set(edges) == wanted
                and len(pairs) == len(edges)
                and all(status in allowed - {"Invalid"} for status in edges.values()))
    passed = [edge for edge, status in edges.items() if status == "Pass"]
    nonpassing = [edge for edge, status in edges.items() if status != "Pass"]
    suspect = None
    candidates = []
    files = {name: "Undetermined" for name in names}
    if not complete:
        status = "Incomplete"
        action = ("At least two distinct scans are required to evaluate repeatability"
                  if len(names) < 2 else "Resolve grouping or invalid input, then rerun")
        files = {name: "Review required" for name in names}
    elif len(passed) == len(wanted):
        status = "Pass"
        action = "Keep all"
        files = {name: "Consistent" for name in names}
    elif all(value == "Fail" for value in edges.values()):
        status = "Fail"
        action = "Review or rescan entire sample"
        candidates = names
    else:
        status = "Review"
        action = "Review non-passing comparisons"
        candidates = sorted({name for edge in nonpassing for name in edge})
        if expected == 3 and len(passed) == 1:
            suspect = next(name for name in names if name not in passed[0])
            candidates = [suspect]
            files = {name: "Mutually consistent" for name in names}
            files[suspect] = "Suspected"
            action = "Review or rescan suspected file"
        elif expected == 3 and len(passed) == 2:
            files = {name: ("Review candidate" if name in candidates
                            else "Not uniquely implicated") for name in names}
            action = "Inspect both files in non-passing pair"
        elif not passed:
            action = "Inspect or rescan entire sample"
    return {
        "status": status, "passed": len(passed), "expected_pairs": target * (target - 1) // 2,
        "suspected_file": suspect,
        "suspected_replicate": next((s.replicate for s in scans if s.filename == suspect), None),
        "review_candidates": candidates, "action": action, "files": files, **issues,
    }


def policy_decisions(scans, entries, edges, criteria, expected=3):
    """Keep all-pair diagnosis separate from the active acceptance policy."""
    d = diagnose(scans, edges, expected)
    names = sorted(scan.filename for scan in scans)
    result = {name: "Pending review" for name in names}
    strategy = criteria.decision_strategy
    if strategy == "Routine QC":
        target = expected if expected is not None else len(scans)
        required = [(a, b, status) for a, b, status in edges
                    if criteria.comparison_method == "All-pairwise"
                    or any(scan.replicate == 1 and scan.filename in (a, b) for scan in scans)]
        count = target * (target - 1) // 2 if (
            criteria.comparison_method == "All-pairwise"
        ) else max(0, target - 1)
        complete = (
            target >= 2 and len(names) == target and len(set(names)) == target
            and not any(group_issues(scans, expected).values())
            and len(required) == count
            and len({tuple(sorted((a, b))) for a, b, _ in required}) == count
            and all(status in {"Pass", "Review", "Fail"} for _, _, status in required)
        )
        passed = sum(status == "Pass" for _, _, status in required)
        if not complete:
            reason = "Resolve grouping or invalid input"
            if len(names) < 2:
                reason = "At least two distinct scans are required to evaluate repeatability"
            elif (criteria.comparison_method == "USDA-style"
                  and not any(s.replicate == 1 for s in scans)):
                reason = "USDA-style comparison requires replicate ID 1"
            return "Incomplete", passed, count, result, reason
        accepted = passed == count
        choice = "Keep" if accepted else "Rescan required"
        reason = "All required pairs pass" if accepted else "Required pair did not pass; rescan all"
        return ("Pass" if accepted else "Fail", passed, count,
                dict.fromkeys(names, choice), reason)
    if d["status"] == "Pass":
        return "Pass", d["passed"], d["expected_pairs"], dict.fromkeys(names, "Keep"), "Keep all"
    if d["status"] == "Incomplete":
        return d["status"], d["passed"], d["expected_pairs"], result, d["action"]
    if strategy == "Conservative screening":
        for name, detail in d["files"].items():
            if detail in {"Consistent", "Mutually consistent"}:
                result[name] = "Keep"
            elif detail == "Suspected":
                result[name] = "Rescan required"
        return d["status"], d["passed"], d["expected_pairs"], result, d["action"]
    if not d["passed"]:
        return (d["status"], d["passed"], d["expected_pairs"],
                dict.fromkeys(names, "Rescan required"), "No passing pairs; rescan all")
    # For >3 replicates do not silently discard otherwise compatible larger subsets.
    if expected != 3:
        return d["status"], d["passed"], d["expected_pairs"], result, (
            "Partial pass with non-triplet input; review larger consistent subsets manually"
        )
    passing = {tuple(sorted((a, b))) for a, b, status in edges if status == "Pass"}
    candidates = [(m["r"], -m["nrmse"], tuple(sorted((a.filename, b.filename))))
                  for a, b, m, _ in entries
                  if m is not None and tuple(sorted((a.filename, b.filename))) in passing]
    if not candidates:
        return d["status"], d["passed"], d["expected_pairs"], result, "No valid passing pair"
    # Exact metric ties are unresolved, not decided by filename ordering.
    score = max((r, nrmse) for r, nrmse, _ in candidates)
    best = [pair for r, nrmse, pair in candidates if (r, nrmse) == score]
    if len(best) != 1:
        return d["status"], d["passed"], d["expected_pairs"], result, "Tied best pairs; review"
    result = {name: "Keep" if name in best[0] else "Rescan required" for name in names}
    return d["status"], d["passed"], d["expected_pairs"], result, "Retain best passing pair"


def mad_threshold(values, k=3., minimum=20):
    """Exploratory only; never an implicit acceptance limit."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < minimum:
        return None
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad == 0:
        return None
    return float(median + k * 1.4826 * mad)
