"""General A preprocessing recipes. OPUS file codes and App recipes occupy separate ranges."""

from dataclasses import dataclass
from numbers import Integral


NATIVE_NAMES = (
    "None",
    "Constant offset",
    "Straight line subtraction",
    "Vector normalization (SNV)",
    "Min-max normalization",
    "MSC",
    "Internal standard",
    "First derivative",
    "Second derivative",
    "First derivative + straight line",
    "First derivative + SNV",
    "First derivative + MSC",
)
NATIVE_STAGE_PRECISION_VERSION = 3
RECIPE_VERSION = NATIVE_STAGE_PRECISION_VERSION


@dataclass(frozen=True)
class Recipe:
    code: int
    name: str
    identifier: str
    order: int | None
    post: str

    @property
    def uses_window(self):
        return self.order is not None

    @property
    def native(self):
        return self.code < len(NATIVE_NAMES)

    @property
    def label(self):
        return NATIVE_NAMES[self.code] if self.native else self.name

    @property
    def edges(self):
        if self.order is None:
            return None
        return "local polynomial interpolation" if self.order == 0 else "nearest complete window"

    @property
    def native_msc_precision(self):
        return self.code in (5, 102)

    @property
    def precision(self):
        stages = {}
        if self.order == 2:
            stages["SG"] = (
                "float32 point-domain coefficients, float64 correlation divided by the squared "
                "wavenumber step, float32 spectrum"
            )
        elif self.uses_window:
            stages["SG"] = "float64"
        if self.post == "segment_msc":
            stages["MSC"] = (
                "ordered float32 calibration mean, float64 segment regression, float32 spectrum"
                if self.native_msc_precision
                else "float64"
            )
        elif self.post != "none":
            stages[self.post] = "float64"
        return stages


RECIPES = {
    r.code: r
    for r in (
        Recipe(7, "1st Derivative", "opus:first-derivative", 1, "none"),
        Recipe(9, "1st Deriv + SLS", "opus:first-derivative-sls", 1, "segment_sls"),
        Recipe(10, "1st Deriv + SNV", "opus:first-derivative-snv", 1, "concatenated_l2"),
        Recipe(11, "1st Deriv + MSC", "opus:first-derivative-msc", 1, "segment_msc"),
        Recipe(3, "SNV", "opus:vector-normalization", None, "concatenated_l2"),
        Recipe(0, "Raw Spectra", "opus:raw", None, "none"),
        Recipe(5, "MSC", "opus:msc", None, "segment_msc"),
        Recipe(8, "2nd Derivative", "opus:second-derivative", 2, "none"),
        Recipe(100, "SG Smoothing", "app:sg-smoothing", 0, "none"),
        Recipe(101, "2nd Deriv + SNV", "app:second-derivative-snv", 2, "concatenated_l2"),
        Recipe(102, "2nd Deriv + MSC", "app:second-derivative-msc", 2, "segment_msc"),
    )
}
V1_METHODS = frozenset((0, 3, 7, 9, 10, 11))
_BY_NAME = {
    name.casefold(): rec
    for rec in RECIPES.values()
    for name in (rec.identifier, rec.name, rec.label)
}


def recipe(value):
    if isinstance(value, Integral) and not isinstance(value, bool):
        result = RECIPES.get(int(value))
    else:
        result = _BY_NAME.get(str(value).strip().casefold())
    if result is None:
        raise ValueError(f"Unsupported General A preprocessing option: {value!r}.")
    return result


def effective_smoothing_window(method, requested):
    """OPUS Optimize saves a nine-point second derivative for a global request of five."""
    rec = recipe(method)
    if not rec.uses_window:
        return None
    return 9 if rec.order == 2 and requested == 5 else requested


def search_window_groups(methods, windows, preferred):
    """Group consecutive candidates by actual input and evaluate each method/width once."""
    references = {}
    for requested in windows:
        for code in methods:
            key = (code, effective_smoothing_window(code, requested))
            references.setdefault(key, []).append(requested)
    groups = []
    for requested in windows:
        for code in methods:
            actual = effective_smoothing_window(code, requested)
            shared = references[code, actual]
            owner = preferred if preferred in shared else shared[0]
            if requested != owner:
                continue
            # An unfiltered recipe can use the aligned matrix in a windowed batch.
            width = requested if actual is None else actual
            if groups and groups[-1][:2] == (requested, width):
                groups[-1][2].append(code)
            else:
                groups.append((requested, width, [code]))
    return groups, references
