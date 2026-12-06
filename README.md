# Soil MIR Studio

A local-first Streamlit app for soil MIR data import, spectral QC, PLSR calibration and validation,
model export, and prediction.

## Spectra sources and replicate QC

Choose a local folder containing Bruker OPUS files, CSV spectra, PerkinElmer `.sp` files, or a
mix. Spectral QC, Modeling Data, Predict, and new Cleanup sessions use the same spectral reader.
CSV inputs use measured wavenumbers in cm⁻¹ and absorbance. Ascending and descending axes are
accepted.

| Source | Example | Scan identity |
| --- | --- | --- |
| Bruker OPUS | `NSDA-1030_1_D4.0` | Filename |
| PerkinElmer `.sp` | `NSDA-1030_1.sp` | Filename |
| CSV, one spectrum per file | `wavenumber_cm_1,absorbance` | Filename |
| CSV, multiple scans in one long table | `spectrum_id,wavenumber_cm_1,absorbance` | One scan per distinct `spectrum_id` |

PerkinElmer `.sp` files must hold absorbance in cm⁻¹, as exported by Spectrum Two. They do not
record the number of co-added scans, so Quick Compare's **Sample average** gives each `.sp` scan
weight 1. The OPUS axis mode does not apply to `.sp` files; saved models record their spectral
file format. Spectral QC warns, without changing results, when the sample name stored in an `.sp`
file does not match its file name, when atmospheric correction is on for some `.sp` scans and off
for others, or when their wavenumber spacing differs. Name replicates with numbers, for example
`NSDA-1030_1.sp` and `NSDA-1030_2.sp`.

A long table can include `sample_id`, `source_replicate`, `measurement_position` and
`laboratory`. When multiple laboratories occur in the source, choose one in QC Setup.
Reference workbooks can use a unique in-table scan ID or the exact qualified key shown in the
preview (for example, `scans.csv::25333XS01.0`). An exclusion applies to that individual scan.

In **Spectral QC → Setup**, **Auto** recognizes mixed naming styles including `471-H1-1.0`,
`25333XS01.0`, and existing underscore conventions. Inspect sample IDs, replicate numbers and
wells before running QC. **Custom** accepts field templates such as `{sample}-{well}-{rep}`
or `{sample}XS{rep}`, and advanced regular expressions. An optional CSV/XLSX identity mapping
uses `File Name`, `Sample`, `Replicate` and optionally `Well`. This is a separate input
from the measured spectra.

Setup pre-fills editable replicate targets from the most common scan count in the folder,
separately for each instrument in a mixed folder, and suggests **Planned count unknown**
when scan counts vary substantially.
Use **Edit expected replicates by sample** for exceptions.
A mapping may also supply `Expected replicates` per sample. For historical scans, choose
**Planned count unknown**. Inspect **Plan completeness** separately from **Sample QC**.
A single scan cannot establish repeatability. Under **Routine QC → USDA-style**, choose
**Replicate 1** (the identified replicate, including its displayed self score) or **Sample average**.
The latter weights each scan by its measured scan count (ASS), using weight 1 where unavailable.
The reference is built on the first ordered scan's grid within the sample's common measured range.

Quick Compare scores raw absorbance on the reference grid from 600 to 4000 cm⁻¹, excluding
660–680 and 2275–2400 cm⁻¹, with each retained interval extended by one native point at either
end. The target scan must cover the retained reference points and each of the three bands must
be represented. A score at or above the threshold (default 99.6%) passes at full precision.
All-pairwise Pearson and regional diagnostics use the diagnostic range and CO₂ settings.
Review file scores and sample decisions, export the report, or freeze a reviewed selection.

When one folder holds Bruker OPUS (`.0`) and PerkinElmer (`.sp`) scans of the same samples, Spectral
QC checks replicates within each instrument, so `NSDA-1030 [Bruker]` and
`NSDA-1030 [PerkinElmer]` are reviewed separately. Samples scanned on both instruments also get
**Cross-instrument comparison** tables under Diagnostics and in the report: Pearson r, NRMSE,
SAM and regional RMSE (edge regions cut to the shared range, as the column name shows) for
every Bruker × PerkinElmer pair, next to each instrument's replicate
differences and their ratio. Diagnostics also plots all scans of a chosen sample from both
instruments together and the Bruker mean minus the PerkinElmer mean. Both charts offer the
same **Display preprocessing** options as the other spectra plots. The report adds the mean
difference by region for every sample. All of these use the wavenumber range the two
instruments share. The ratio is grouped into Consistent (≤ 1.5), Systematic offset (1.5–3)
and Large difference (> 3) bands, coloured in the tables; these bands are app rules of thumb. A **How to read these metrics** panel in Diagnostics, column
tooltips and the report sheet How to read explain every value and the thresholds in use.
These values are for comparison only; they never change pass/fail results or the scans a decision
strategy keeps. Folders with one instrument show the same results as before.
For a folder with both instruments, **Calibration** asks which instrument to use and freezes
only that instrument's reviewed scans for calibration.
Review exports
copy single-scan files and write selected long-table scans to individual CSV files with a source
key and checksums in the export index. The decision folder includes an identity mapping for
reopening extracted table scans in QC. Original input files stay in place.

## Cleanup before modelling

Open **Cleanup**, the first page under **Calibration**, to create a session or reopen an
existing version 1 session. Choose the reference workbook, spectra folder, and output folder
in Cleanup, or reuse paths already inspected in **Modeling Data**. New sessions read the
measured spectral grid used for PLSR calibration. Existing sessions retain their saved spectra
and review decisions.

Complete the PCA and Half A/B reviews, then export the cleaned dataset from the Cleanup
workbench. Click **Use in PLSR** to load the cleaned workbook and original spectra folder
into **Modeling Data**. Inspect them to apply the inputs, then open **Configuration**
to choose properties. Open **Run** for preflight and validation. Data Overview lists the
reviewed properties. Exclusions apply per property and the original spectra files stay in place.

## Current workflow

Use **Spectral QC** directly for daily scan checks. If your modeling inputs are ready,
open **Modeling Data** directly.

1. **Modeling Data** — choose a local OPUS / CSV / PerkinElmer .sp spectra directory, reference workbook, and results directory. On macOS and Windows, use the native Browse buttons or enter paths directly. Each new App session starts with blank path fields. Successful inspection records the three paths locally for **Use last-used paths**. Choose properties and validation methods in Configuration before training, or explicitly load a saved profile.
2. **Configuration** — select properties and validation/model-search settings.
3. **Run** — run an explicit preflight feasibility check first, review its Pass/Fail table, then start nested validation in a responsive background job. Live progress remains visible, the run can be safely cancelled at scientific checkpoints, and incomplete runs remain resumable without repeating completed property/method combinations.
4. **Results** — review outer-validation metrics, predictions, model selection, and saved artifacts.
5. **Predict** — choose a final model directly from Run History or browse to any compatible `.joblib`, then apply it to an external OPUS / CSV / PerkinElmer .sp spectra directory in either prediction-only or external-validation mode. External validation uses the reference worksheet's exact `File Name` → `Sample` mapping, reports validation metrics, and exports a four-sheet Excel workbook.
6. **Run History** — reopen persistent summaries and saved artifacts from earlier runs.

The full research dataset is intentionally **not** committed to Git. GitLab CI uses small
representative fixtures, while the local app reads the full spectra and reference files directly
from the user's computer.

## Scientific behavior

The refactored engine is protected by regression tests against frozen functions from the legacy
script. Covered behavior includes response transforms, derivative/SLS/SNV/MSC preprocessing,
group-aware splitting, PLS rank paths, PRESS rank selection, backward spectral-region
optimization, final model fitting, external prediction, and nested validation.

Validation metrics shown in Results are R², RMSE, RPIQ, Bias, RPD, MAE, and
Lin's CCC, calculated from sample-level outer predictions. RPD uses the sample
standard deviation (ddof=1) of measured values divided by RMSE, and MAE and CCC
are computed on the original response scale. The same seven metrics are reported
for external validation. Undefined RPD/CCC values are shown as N/A.
For older saved runs, new metrics are not backfilled until validation is rerun. The final exported model is
selected and refit separately using all eligible calibration samples.

## Local performance and persistence

Parsed OPUS and PerkinElmer .sp spectra are cached locally using file size and modification-time signatures. Unchanged
files can therefore be reused across STC/STN analyses without bypassing any property-specific
filtering, preprocessing, model selection, or validation.

Every new model runs QUANT2 General A in the existing Run workflow. K-fold, Monte Carlo,
LOSO, LOGO and Kennard–Stone determine the outer soil split. Each outer training set runs
its own optimization, and the deployment model runs it again on the eligible calibration set.
General A starts with ten intervals, compares each candidate at its PRESS-recommended rank,
and stops deleting intervals when the validation error stops improving. The starting smoothing
window is 17 points. The available settings are 5, 9, 13, 17, 21 and 25 points. The maximum
rank defaults to 15 and accepts 1–50. Additional windows are compared inside each training set.
For a global request of 5 points, the second derivative uses 9 points, as observed
in OPUS 8.7.10 Optimize. Results records both the request and the window actually used.
Identical method and window combinations are evaluated once.
The independent Kennard–Stone derivative representation
defaults to the existing 11-point, quadratic settings. An old run can reuse its legacy
array-length grid for KS sampling while the new calibration uses native declared points.

Derivatives and zero-order SG smoothing are computed on the full working grid before the
candidate regions are selected. SNV operates on the joined channels.
Straight-line subtraction and MSC use individual contiguous regions. The model records its grid,
MSC reference, fitted coefficients, response transform, rank and calibration membership. Normal
fixed-reference selection uses method-scale residuals per spectrum. Box–Cox and Yeo–Johnson
automatic lambda estimation is an App extension. Each inner fold fits lambda on its training
references, inverts each held-out scan and scores physical soils equally in original units.
An already transformed reference column is used directly for native method comparisons.

**Configuration → Preprocessing** lists the support and window settings for each method.
App extension candidates are labelled wherever methods can be selected. The default search
uses the four first-derivative recipes. Standalone **MSC** and **2nd Derivative** are
manual choices. MSC uses the validated bidiagonal response calculation. Standalone second
derivative uses the existing fit, with known differences from OPUS at higher ranks in grouped
cross-validation. If every selected recipe uses unfiltered intensities, each recipe is
searched once regardless of the saved smoothing windows.

Results includes the candidate table, rank curves, calibration roster and saved versus
recommended rank. Existing joblib models use their saved prediction path. A new model requires
new spectra to cover its recorded grid. Modeling Data also accepts paired OPUS .q2/.q2v files
and an optional historical .q2o for controlled replay.

After saving a manual refit in **Results → Model Selection**, select the saved rank and use
**Use this refit in Predict**. Predict verifies the model file and displays the active path and
saved rank. The original model remains available in Results. Outer-validation metrics shown
with a refit refer to the original validation run.

In **Spectral QC → Setup**, enter or browse for a report directory, or click **Use suggested folder**
to use the `Spectral_QC` folder alongside the selected spectra directory. In
**Export spectra by review decision**, enter or browse for a separate export folder, or click
**Use QC output directory**. After a successful export to a timestamped folder, the export field
is cleared. Select frozen QC selections in **Run → Preflight**.

Outer validation splits can run in parallel using the legacy-compatible default of four shared-memory
workers while numerical libraries inside each worker are limited to one thread. This avoids nested
BLAS/OpenMP oversubscription while preserving deterministic split seeds and result ordering.

Each run creates a timestamped local directory containing a run manifest and, for each
property/method combination:

- `Results.xlsx`
- `Final_Model.joblib`
- `Resolved_Config.json`
- `Split_Info.json`

Run History reads those manifests, so completed analyses remain discoverable after Streamlit is
closed.

## Cross-platform launchers

The environment/bootstrap logic now lives in `scripts/launch_app.py` and is shared across platforms.
It verifies Python 3.10+, creates or repairs a project-local `.venv`, reports first-run dependency
installation progress, installs/updates dependencies when `pyproject.toml` changes, and starts
Streamlit.

On macOS, double-click `run_app.command`. On Windows, double-click `run_app.bat`; an optional
`run_app.ps1` launcher is also provided. Repeated launches reuse the same environment. Platform
wrappers contain only Python discovery and user-facing terminal behavior, so the setup logic is not
duplicated between macOS and Windows.

Developers can still launch with:

```bash
python -m streamlit run app/Home.py
```

All repository builds, dependency installation for development, linting, scientific tests, and
startup smoke tests are automated in GitLab CI.


## v0.2.3 cross-platform release

Version `0.2.3` adds three complementary model performance metrics and seven additional
PLSR preprocessing candidates while preserving existing validation designs and saved
model compatibility.

- **Metrics**: RPD, MAE and Lin's Concordance Correlation Coefficient (CCC) join
  R², RMSE, RPIQ and Bias in Results, Monte Carlo summaries, and external validation.
  Older result files are still readable; missing new metrics show as N/A until rerun.
- **Preprocessing**: Raw Spectra, SNV, MSC, SG Smoothing, 2nd Derivative,
  2nd Deriv + SNV, and 2nd Deriv + MSC supplement the four original
  first-derivative options, for 11 supported methods in total.
- **Configuration**: users may select a subset of preprocessing candidates to
  evaluate within grouped nested CV. The four original methods remain selected
  by default, preventing unexpected growth in search time. Selection is saved
  in profiles, run history, and final-only refits.
- **Scientific safeguards**: SG processing respects disjoint spectral intervals;
  MSC references use training spectra only. Legacy model bundles and historical
  runs are supported.
- **Automated checks**: 187 tests passed on the previously merged feature commit;
  release-preparation changes undergo their own CI checks before tagging.

## Current downloads

The [latest GitHub release](https://github.com/haidaitoubaba/soil-mir-PLSR-app/releases/latest) carries the two archives built by the official GitLab tag pipeline and their SHA-256 checksums.

- macOS: extract the `-mac.tar.gz` archive and open `run_app.command`.
- Windows: extract the `-windows.zip` archive and open `run_app.bat`.

Both remain local-first Python distributions that require Python 3.10+ and
first-launch internet access. The macOS archive is not a signed/notarized `.app`;
the Windows archive is not a native installer. Representative Windows and macOS
manual acceptance checks are described in `WINDOWS_RELEASE_CHECKLIST.md` and
`RELEASE_CHECKLIST.md` and cannot be replaced by Linux-only CI.

## v0.2.4 OPUS axis and spectral range update

- Correct Bruker OPUS wavenumber axes for new calibration runs using the selected block's declared valid point count (NPT), scaling factor (CSF), and FXV/LXV endpoints. This avoids including trailing storage padding in the measured grid.
- Enter training spectral minimum and maximum directly to four decimal places. Default: 600–4000 cm⁻¹. Calibration retains measured grid points inside the bounds, with existing property-specific CO₂ exclusion.
- Optionally crop external spectra before alignment and interpolation to the saved model grid. Either bound may be blank; at least two measured points must remain. Off-grid crop endpoints are projected from the nearest two retained measurements. The existing endpoint extrapolation limit applies after alignment.
- Prediction workbooks record model and prediction OPUS modes, crop bounds, aligned range, and endpoint extrapolation limit. Prediction filenames include microseconds.

New models use the corrected `native_npt` reader; historical runs and models without a stored mode retain `legacy_array_length`. In Predict, **Match saved model** selects the compatible reader automatically. Use the manual mode override for diagnostics only; retrain and predict with the same corrected mode for scientific comparisons. Cache version 2 isolates the two modes. See [release notes](RELEASE_NOTES_v0.2.4.md) for compatibility and acceptance checks.

QC visualization can preview modeling preprocessing methods without changing acceptance metrics.
Batch review applies unambiguous recommendations only and preserves recorded decisions.
Agreed Spectra exports automatic recommendations separately from reviewed Keep and rescan lists.

Method Comparison reports Quick Compare and all-pairwise Pearson (strictly above the threshold)
separately. Threshold Sensitivity counts disagreements in both directions. Each file's USDA
result is distinct from the whole-sample recommendation and the reviewer's decision. Earlier
QC snapshots retain their historical Pearson results and frozen selections. Re-evaluating
under the new scoring rules requires a new review.
