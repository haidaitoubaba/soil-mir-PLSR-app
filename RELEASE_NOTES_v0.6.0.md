# Soil MIR PLSR v0.6.0

## Calibration and prediction

- New models use QUANT2 General A for spectral region and PLS rank selection. Choose from K-fold, Monte Carlo, leave-one-sample-out, leave-one-group-out, and Kennard–Stone validation.
- Modeling Data can read an OPUS QUANT2 method archive and export a model bundle for Predict.
- Standalone MSC and second derivative are available as manual preprocessing choices. Second derivative retains the notice about small high-rank differences in grouped cross-validation.

## Starting a session

- File paths, modeling properties, and validation methods start blank. Other calibration defaults include a 17-point quadratic Savitzky–Golay window and a maximum PLS rank of 15.
- **Use last-used paths** in Modeling Data restores the spectra directory, reference workbook, and results directory from the last successful inspection on that computer.
- Spectral QC lets you choose separate destinations for QC reports and spectra exported by review decision.

## Verification

The full automated suite passed 422 tests. Against frozen OPUS 8.7 NSSH pH and total carbon records, 565 optimization candidates and 2,322 held-out spectrum predictions reproduced the previous candidate build's results. All held-out differences from OPUS were within the method-scale tolerance of `5 × 10⁻⁶`.

## Downloads

Download the Windows ZIP or macOS TAR.GZ and extract it into a writable folder. On Windows, open `run_app.bat`. On macOS, open `run_app.command`. The distributions require Python 3.10 or newer and internet access on first launch to install dependencies. `SHA256SUMS.txt` contains the archive checksums.
