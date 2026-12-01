# Soil MIR PLSR App v0.5.0

## Spectral QC

Routine QC now calculates USDA-style replicate similarity with the OPUS Quick Compare method. The default reference is the scan identified as replicate 1. Choose **Sample average** to compare each scan with the sample mean. The mean uses acquisition scan counts (ASS) as weights, with weight 1 when a count is unavailable.

The method uses raw absorbance over 600–4000 cm⁻¹ with the 660–680 and 2275–2400 cm⁻¹ intervals excluded. The default pass threshold is 99.6%, applied to the full-precision score. A scan with insufficient coverage is marked unscorable. Scores can differ from earlier releases. The all-pairwise Pearson option remains available under Routine QC.

Against the OPUS 8.7 comparison data, the largest difference across 61 fixed-reference scores was below 0.0001 points. Across three sample averages the maximum absorbance difference was below 0.00000012. The four USDA comparison cases reproduced the recorded scores to two decimal places and all four pass/fail outcomes.

## Spectra input and replicate identification

Spectral QC, Modeling Data, Predict and new Cleanup sessions accept folders containing OPUS spectra, CSV spectra, or both. CSV input supports a wavenumber and absorbance column per spectrum, or a long table with a scan ID column. In a long table, each scan can be reviewed and selected individually.

In **Spectral QC → Setup**, **Auto** detects common sample, replicate and well layouts within the same folder. **Custom** accepts field templates and regular expressions. The preview shows how each filename will be grouped before analysis.

Set a batch replicate target and override it for individual samples, or choose **Planned count unknown** for historical data. Plan completeness and spectral agreement are reported separately. A sample with one usable scan has no replicate comparison.

## Desktop interface

Browse buttons align with the corresponding path fields in Spectral QC, Modeling Data, Predict and Run History.

## Downloads

- **macOS** — Extract `soil-mir-app-v0.5.0-mac.tar.gz` and open `run_app.command`.
- **Windows** — Extract `soil-mir-app-v0.5.0-windows.zip` and open `run_app.bat`.
- **SHA256SUMS.txt** contains the SHA-256 checksums for both archives.

Both launchers require Python 3.10 or newer and internet access on first launch to install dependencies.
