# Soil MIR Studio v0.7.0

## PerkinElmer `.sp` spectra

- Spectral QC, Modeling Data, Cleanup, Run and Predict now read PerkinElmer Spectrum Two `.sp` files directly. Converting them to CSV first is no longer needed. A folder can hold `.sp`, Bruker OPUS and CSV files together.
- Each `.sp` file must contain absorbance in cm⁻¹. A file with another unit, or a damaged file, is reported by name and is not used.
- Name replicate scans with numbers, for example `NSDA-1030_1.sp` and `NSDA-1030_2.sp`, so QC can group them by sample.
- `.sp` files do not record the number of co-added scans. When Quick Compare uses the **Sample average** reference, each `.sp` scan gets weight 1.
- Saved models record the spectral file format they were trained on.

## Checks on PerkinElmer files

Spectral QC shows a warning, without changing any QC result, when:

- the sample name stored inside an `.sp` file does not match its file name;
- some `.sp` scans in the batch had atmospheric correction applied and others did not;
- `.sp` scans in the batch use different wavenumber spacings.

## Comparing Bruker and PerkinElmer scans of the same samples

- When one QC folder holds Bruker OPUS (`.0`) and PerkinElmer (`.sp`) scans, replicates are still checked within each instrument. Samples appear as, for example, `NSDA-1030 [Bruker]` and `NSDA-1030 [PerkinElmer]`.
- Spectral QC pre-fills editable replicate targets from the most common scan count in the folder, separately for each instrument in a mixed folder, and suggests **Planned count unknown** when scan counts vary substantially.
- For a folder with both instruments, **Calibration** asks which instrument to use and freezes only that instrument's reviewed scans for calibration.
- Samples scanned on both instruments get a **Cross-instrument comparison** under Diagnostics and in the QC report. For every Bruker × PerkinElmer pair it lists Pearson r, NRMSE, SAM and regional RMSE. Each sample also shows the replicate differences of both instruments and how many times larger the cross-instrument difference is.
- Diagnostics has a **How to read these metrics** panel that explains each value (Pearson r, RMSE, NRMSE, SAM, mean difference, regional RMSE and the cross ÷ replicate ratio), shows the replicate thresholds in use, and says what each wavenumber region mainly reflects. Hover over a column name for a one-line explanation. The QC report has the same text in the sheet **How to read**.
- The cross ÷ replicate NRMSE ratio is grouped into three bands: **Consistent** (up to 1.5, green), **Systematic offset** (above 1.5 up to 3, yellow) and **Large difference** (above 3, red). The colours can be switched off, and the report colours the same cells. These bands are rules of thumb used by this app, not a published standard, and they never change pass/fail results. A sample with no replicate pair is compared with the median of all replicate pairs in the batch.
- Regional RMSE at the spectrum edges uses the part of each region both instruments cover, and the column name shows the range used (for the current files, 3600–3998 and 450–600 cm⁻¹). A region with fewer than 10 shared points stays empty, and the Reason column says why.
- Diagnostics plots every scan of a chosen sample from both instruments in one chart (blue for Bruker, orange for PerkinElmer), with a second chart of the Bruker mean minus the PerkinElmer mean. Both charts offer the same **Display preprocessing** options as the other spectra plots. The QC report adds a **Cross-instrument mean diff** sheet with the mean, RMS and largest difference for the full range and each region, for every sample.
- The comparison uses the wavenumber range both instruments cover (for the current Bruker files, up to 3998 cm⁻¹). It gives numbers only. It never changes pass/fail results or which scans a decision strategy keeps.
- With the same replicate target, folders with only one instrument give the same QC results as v0.6.0.

## Entered values are kept

- A value you type into a field stays when the field is hidden and shown again. For example, after switching **Replicate plan** to **Planned count unknown** and back, the expected replicates you entered are still there. Before, such a field could fall back to its starting value.

## Verification

The full automated suite passed 531 tests. One optional test that needs the local spectra was skipped there and passed when run with them. Locally, all 247 `.sp` files with a matching PerkinElmer CSV export gave the same wavenumbers and the same absorbance to the four decimals of the CSV. Spectral QC of the 147 Bruker OPUS scans gave identical tables before and after this change.

## Downloads

Download the Windows ZIP or macOS TAR.GZ and extract it into a writable folder. On Windows, open `run_app.bat`. On macOS, open `run_app.command`. The distributions require Python 3.10 or newer and internet access on first launch to install dependencies. `SHA256SUMS.txt` contains the archive checksums.
