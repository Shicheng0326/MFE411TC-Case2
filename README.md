# Estimating Lower Feed Knife Pressure Across Seven Grinding Configurations

This repository reproduces the regression study for MFE411TC Case 2. It estimates the recorded lower feed knife pressure from seven other pressure readings on the same row. It also asks whether two downwind channels are sufficient under different operating conditions.

The estimator is intended for a retrospective consistency check. It has no validated alarm threshold. No fault labels, calibrated pressure units or confirmed batch history were available.

## Data access and privacy

Use the original authorised UTF-8 file named `Cut.csv` in its supplied row order. Keep it in a permitted directory outside the repository. The study reads the local file without changing it. The data are restricted to the coursework. Do not publish the source data, scenario link, row-level predictions, trained models or private paths.

The top-level ignore file allows only this README, the dependency list, four Python files and the ignore file itself. Generated outputs remain local. Adding a new source file requires adding its name to the allowlist.

## Quick start

Tested in a clean 64-bit Python 3.14.6 environment on Windows. Commands below use PowerShell 7. Replace the example input path with the location of your authorised copy. For other platforms, use the corresponding virtual environment interpreter.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_study
.\.venv\Scripts\python.exe reproduce.py --data "..\private\Cut.csv" --out results
```

The last command builds all aggregate tables and seven figures, checks the reported values, and records package versions. It overwrites files of the same name in the results folder. Use a fresh destination for a separate trial. The four unit tests use artificial index patterns and require no course data. All reported results use the original file.

For partial reruns use the following commands in order. These produce the main study outputs and figures. The complete command above also writes the weighting analysis and performs the numerical checks.

```powershell
.\.venv\Scripts\python.exe study.py "..\private\Cut.csv" --out results
.\.venv\Scripts\python.exe figures.py "..\private\Cut.csv" --out results
```

## Design and column mapping

The response is `Down Feeding knife pressure`. The unlabelled binary Y column is excluded from model inputs. The pressure targets and reduced feature set were explored on this case before the final comparisons. The validation estimates describe internal robustness after that selection. An independent trial would require new records.

| Code | Source field | Use |
|---|---|---|
| W3, W4 | Wind blade 3 pressure, Wind blade 4 pressure | Full and five-input models |
| D1, D4 | Downwind knife 1 pressure, Downwind knife 4 pressure | Full and two-input models |
| I1 | Inlet wind blade pressure | Full and five-input models |
| I2 | Inlet downwind knife pressure | Full and five-input models |
| U2 | Upper water knife 2 Pressure | Full and five-input models |

The loader verifies the constant field and three equal column pairs. Measurements with identical numeric values may share a logging source. The dataset alone cannot establish whether two instruments are independent. The model uses an explicit list of seven channels. Disc counts and setting variables define test groups only.

## Experimental protocol

- **Settings.** Hold out each observed combination of TFT grinding pressure, speed and length compensation plus CF2 pressure and length compensation. The seven combinations serve as a proxy for different conditions. They do not establish actual batches.
- **Usage.** Hold out each of five quantile bands of the CF2-B disc counter. This is a range transfer exercise. It does not assume a timestamp.
- **Inputs.** Group identical pressure vectors with GroupKFold using five folds. This evaluates interpolation among more familiar conditions.
- **Leakage control.** Each test row receives one prediction per scheme. Exclude all training rows matching held-out seven-input vectors. Scale ridge predictors using only the training fold. The stricter pair experiment removes matches on D1 and D4 for both models. A separate sensitivity analysis collapses exact duplicate rows before rebuilding groups.
- **Comparators.** The training median, standardised ridge, a 180-tree forest, 70-step histogram boosting (HGB) and XGBoost with 160 trees use the same splits. HGB and XGBoost also use the pair and its five-variable complement. See `study.model` for exact settings. The seed is 42. Training and evaluation use a single CPU thread.
- **Explanation.** The seven-channel XGBoost model supplies native TreeSHAP contributions on held-out rows. The sum including the bias term must equal each estimate. The code measures the increase in MAE across 20 within-fold permutations per input. Joint permutation moves the two columns together. A depth-two descriptive tree summarises the sample and never enters the model comparison.

## Guide to the evidence

| Report item | File inside the local results folder |
|---|---|
| Data inventory and version | `audit.json` and `versions.json` |
| Table I, pooled MAE, RMSE and R² | `metrics.csv` with `sample=raw` and `scheme=settings` |
| Table I, macro MAE | `weighting.csv` column `equal_setting_mae`, the unweighted mean of the seven setting MAEs in `by_fold.csv` |
| Table II, XGBoost comparisons | `metrics.csv` by sample, scheme and model. Seven, Pair and Five correspond to `XGB`, `XGB_pair` and `XGB_other`. |
| Operating-condition errors | `by_fold.csv`, `setting_errors.csv`, `weighting.csv` |
| Feature attribution and permutation | `importance.csv`, `by_fold_importance.csv` |
| Low and high reading checks | `tails.csv` |
| Figures 1–3 | `fig1.png` distribution, `fig2.png` correlation matrix, `fig3.png` descriptive tree |
| Figures 4–5 | `fig4.png` setting errors and `fig5.png` XGBoost contributions |
| Figures 6–7 | `fig6.png` binned signed SHAP effects and `fig7.png` binned estimates |
| Correlation coefficients | `correlations.csv` |

The figures use aggregate quantities. For the two binned plots only bins containing at least 30 observations are shown. The local results include the file digest for version control. The original digest begins with `55819e9b269b3970`.

## Interpretation and validation

For the primary setting test, expect pooled MAE of about 0.00326 for XGB_pair and 0.00380 for XGB. The two-channel XGBoost model has a lower MAE than seven-channel XGBoost in the largest setting group. Seven-channel XGBoost has a lower MAE in the other six groups. Equal weighting of settings favours the forest at about 0.00279. This is why a single pooled score is insufficient for deployment. A larger absolute SHAP contribution describes the fitted model's reliance on a signal. It cannot establish a physical cause.

The independent checks in `reproduce.py` use rounded reference values after training. They never set predictions or generate the figures. A successful run ends with “Report checks passed”. All pressure error values are on the original numerical scale. A positive bias means the model overestimates the measurement.

## Troubleshooting

- **Missing file or fields.** Verify the path, delimiter and original header spelling. Avoid resaving the file with a spreadsheet application that may change values or sorting.
- **Different digest.** Confirm the source and line endings. Keep the supplied file unchanged for an exact rerun.
- **Unexpected numerical difference.** Recreate the pinned environment, record the versions, and check the input order. Review the affected fold before interpreting the result.
- **Installation issues.** Check the 64-bit Python version and the availability of wheels for the platform. An XGBoost build with CPU support is sufficient. The native contribution method requires no separate SHAP package.

## Methods and libraries

The report lists the sources for soft sensors, structured validation, ensemble learning, SHAP and correlated inputs. The implementation uses pandas, NumPy, scikit-learn, XGBoost, Matplotlib and threadpoolctl. XGBoost provides the contribution algorithm via its native prediction interface.
