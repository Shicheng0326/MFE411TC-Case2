"""Run every step of the pressure study and cross-check the report.

Example: python reproduce.py --data ../private/Cut.csv --out results
The input file is read locally and is never copied into the output directory.
"""

import argparse
from pathlib import Path
import json
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study import run
from figures import draw


def check_report(folder):
    """Match the tabulated findings, aggregate errors and key explanatory claims."""
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if (
        audit["rows"] != 2798
        or audit["exact_duplicates"] != 242
        or audit["n_signatures"] != 2530
    ):
        raise ValueError(
            "Unexpected case version. See audit.json before comparing results."
        )
    # A line-ending change can alter the digest even when the parsed
    # readings match. Flag the difference and continue the numerical checks.
    if not audit["sha256"].startswith("55819e9b269b3970"):
        print(
            "The input bytes differ from the report copy. Check line endings and data version."
        )
    m = pd.read_csv(folder / "metrics.csv", encoding="utf-8")
    f = pd.read_csv(folder / "by_fold.csv", encoding="utf-8")
    imp = pd.read_csv(folder / "importance.csv", encoding="utf-8")
    a = m.set_index(["sample", "scheme", "model"]).sort_index()
    # Recombine the fold files independently. Pool squared errors before
    # taking a square root. Averaging per-fold RMSE would answer a different question.
    for key, g in f.groupby(["sample", "scheme", "model"]):
        total = 2556 if key[0] == "unique" else 2798
        if g.n.sum() != total:
            raise ValueError("Incomplete test coverage for " + str(key))
        np.testing.assert_allclose(
            np.average(g.mae, weights=g.n), a.loc[key, "mae"], rtol=1e-7
        )
        np.testing.assert_allclose(
            np.sqrt(np.average(g.rmse**2, weights=g.n)), a.loc[key, "rmse"], rtol=1e-7
        )

    # These references check rounding against the two tables. They do not
    # participate in fitting, model choice or plot construction.
    names = ["Median", "Ridge", "RF", "HGB", "XGB", "XGB_other", "XGB_pair"]
    table1 = np.array(
        [
            [0.01225, 0.02501, -0.133],
            [0.01044, 0.01269, 0.708],
            [0.00343, 0.00673, 0.918],
            [0.00414, 0.00807, 0.882],
            [0.00380, 0.00754, 0.897],
            [0.00430, 0.00864, 0.865],
            [0.00326, 0.00641, 0.926],
        ]
    )
    # Table I prints pressure errors to five decimals and R² to three.
    # The tolerances allow for rounding at each displayed precision.
    scores = a.loc[("raw", "settings")].loc[names, ["mae", "rmse", "r2"]].to_numpy()
    np.testing.assert_allclose(scores[:, :2], table1[:, :2], atol=5.1e-6, rtol=0)
    np.testing.assert_allclose(scores[:, 2], table1[:, 2], atol=5.1e-4, rtol=0)
    # Table II lists the seven-, two- and five-input XGBoost models in
    # that order. The two sensitivity rows compare the first two models.
    for sample, scheme, baseline in [
        ("raw", "inputs", [0.00136, 0.00172, 0.00158]),
        ("raw", "usage", [0.00170, 0.00229, 0.00183]),
        ("raw", "settings", [0.00380, 0.00326, 0.00430]),
        ("unique", "settings", [0.00357, 0.00314]),
        ("pair_purge", "settings", [0.00425, 0.00400]),
    ]:
        tests = ["XGB", "XGB_pair", "XGB_other"][: len(baseline)]
        pred = a.loc[(sample, scheme)].loc[tests, "mae"]
        np.testing.assert_allclose(pred.to_numpy(), baseline, atol=5.1e-6, rtol=0)

    # Sensitivity to operating mix is central to the engineering decision.
    test = f.query("sample == 'raw' and scheme == 'settings'")
    # Each of the seven configurations has a distinct sample size in this
    # dataset. These sizes identify the rows shown in Figure 4.
    wide = test.pivot(index="n", columns="model", values="mae")
    macro = wide.mean()
    np.testing.assert_allclose(
        macro.loc[["RF", "XGB", "XGB_pair"]], [0.00279, 0.00300, 0.00323], atol=5.1e-6
    )
    # Check which configuration drives the pooled advantage of the pair
    # over seven-input XGBoost. This comparison excludes the random forest.
    wins = wide.index[wide["XGB_pair"] < wide["XGB"]].tolist()
    if wins != [1899]:
        raise ValueError("The setting-specific comparison has changed.")
    # Restrict both rankings to individual signals. D1+D4 measures a
    # joint permutation and has no individual SHAP contribution.
    rankings = imp.query("scheme == 'settings' and feature != 'D1+D4'")
    if rankings.nlargest(1, "shap").iloc[0].feature != "I2":
        raise ValueError("Check the leading TreeSHAP variable.")
    if rankings.nlargest(1, "perm").iloc[0].feature != "I2":
        raise ValueError("Check the leading individual permutation score.")
    for i in range(1, 8):
        if (folder / f"fig{i}.png").stat().st_size < 1000:
            raise ValueError(f"Missing or invalid figure {i}.")
    return "Report checks passed for both tables, fold coverage, model rankings and seven figures."


def summarise(folder):
    """Create the averaging comparison and size-weighted error contributions."""
    data = pd.read_csv(folder / "by_fold.csv", encoding="utf-8")
    z = data.query("sample == 'raw' and scheme == 'settings'").copy()
    # Multiplying MAE by the test count recovers each setting's total
    # absolute error. Compare its share of error with its share of records.
    z["total_abs_error"] = z.mae * z.n
    z["error_share"] = z.total_abs_error / z.groupby("model").total_abs_error.transform(
        "sum"
    )
    z["record_share"] = z.n / z.groupby("model").n.transform("sum")
    z.to_csv(
        folder / "setting_errors.csv",
        encoding="utf-8",
        index=False,
        float_format="%.10g",
    )
    weighted = []
    # Table I uses the same held-out errors for both summaries. Pooled MAE
    # weights records equally. Macro MAE gives each configuration one vote.
    for name, rows in z.groupby("model"):
        weighted.append(
            dict(
                model=name,
                pooled_mae=np.average(rows.mae, weights=rows.n),
                equal_setting_mae=rows.mae.mean(),
                max_setting_mae=rows.mae.max(),
            )
        )
    pd.DataFrame(weighted).sort_values("pooled_mae").to_csv(
        folder / "weighting.csv", encoding="utf-8", index=False, float_format="%.10g"
    )
    # Record installed versions so reviewers can diagnose differences
    # between the active environment and the dependency pins.
    system = {"python": platform.python_version()}
    for package in [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "xgboost",
        "matplotlib",
        "threadpoolctl",
    ]:
        system[package] = version(package)
    (folder / "versions.json").write_text(
        json.dumps(system, indent=2), encoding="utf-8"
    )


def main():
    """Parse local paths, regenerate all evidence and stop on a failed check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Authorised local Cut.csv"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results"), help="Local results folder"
    )
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Give the path to your authorised copy of Cut.csv.")
    if args.out.resolve() == args.data.resolve().parent:
        parser.error("Choose a separate results directory to keep the input isolated.")
    # The complete workflow stays on a single CPU thread for repeatable reductions.
    with threadpool_limits(limits=1):
        # The plots and weighting table depend on the analysis CSV files.
        # Run the report checks after all outputs have been written.
        run(args.data, args.out)
        draw(args.data, args.out)
        summarise(args.out)
        print(check_report(args.out))


if __name__ == "__main__":
    main()
