"""Estimate lower feed knife pressure from peer readings on restricted local data.

Run 'python study.py path/to/Cut.csv --out results'. No raw rows or fitted
objects are exported. Keep even the aggregated results in an approved location.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
REPEATS = 20
TARGET = "Down Feeding knife pressure"
SIGNALS = {
    "W3": "Wind blade 3 pressure",
    "W4": "Wind blade 4 pressure",
    "D1": "Downwind knife 1 pressure",
    "D4": "Downwind knife 4 pressure",
    "I1": "Inlet wind blade pressure",
    "I2": "Inlet downwind knife pressure",
    "U2": "Upper water knife 2 Pressure",
}
# Keep this order fixed so each TreeSHAP column maps to the correct signal.
FULL = list(SIGNALS)
PAIR = ["D1", "D4"]
REST = [k for k in FULL if k not in PAIR]
SETTINGS = [
    "TFT grinding pressure",
    "TFT grinding speed",
    "TFT grinding length compensation value",
    "CF2 grinding pressure",
    "CF2 grinding length compensation value",
]
USAGE = "Use times of CF2-B grinding disc"
# Each key duplicates the column on its right in the supplied export.
# Recheck these pairs on import before discarding the redundant fields.
ALIASES = {
    "Up Feeding knife pressure": "Downwind knife 1 pressure",
    "Down water knife 2 Pressure": "Downwind knife 4 pressure",
    "CF2 Grinding speed": "TFT grinding speed",
}
# Features are declared explicitly, so Y, the target, counts, settings and
# aliases cannot slip into the model when the input file acquires new columns.
MODELS = {
    "Median": FULL,
    "Ridge": FULL,
    "RF": FULL,
    "HGB": FULL,
    "XGB": FULL,
    "XGB_pair": PAIR,
    "XGB_other": REST,
    "HGB_pair": PAIR,
    "HGB_other": REST,
}


def load_data(path):
    """Fail rather than silently accepting a changed measurement schema."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = (
        set(SIGNALS.values())
        | set(SETTINGS)
        | set(ALIASES)
        | {"Y", "TFT grinding times", TARGET, USAGE}
    )
    if required - set(frame):
        raise ValueError("Required case columns missing. Check schema and spelling.")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(
            "Missing/nonfinite readings require a new preprocessing policy."
        )
    if any(not frame[a].eq(frame[b]).all() for a, b in ALIASES.items()):
        raise ValueError("The three pairs of equal columns have changed.")
    if frame["TFT grinding times"].nunique() != 1:
        raise ValueError("Previously constant setting now varies.")
    # A differently named copy of the response would leak the answer into X.
    if any(frame[TARGET].eq(frame[s]).all() for s in SIGNALS.values()):
        raise ValueError("Target copied into a predictor.")
    return frame


def make_inputs(d):
    """Map the seven distinct peer pressure columns to short plot labels."""
    return d[list(SIGNALS.values())].set_axis(FULL, axis=1)


def model(name):
    """Fixed settings keep the model comparisons independent of test tuning."""
    if name == "Ridge":
        # Fitting the pipeline inside each fold keeps test means and variances
        # out of the scaling step and puts predictors on comparable scales.
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "RF":
        return RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=3,
            max_features=1.0,
            n_jobs=1,
            random_state=SEED,
        )
    # Within each boosting family, the full, pair and five-input models
    # share the same settings so the comparison isolates the input choice.
    if name.startswith("HGB"):
        return HistGradientBoostingRegressor(
            max_iter=70,
            max_leaf_nodes=7,
            min_samples_leaf=25,
            l2_regularization=1,
            early_stopping=False,
            random_state=SEED,
        )
    if name.startswith("XGB"):
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            min_child_weight=5,
            reg_lambda=1,
            subsample=1.0,
            colsample_bytree=1.0,
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
        )
    raise ValueError(name)


def ids(x):
    """Hash each row by its values so repeats share a group across row indices."""
    return pd.util.hash_pandas_object(x, index=False).to_numpy()


def splits(d, x, scheme, strict_pair=False):
    """Use identical folds for every candidate, removing input-vector matches.

    Groups are proxies, never asserted to be real batches or timestamps.
    For the stricter sensitivity check purge matches on the two signals
    as well. Each row must be evaluated once, including duplicate records.
    """
    if scheme == "settings":
        # Hold out a complete grinding configuration, including all its repeats.
        groups = ids(d[SETTINGS])
        folds = LeaveOneGroupOut().split(x, groups=groups)
    elif scheme == "usage":
        # Quantile bands test transfer across usage ranges. Tied counter
        # values stay together, so the bands can have different sizes.
        groups = pd.qcut(d[USAGE], 5, labels=False, duplicates="drop").to_numpy()
        folds = LeaveOneGroupOut().split(x, groups=groups)
    elif scheme == "inputs":
        # Identical seven-pressure vectors must stay in the same fold even
        # when their recorded target pressures differ.
        groups = ids(x)
        folds = GroupKFold(5).split(x, groups=groups)
    else:
        raise ValueError(scheme)
    # The strict check uses the same D1/D4 exclusion for every candidate.
    # This keeps the training records comparable across input sets.
    sig = ids(x[PAIR] if strict_pair else x)
    seen = np.zeros(len(d), dtype=int)
    for i, (train, test) in enumerate(folds, 1):
        # Two configurations can share a pressure pattern. Remove matches
        # from training while preserving the full test group.
        keep = train[~np.isin(sig[train], sig[test])]
        assert not np.intersect1d(groups[keep], groups[test]).size
        assert not np.intersect1d(sig[keep], sig[test]).size
        seen[test] += 1
        yield i, keep, test, len(train) - len(keep)
    assert np.all(seen == 1)


def metrics(y, p):
    """Measure errors in recorded units. Positive bias means overestimation.

    R² is dimensionless. The 95th percentile describes the upper tail of
    absolute errors, including both underestimates and overestimates.
    """
    return dict(
        mae=mean_absolute_error(y, p),
        rmse=np.sqrt(mean_squared_error(y, p)),
        r2=r2_score(y, p),
        bias=np.mean(p - y),
        p95=np.quantile(abs(p - y), 0.95),
    )


def explain(fit, xx, yy, yp, seed):
    """Native TreeSHAP and repeated within-fold permutation on held-out data."""
    bst = fit.get_booster()
    shap = bst.predict(xgb.DMatrix(xx, nthread=1), pred_contribs=True)
    # XGBoost appends the baseline as the last column. For this regression
    # model, adding it to all seven contributions must recover the prediction.
    np.testing.assert_allclose(shap.sum(axis=1), yp, atol=2e-6)
    rng = np.random.default_rng(seed)
    base = mean_absolute_error(yy, yp)
    for j, code in enumerate(FULL + ["D1+D4"]):
        cols = [j] if j < len(FULL) else [FULL.index(k) for k in PAIR]
        # A common permutation for the pair preserves their mutual association.
        arr = np.tile(xx, (REPEATS, 1))
        for k in range(REPEATS):
            arr[k * len(yy) : (k + 1) * len(yy), cols] = xx[rng.permutation(len(yy))][
                :, cols
            ]
        # Each block holds one shuffled copy of the test fold. Score all
        # copies with the fitted model and compare each MAE with the original.
        perm = fit.predict(arr).reshape(REPEATS, -1)
        delta = np.mean(abs(perm - yy), axis=1) - base
        yield dict(
            feature=code,
            # D1+D4 is a joint shuffle with no separate TreeSHAP column.
            mean_abs_shap=np.mean(abs(shap[:, j])) if j < len(FULL) else np.nan,
            permutation_mae=np.mean(delta),
            permutation_sd=np.std(delta),
        )


def evaluate(d, sample, scheme, summary, detail, importance, bins):
    """Train inside each fold, keeping aggregate, group and tail errors separate."""
    x = make_inputs(d)
    y = d[TARGET].to_numpy()
    names = list(MODELS) if sample == "raw" else ["HGB", "HGB_pair", "XGB", "XGB_pair"]
    forecasts = {key: np.full(len(d), np.nan) for key in names}
    for fold, tr, te, purged in splits(d, x, scheme, sample == "pair_purge"):
        meta = dict(
            sample=sample,
            scheme=scheme,
            fold=fold,
            train=len(tr),
            n=len(te),
            purged=purged,
        )
        for name in names:
            mat = x[MODELS[name]].to_numpy()
            # The training median minimises absolute error for a constant
            # prediction and gives a fold-specific reference for the models.
            if name == "Median":
                p = np.repeat(np.median(y[tr]), len(te))
            else:
                learner = model(name).fit(mat[tr], y[tr])
                p = learner.predict(mat[te])
            # Restore the original row positions so that pooled errors and
            # low-pressure diagnostics compare each estimate with its own target.
            forecasts[name][te] = p
            detail.append(dict(**meta, model=name, **metrics(y[te], p)))
            if name == "XGB" and sample == "raw":
                for a in explain(learner, mat[te], y[te], p, SEED + fold):
                    importance.append(dict(**meta, **a))
    for name, p in forecasts.items():
        assert np.isfinite(p).all()
        summary.append(dict(sample=sample, scheme=scheme, model=name, **metrics(y, p)))
        if sample == "raw" and scheme == "settings":
            # Grouped diagnostics support a tail check without exporting records.
            # Include all ties at each boundary. The two tails can therefore
            # contain different numbers of records.
            level = np.quantile(y, [0.1, 0.9])
            for band, mask in [
                ("low", y <= level[0]),
                ("middle", (y > level[0]) & (y < level[1])),
                ("high", y >= level[1]),
            ]:
                bins.append(
                    dict(
                        model=name,
                        band=band,
                        n=int(mask.sum()),
                        **metrics(y[mask], p[mask]),
                    )
                )


def run(source, out):
    """Save aggregate findings only. Never store individual records or attributions."""
    raw = load_data(source)
    out.mkdir(parents=True, exist_ok=True)
    summary, detail, importance, bins = [], [], [], []
    audit = dict(
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        rows=len(raw),
        columns=len(raw.columns),
        missing=int(raw.isna().sum().sum()),
        exact_duplicates=int(raw.duplicated().sum()),
        n_signatures=make_inputs(raw).drop_duplicates().shape[0],
        n_levels=raw[TARGET].nunique(),
        setting_groups=raw[SETTINGS].drop_duplicates().shape[0],
        target_summary=raw[TARGET].describe().to_dict(),
        seed=SEED,
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    # Compare the observed frequencies with two sensitivity checks.
    # "unique" removes repeated rows before splitting. "pair_purge" keeps
    # every test record and excludes matching D1/D4 pairs during training.
    for sample, d in [
        ("raw", raw),
        ("unique", raw.drop_duplicates().reset_index(drop=True)),
        ("pair_purge", raw),
    ]:
        for scheme in (
            ["settings", "usage", "inputs"]
            if sample == "raw"
            else ["settings", "usage"]
        ):
            evaluate(d, sample, scheme, summary, detail, importance, bins)
            print("Completed", sample, scheme, flush=True)
    imp = pd.DataFrame(importance)
    totals = []
    # Figure 5 gives each test record equal weight, so a fold contributes
    # in proportion to its number of held-out observations.
    for (sc, k), a in imp.groupby(["scheme", "feature"]):
        totals.append(
            dict(
                scheme=sc,
                feature=k,
                shap=np.average(a.mean_abs_shap, weights=a.n),
                perm=np.average(a.permutation_mae, weights=a.n),
            )
        )
    for name, rows in [
        ("metrics", summary),
        ("by_fold", detail),
        ("importance", totals),
        ("by_fold_importance", importance),
        ("tails", bins),
    ]:
        pd.DataFrame(rows).to_csv(
            out / (name + ".csv"), encoding="utf-8", index=False, float_format="%.10g"
        )
    matrix = make_inputs(raw).assign(Target=raw[TARGET]).corr()
    matrix.to_csv(out / "correlations.csv", encoding="utf-8", float_format="%.8f")


if __name__ == "__main__":
    # This entry point writes the analysis tables. Use reproduce.py for
    # the complete run, including plots and the checks against the report.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    options = parser.parse_args()
    with threadpool_limits(limits=1):
        run(options.csv, options.out)
