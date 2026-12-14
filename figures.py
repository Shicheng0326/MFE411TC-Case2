"""Draw publication figures from the local case and the outputs of study.py."""

import argparse
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplcache").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from sklearn.tree import DecisionTreeRegressor
from study import (
    pd,
    np,
    load_data,
    make_inputs,
    TARGET,
    FULL,
    SEED,
    model,
    splits,
    threadpool_limits,
    xgb,
)

BLUE = "#006AA6"
NAVY = "#153B56"
TEAL = "#007D77"
RED = "#BE4E29"
GREY = "#647889"
GRID = "#D4DEE5"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.labelpad": 3,
        "axes.labelsize": 8.2,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
    }
)


def save(fig, folder, number):
    """Fixed canvas widths allow column-sized reproduction at 360 dpi."""
    fig.savefig(folder / f"fig{number}.png", dpi=360, facecolor="white", pad_inches=0)
    plt.close(fig)


def distribution(y, out):
    """Plot the pressure histogram with its median and quartiles."""
    # Equal width bins preserve the sparse lower part of the distribution.
    fig, ax = plt.subplots(figsize=(3.55, 1.65))
    fig.subplots_adjust(left=0.15, bottom=0.27, right=0.96, top=0.93)
    vals, edges = np.histogram(y, bins=np.arange(0.10, 0.251, 0.005))
    ax.bar(edges[:-1] + 0.0025, vals, width=0.0047, color=BLUE, linewidth=0)
    ax.set(xlim=(0.10, 0.25), xlabel="Lower feed knife pressure", ylabel="Records")
    ax.set_xticks([0.10, 0.13, 0.16, 0.19, 0.22, 0.25])
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.grid(axis="y")
    ax.text(
        0.05,
        0.88,
        "Median {:.3f}\nMiddle 50%   {:.3f}–{:.3f}".format(
            np.median(y), *np.quantile(y, [0.25, 0.75])
        ),
        transform=ax.transAxes,
        va="top",
    )
    save(fig, out, 1)


def heatmap(out):
    """Show pairwise associations without exporting any individual rows."""
    corr = pd.read_csv(out / "correlations.csv", index_col=0, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(3.55, 2.58))
    fig.subplots_adjust(left=0.115, right=0.97, top=0.89, bottom=0.03)
    colors = LinearSegmentedColormap.from_list(
        "corr", ["#2272AA", "#FFFFFF", "#F4BBB2", "#981F30"]
    )
    # White falls one third of the way along this scale, at zero correlation.
    ax.imshow(corr, aspect="auto", vmin=-0.5, vmax=1, cmap=colors)
    names = FULL + ["Target"]
    ax.set_xticks(range(8), names)
    ax.set_yticks(range(8), names)
    ax.tick_params(length=0, labeltop=True, labelbottom=False, pad=3, labelsize=7.3)
    for s in ax.spines.values():
        s.set_visible(False)
    for (r, c), v in np.ndenumerate(corr.to_numpy()):
        ax.text(
            c,
            r,
            f"{v:.2f}" if r != c else "1",
            ha="center",
            va="center",
            fontsize=7.1,
            color="white" if v > 0.735 or v < -0.32 else "#182D3C",
            weight="bold" if c == 7 else "regular",
        )
    save(fig, out, 2)


def shallow_tree(x, y, out):
    """Fit a descriptive depth-two tree. It is never scored as a validation fit."""
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=80, random_state=SEED)
    tree.fit(x, y)
    t = tree.tree_
    fig, ax = plt.subplots(figsize=(3.55, 1.82))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def draw(i, low, high, level):
        """Centre the node and give each child half the available width."""
        cx = (low + high) / 2
        cy = [0.855, 0.495, 0.128][level]
        leaf = t.children_left[i] < 0
        if not leaf:
            for side, j, a, b in [
                ("Yes", t.children_left[i], low, cx),
                ("No", t.children_right[i], cx, high),
            ]:
                end = (a + b) / 2
                ax.plot([cx, end], [cy, cy - 0.36], lw=0.95, c="#7395AA", zorder=0)
                if not level:
                    ax.text(
                        end, cy - 0.115, side, fontsize=7.3, ha="center", va="center"
                    )
                draw(j, a, b, level + 1)
        # Internal nodes show the decision rule. Leaves show mean pressure.
        value = (
            f"{t.value[i, 0, 0]:.4f}"
            if leaf
            else f"{FULL[t.feature[i]]} ≤ {t.threshold[i]:.4f}"
        )
        ax.text(
            cx,
            cy,
            value + f"\nn = {t.n_node_samples[i]:,}",
            fontsize=7.3,
            va="center",
            ha="center",
            linespacing=1.1,
            color=NAVY if leaf else "white",
            bbox=dict(
                boxstyle="round,pad=.33", fc="#DCEFF3" if leaf else BLUE, ec="none"
            ),
        )

    draw(0, 0, 1, 0)
    save(fig, out, 3)


def bars(out):
    """Compare the seven setting-specific errors and show each test size."""
    f = pd.read_csv(out / "by_fold.csv", encoding="utf-8")
    # The seven settings have distinct test sizes, so n can label each row.
    z = f.query("sample=='raw' and scheme=='settings'").pivot(
        index="n", columns="model", values="mae"
    )
    z = z.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(3.55, 2.22))
    fig.subplots_adjust(left=0.16, right=0.965, bottom=0.205, top=0.825)
    yy = np.arange(len(z))
    for name, c, marker, label in [
        ("RF", GREY, "s", "Forest"),
        ("XGB", BLUE, "o", "XGB 7"),
        ("XGB_pair", RED, "^", "XGB 2"),
    ]:
        ax.scatter(
            z[name] * 1000,
            yy + {"RF": -0.18, "XGB": 0, "XGB_pair": 0.18}[name],
            s=20,
            c=c,
            marker=marker,
            edgecolor="white",
            linewidth=0.4,
            label=label,
            zorder=3,
        )
    # The line spans the three model errors for one setting.
    for j, (_, r) in enumerate(z.iterrows()):
        v = r[["RF", "XGB", "XGB_pair"]] * 1000
        ax.hlines(j, v.min(), v.max(), color=GREY, lw=1.0)
    ax.set_yticks(yy, [f"{n:,}" for n in z.index])
    ax.set_xticks(range(0, 11, 2))
    ax.set(xlim=(0, 10.45), ylim=(6.55, -0.55), xlabel="Mean absolute error × 1,000")
    ax.grid(axis="x")
    ax.text(-0.15, 1.045, "n", transform=ax.transAxes, weight="bold")
    ax.legend(
        ncol=3,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        handletextpad=0.15,
        columnspacing=0.85,
        fontsize=7.5,
    )
    save(fig, out, 4)


def attribution(out):
    """Compare individual signals in both panels using the same SHAP order."""
    imp = pd.read_csv(out / "importance.csv", encoding="utf-8")
    # The joint D1+D4 permutation has no individual SHAP value.
    imp = imp.query("scheme=='settings'").dropna().sort_values("shap")
    fig, axs = plt.subplots(1, 2, figsize=(3.55, 2.05), sharey=True)
    fig.subplots_adjust(left=0.093, bottom=0.17, right=0.985, top=0.83, wspace=0.18)
    for ax, var, title in zip(axs, ["shap", "perm"], ["Mean |SHAP|", "MAE increase"]):
        values = imp[var].to_numpy() * 1000
        ax.barh(imp.feature, values, color=BLUE if var == "shap" else TEAL, height=0.67)
        ax.set_xlim(0, values.max() * 1.42)
        for i, v in enumerate(values):
            ax.text(
                v + values.max() * 0.03,
                i,
                f"{v:.2f}",
                ha="left",
                va="center",
                fontsize=7,
            )
        ax.set_title(title, fontsize=8.2, weight="bold", color=NAVY, pad=5)
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="y", length=0)
    save(fig, out, 5)


def dependence(d, x, y, out):
    """Summarise out-of-fold dependence by quantile bins, suppressing tiny bins."""
    values = np.zeros_like(x.to_numpy())
    preds = np.zeros(len(d))
    # Each record gets its estimate and contributions from the same held-out fold.
    for _, tr, te, _ in splits(d, x, "settings"):
        m = model("XGB").fit(x.to_numpy()[tr], y[tr])
        shap = m.get_booster().predict(
            xgb.DMatrix(x.to_numpy()[te], nthread=1), pred_contribs=True
        )
        # XGBoost reserves the last column for the baseline prediction.
        values[te] = shap[:, :-1]
        preds[te] = m.predict(x.to_numpy()[te])
    fig, axs = plt.subplots(1, 2, figsize=(3.55, 1.83), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.975, bottom=0.24, top=0.84, wspace=0.29)
    for ax, code in zip(axs, ["I2", "D1"]):
        frame = pd.DataFrame(
            dict(reading=x[code], effect=values[:, FULL.index(code)] * 1000)
        )
        # Tied readings can put several quantile boundaries at the same value.
        groups = frame.groupby(
            pd.qcut(frame.reading, 12, duplicates="drop"), observed=True
        )
        a = groups.median()
        keep = groups.size() >= 30
        # Bin centres are displayed, preventing individual records from appearing.
        ax.axhline(0, c=GREY, lw=0.75, ls="--")
        ax.vlines(
            a.reading[keep],
            groups.effect.quantile(0.25)[keep],
            groups.effect.quantile(0.75)[keep],
            color="#7DBCD6",
            lw=3.8,
        )
        ax.scatter(a.reading[keep], a.effect[keep], color=BLUE, s=12, zorder=3)
        ax.set_xlabel(code + " pressure")
        ax.set_xticks([0.12, 0.15, 0.18] if code == "I2" else [0.17, 0.19, 0.22])
        ax.grid(axis="y")
    fig.text(0.14, 0.917, "SHAP contribution × 1,000", fontsize=8.2, weight="bold")
    save(fig, out, 6)
    # Compare observed and estimated values using grouped, not individual, data.
    tab = pd.DataFrame({"obs": y, "pred": preds})
    g = tab.groupby(pd.qcut(y, 20, duplicates="drop"), observed=True)
    a = g.mean()[g.size() >= 30]
    fig, ax = plt.subplots(figsize=(3.55, 1.96))
    fig.subplots_adjust(left=0.157, right=0.968, bottom=0.237, top=0.965)
    # Points above the diagonal indicate overestimation within a pressure bin.
    ax.plot([0.14, 0.25], [0.14, 0.25], color=GREY, lw=1, ls="--")
    ax.scatter(a.obs, a.pred, color=BLUE, s=21, ec="white", lw=0.4, zorder=4)
    ax.set(
        xlim=(0.14, 0.25),
        ylim=(0.14, 0.25),
        xlabel="Mean recorded pressure",
        ylabel="Mean estimate",
    )
    ax.set_xticks([0.14, 0.16, 0.18, 0.20, 0.22, 0.24])
    ax.set_yticks([0.14, 0.16, 0.18, 0.20, 0.22, 0.24])
    ax.grid()
    save(fig, out, 7)


def draw(source, out):
    """Build the seven figures from aggregate statistics and validation fits."""
    d = load_data(source)
    x = make_inputs(d)
    y = d[TARGET].to_numpy()
    distribution(y, out)
    heatmap(out)
    shallow_tree(x, y, out)
    bars(out)
    attribution(out)
    dependence(d, x, y, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        draw(args.csv, args.out)
