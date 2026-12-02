"""Regenerate every figure and data table in the paper from the run records.

All figures are drawn with matplotlib from measured values. Nothing here is a
generative image and no number is typed by hand. Figures whose inputs are missing
are skipped with a message rather than silently producing an empty panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper"))

from arlora.data import TASKS  # noqa: E402
from results_facade import Results  # noqa: E402

KINDS = ["Wq", "Wk", "Wv", "Wo", "Wf1", "Wf2"]
TASK_ORDER = ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]
R_REF = 8  # the rank every method is budget-matched at
PRETTY = {
    "cb": "CB", "rte": "RTE", "mrpc": "MRPC", "stsb": "STS-B",
    "cola": "CoLA", "wic": "WiC", "boolq": "BoolQ", "sst2": "SST-2",
}
METHOD_LABEL = {"lora": "LoRA", "adalora": "AdaLoRA", "arlora": "AR-LoRA (ours)", "full": "Full FT"}
METRIC_LABEL = {
    "accuracy": "Accuracy", "f1": "F1", "f1_macro": "Macro-F1",
    "matthews": "MCC", "pearson": "Pearson r",
}
COLORS = {"lora": "#4C72B0", "adalora": "#DD8452", "arlora": "#55A868", "full": "#8172B3"}

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


class Context:
    def __init__(self, results: Path, figures: Path, tables: Path):
        self.results = results
        self.figures = figures
        self.tables = tables
        figures.mkdir(parents=True, exist_ok=True)
        tables.mkdir(parents=True, exist_ok=True)
        # The manuscript reads its numbers through the facade. Figures read the
        # same object so that a run the tables exclude cannot reappear in a plot.
        facade = Results(results)
        self.runs = None if facade.df.empty else facade.df
        self.probes = {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((results / "probe").glob("*.json"))
        }

    def core(self) -> pd.DataFrame | None:
        """Every untagged full-data run, matching the facade's `core` exactly.

        Collapsed runs are kept here because they are still honest measurements
        of what a run cost: it occupied the GPU for its full schedule whether or
        not it learned anything. Only their scores are meaningless, so the score
        figures draw from `scored` instead.
        """
        if self.runs is None:
            return None
        df = self.runs
        return df[(df.tag.isna() | (df.tag == "")) & df.train_n.isna() & (~df.diverged)]

    def scored(self) -> pd.DataFrame | None:
        """Core runs whose metric means something.

        A collapsed run sits exactly on the constant-prediction score, so leaving
        it in widens a box or drags a point toward a number the method never
        produced, and the figure then contradicts the table beside it.
        """
        core = self.core()
        return core if core is None or core.empty else core[~core.collapsed]

    def matched(self) -> pd.DataFrame | None:
        """Core runs at the reference rank only, matching the manuscript's tables.

        The rank sweep adds fixed-rank LoRA at r in {2, 4, 16}. Pooling those into
        a per-method cost bar describes a baseline that was never run: it reports
        LoRA's adapter size as a mean over four ranks, with an error bar wide
        enough to span AdaLoRA, and so contradicts the table beside it.
        """
        core = self.core()
        return core if core is None or core.empty else core[core.r_ref == R_REF]

    def save(self, fig, name: str) -> Path:
        path = self.figures / name
        fig.savefig(path)
        plt.close(fig)
        print(f"  wrote {path}")
        return path


# --------------------------------------------------------------------------- #
# Figure 1: methodology workflow
# --------------------------------------------------------------------------- #
def fig_workflow(ctx: Context):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, fontsize=8.0):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.10", linewidth=1.0,
                edgecolor="#333333", facecolor=fc,
            )
        )
        # No wrap=True: it breaks lines inside $...$ and mathtext then renders literally.
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
                linespacing=1.6)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                            linewidth=1.0, color="#333333")
        )

    box(0.3, 5.9, 2.5, 1.0, "Pre-trained encoder\n$W_0^{(i)}$, $i=1..N$", "#E8EEF7")
    box(3.6, 5.9, 2.7, 1.0, "Task data\n(GLUE / SuperGLUE)", "#E8EEF7")

    box(0.3, 4.0, 5.9, 1.4,
        "Stage 1   Gradient probe (one-shot, before training)\n"
        "warm up the head, freeze everything, accumulate\n"
        r"$G_i=\frac{1}{N_b}\sum_b \partial\mathcal{L}_b/\partial W_0^{(i)}$",
        "#DCEAD9")
    box(6.9, 4.0, 2.8, 1.4,
        "Spectral entropy\n"
        r"$\rho_i=\exp(-\sum_k p_k \log p_k)$" "\n"
        r"$p_k=\sigma_k/\sum_j \sigma_j$",
        "#DCEAD9")

    box(0.3, 2.1, 5.9, 1.4,
        "Stage 2   Budget-constrained water-filling\n"
        r"$r_i^*=\kappa\rho_i$, clipped to $[r_{\min},\,r_{\max}]$" "\n"
        r"budget held fixed: $\sum_i c_i r_i=\sum_i c_i r_{\mathrm{ref}}$",
        "#F7E8D8")
    box(6.9, 2.1, 2.8, 1.4, "Rank floor $r_{\\min}\\geq 2$\nno module can collapse", "#F7E8D8")

    box(0.3, 0.3, 4.3, 1.2, "Inject via PEFT rank_pattern\nper-module $r_i$, $\\alpha_i\\propto r_i$", "#EDE4F3")
    box(5.3, 0.3, 4.4, 1.2, "Stage 3  Standard LoRA training\nno allocator, no SVD, no orth. penalty", "#EDE4F3")

    arrow(1.55, 5.9, 1.55, 5.4)
    arrow(4.95, 5.9, 3.6, 5.4)
    arrow(6.2, 4.7, 6.9, 4.7)
    arrow(8.3, 4.0, 8.3, 3.5)
    arrow(6.9, 2.8, 6.2, 2.8)
    arrow(3.2, 2.1, 2.45, 1.5)
    arrow(4.6, 0.9, 5.3, 0.9)

    ax.text(5.0, 7.1, "AR-LoRA: one-shot spectral rank allocation",
            ha="center", va="center", fontsize=10.5, fontweight="bold")
    return ctx.save(fig, "fig1_workflow.png")


# --------------------------------------------------------------------------- #
# Figure 2: measured effective rank, the motivation
# --------------------------------------------------------------------------- #
def fig_erank_profile(ctx: Context):
    if not ctx.probes:
        print("  [skip] fig2: no probe records")
        return None
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))

    key = next(iter(ctx.probes))
    rec = ctx.probes[key]
    mods = rec["modules"]
    n_layers = max(m["layer"] for m in mods) + 1

    ax = axes[0]
    for kind in KINDS:
        xs = [m["layer"] for m in mods if m["kind"] == kind]
        ys = [m["erank"] for m in mods if m["kind"] == kind]
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], marker="o", ms=3, lw=1.2, label=kind)
    ax.set_xlabel("Encoder layer")
    ax.set_ylabel(r"Effective rank $\rho_i$ of $G_i$")
    ax.set_title(f"(a) Gradient effective rank ({PRETTY.get(rec['task'], rec['task'])})")
    ax.legend(fontsize=6.5, ncol=2, frameon=False)

    ax = axes[1]
    for m in mods[:: max(1, len(mods) // 14)]:
        s = np.array(m["spectrum"], dtype=float)
        if s.size == 0 or s[0] <= 0:
            continue
        ax.semilogy(s / s[0], lw=0.8, alpha=0.75)
    ax.set_xlabel("Singular value index $k$")
    ax.set_ylabel(r"$\sigma_k/\sigma_1$")
    ax.set_title("(b) Normalised gradient spectra")

    ax = axes[2]
    er = np.array([m["erank"] for m in mods])
    sens = np.array([m["sensitivity"] for m in mods])
    ax.scatter(sens, er, s=14, c=[m["layer"] for m in mods], cmap="viridis")
    corr = np.corrcoef(np.log10(sens + 1e-20), er)[0, 1]
    ax.set_xscale("log")
    ax.set_xlabel(r"Sensitivity  $\overline{|W\odot G|}$")
    ax.set_ylabel(r"Effective rank $\rho_i$")
    ax.set_title(f"(c) The two signals disagree (r={corr:.2f})")

    fig.tight_layout()
    return ctx.save(fig, "fig2_erank_profile.png")


# --------------------------------------------------------------------------- #
# Figure 3: allocation heat map
# --------------------------------------------------------------------------- #
def fig_allocation(ctx: Context):
    if not ctx.probes:
        print("  [skip] fig3: no probe records")
        return None
    items = list(ctx.probes.items())[:3]
    fig, axes = plt.subplots(1, len(items), figsize=(3.6 * len(items), 3.1), squeeze=False)
    for ax, (key, rec) in zip(axes[0], items):
        mods = rec["modules"]
        n_layers = max(m["layer"] for m in mods) + 1
        grid = np.full((len(KINDS), n_layers), np.nan)
        for m in mods:
            grid[KINDS.index(m["kind"]), m["layer"]] = m["rank"]
        im = ax.imshow(grid, aspect="auto", cmap="RdYlBu_r", origin="lower")
        ax.set_yticks(range(len(KINDS)), KINDS, fontsize=8)
        ax.set_xlabel("Encoder layer")
        ax.set_title(f"{PRETTY.get(rec['task'], rec['task'])}  (budget = LoRA $r$=8)", fontsize=8.5)
        # RdYlBu_r runs dark at both ends, so a single ink colour is unreadable
        # on either the lowest or the highest ranks. Pick per cell against the
        # luminance of the colour the cell was actually given.
        norm = im.norm
        for i in range(len(KINDS)):
            for j in range(n_layers):
                if np.isnan(grid[i, j]):
                    continue
                r, g, b, _ = im.cmap(norm(grid[i, j]))
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax.text(j, i, f"{int(grid[i, j])}", ha="center", va="center",
                        fontsize=7, fontweight="bold",
                        color="white" if lum < 0.55 else "black")
        fig.colorbar(im, ax=ax, label="allocated rank", fraction=0.046)
    fig.tight_layout()
    return ctx.save(fig, "fig3_allocation.png")


# --------------------------------------------------------------------------- #
# Figure 4: low-data robustness, the headline result
# --------------------------------------------------------------------------- #
def fig_budget(ctx: Context):
    if ctx.runs is None:
        print("  [skip] fig4: no runs")
        return None
    df = ctx.runs[ctx.runs.train_n.notna()]
    if df.empty:
        print("  [skip] fig4: no low-budget runs")
        return None
    tasks = [t for t in TASK_ORDER if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.0), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        sub = df[df.task == task]
        for method in ["lora", "adalora", "arlora"]:
            m = sub[sub.method == method]
            if m.empty:
                continue
            g = m.groupby("train_n")["primary"]
            xs = np.array(sorted(g.groups))
            mu = g.mean().reindex(xs).to_numpy() * 100
            sd = g.std().reindex(xs).fillna(0).to_numpy() * 100
            ax.plot(xs, mu, marker="o", ms=4, lw=1.4, color=COLORS[method], label=METHOD_LABEL[method])
            ax.fill_between(xs, mu - sd, mu + sd, color=COLORS[method], alpha=0.16)
        # A log axis is right for budgets that double, but its default decade
        # labelling writes the four sizes as 3x10^2 and 6x10^2. Label the sizes
        # that were actually run instead.
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(x):,}" for x in xs])
        ax.minorticks_off()
        ax.set_xlabel("Training examples")
        ax.set_ylabel(f"{METRIC_LABEL.get(TASKS[task].metric, TASKS[task].metric)} (%)")
        ax.set_title(PRETTY.get(task, task))
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return ctx.save(fig, "fig4_low_budget.png")


# --------------------------------------------------------------------------- #
# Figure 5: accuracy against parameter budget
# --------------------------------------------------------------------------- #
def fig_pareto(ctx: Context):
    core = ctx.scored()
    if core is None or core.empty:
        print("  [skip] fig5: no core runs")
        return None
    tasks = [t for t in TASK_ORDER if t in set(core.task)]
    # Seven panels on one row compress each to about an inch, which shrinks the
    # tick labels past legibility once the figure is scaled into the column.
    # A grid keeps every panel square, and the spare cell holds the legend.
    ncols = 4
    nrows = -(-len(tasks) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.85 * ncols, 2.65 * nrows),
                             squeeze=False)
    flat = axes.flatten()
    handles: list = []
    for ax, task in zip(flat, tasks):
        sub = core[core.task == task]
        for method in ["lora", "adalora", "arlora"]:
            m = sub[sub.method == method]
            if m.empty:
                continue
            g = m.groupby("adapter_params")["primary"]
            line = ax.errorbar(
                np.array(sorted(g.groups)) / 1e6,
                g.mean().to_numpy() * 100,
                yerr=g.std().fillna(0).to_numpy() * 100,
                marker="o", ms=5, lw=1.6, capsize=3,
                color=COLORS[method], label=METHOD_LABEL[method],
            )
            if len(handles) < 3:
                handles.append(line)
        ax.set_xlabel("Adapter params (M)", fontsize=9)
        metric = TASKS[task].metric
        ax.set_ylabel(f"{METRIC_LABEL.get(metric, metric)} (%)", fontsize=9)
        ax.set_title(PRETTY.get(task, task), fontsize=10.5, fontweight="bold")
        ax.tick_params(labelsize=8.5)
    for ax in flat[len(tasks):]:
        ax.axis("off")
    legend_ax = flat[len(tasks)] if len(tasks) < len(flat) else flat[0]
    legend_ax.legend(handles, [METHOD_LABEL[m] for m in ["lora", "adalora", "arlora"]],
                     fontsize=10, frameon=False, loc="center")
    fig.tight_layout()
    return ctx.save(fig, "fig5_pareto.png")


# --------------------------------------------------------------------------- #
# Figure 6: training cost
# --------------------------------------------------------------------------- #
def fig_cost(ctx: Context):
    core = ctx.matched()
    if core is None or core.empty:
        print("  [skip] fig6: no core runs")
        return None
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9))
    methods = [m for m in ["lora", "adalora", "arlora"] if m in set(core.method)]

    rel = core.copy()
    rel["total_seconds"] = rel.train_seconds + rel.probe_seconds.fillna(0)
    # Cost is compared within a task and then averaged. Pooling raw seconds or
    # megabytes across tasks of very different sizes buries the method effect
    # under task-to-task spread, so the bars would differ while their error bars
    # covered everything.
    for col, src in (("rel_time", "total_seconds"), ("rel_mem", "peak_memory_mb")):
        base = rel[rel.method == "lora"].groupby("task")[src].mean()
        rel[col] = rel.apply(lambda r, s=src: getattr(r, s) / base.get(r.task, np.nan), axis=1)

    for ax, (col, label, scale) in zip(
        axes,
        [("rel_time", "Training time\n(relative to LoRA)", 1.0),
         ("rel_mem", "Peak GPU memory\n(relative to LoRA)", 1.0),
         ("adapter_params", "Adapter parameters (M)", 1e-6)],
    ):
        vals = [rel[rel.method == m][col].dropna() * scale for m in methods]
        ax.bar(
            range(len(methods)),
            [v.mean() for v in vals],
            yerr=[v.std() for v in vals],
            color=[COLORS[m] for m in methods], capsize=3, width=0.6,
        )
        ax.set_xticks(range(len(methods)), [METHOD_LABEL[m].replace(" (ours)", "") for m in methods],
                      fontsize=7.5)
        ax.set_ylabel(label, fontsize=8)
        if col.startswith("rel_"):
            ax.axhline(1.0, color="#888888", ls="--", lw=0.8)
    fig.tight_layout()
    return ctx.save(fig, "fig6_cost.png")


# --------------------------------------------------------------------------- #
# Figure 7: seed dispersion
# --------------------------------------------------------------------------- #
def fig_variance(ctx: Context):
    core = ctx.scored()
    if core is None or core.empty:
        print("  [skip] fig7: no core runs")
        return None
    tasks = [t for t in TASK_ORDER if t in set(core.task)]
    methods = [m for m in ["lora", "adalora", "arlora"] if m in set(core.method)]
    fig, ax = plt.subplots(figsize=(1.35 * len(tasks) + 2.0, 4.2))
    width = 0.8 / len(methods)
    for i, method in enumerate(methods):
        data, pos = [], []
        for j, task in enumerate(tasks):
            vals = core[(core.task == task) & (core.method == method)]["primary"].to_numpy() * 100
            if vals.size:
                data.append(vals)
                pos.append(j + (i - (len(methods) - 1) / 2) * width)
        if not data:
            continue
        bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True,
                        medianprops={"color": "black", "lw": 1.0}, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[method])
            patch.set_alpha(0.75)
    ax.set_xticks(range(len(tasks)), [PRETTY.get(t, t) for t in tasks], fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("Primary metric (%)", fontsize=10)
    ax.set_title("Spread over seeds (runs that collapsed to a constant prediction excluded)",
                 fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m], alpha=0.75) for m in methods]
    ax.legend(handles, [METHOD_LABEL[m] for m in methods], fontsize=9, frameon=False,
              ncol=3, loc="lower center")
    fig.tight_layout()
    return ctx.save(fig, "fig7_variance.png")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def table_dataset_stats(ctx: Context):
    rows = []
    for name in TASK_ORDER:
        spec = TASKS[name]
        rows.append(
            {
                "Task": PRETTY.get(name, name),
                "Benchmark": "GLUE" if spec.benchmark == "glue" else "SuperGLUE",
                "Classes": "regression" if spec.is_regression else spec.num_labels,
                "Metric": spec.metric,
                "Max tokens": spec.max_length,
                "Epochs": spec.epochs,
                "Batch": spec.batch_size,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(ctx.tables / "table_datasets.csv", index=False)
    print(f"  wrote {ctx.tables / 'table_datasets.csv'}")
    return df


def table_main(ctx: Context):
    core = ctx.core()
    if core is None or core.empty:
        print("  [skip] main table: no core runs")
        return None
    rows = []
    for task in [t for t in TASK_ORDER if t in set(core.task)]:
        row = {"Task": PRETTY.get(task, task), "Metric": TASKS[task].metric}
        for method in ["lora", "adalora", "arlora"]:
            v = core[(core.task == task) & (core.method == method) & (core.r_ref == 8)]["primary"]
            row[METHOD_LABEL[method]] = (
                f"{v.mean() * 100:.2f} ({v.std() * 100:.2f})" if len(v) else "-"
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ctx.tables / "table_main.csv", index=False)
    print(f"  wrote {ctx.tables / 'table_main.csv'}")
    return df


def table_ablation(ctx: Context):
    if ctx.runs is None:
        return None
    df = ctx.runs[ctx.runs.tag.notna() & (ctx.runs.tag != "") & (ctx.runs.tag != "smoke")]
    if df.empty:
        print("  [skip] ablation table: no ablation runs")
        return None
    out = (
        df.groupby(["tag", "task"])["primary"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .pivot(index="tag", columns="task", values="mean")
        * 100
    )
    out.to_csv(ctx.tables / "table_ablation.csv")
    print(f"  wrote {ctx.tables / 'table_ablation.csv'}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="paper/tables")
    args = ap.parse_args()

    ctx = Context(Path(args.results), Path(args.figures), Path(args.tables))
    print("Figures:")
    for fn in [fig_workflow, fig_erank_profile, fig_allocation, fig_budget,
               fig_pareto, fig_cost, fig_variance]:
        try:
            fn(ctx)
        except Exception as exc:  # noqa: BLE001 - one bad figure must not block the rest
            print(f"  [fail] {fn.__name__}: {type(exc).__name__}: {exc}")
    print("Tables:")
    for fn in [table_dataset_stats, table_main, table_ablation]:
        try:
            fn(ctx)
        except Exception as exc:  # noqa: BLE001
            print(f"  [fail] {fn.__name__}: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
