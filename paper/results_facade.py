"""Read-only view over the experiment outputs used by the manuscript builder.

Every sentence of the Results section is generated from these accessors. If a run
is missing, the accessor reports it as missing rather than returning a plausible
number, so the manuscript can never contain a value that was not measured.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arlora.data import TASKS  # noqa: E402
from arlora.stats import compare  # noqa: E402

TASK_ORDER = ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]
PRETTY = {
    "cb": "CB", "rte": "RTE", "mrpc": "MRPC", "stsb": "STS-B",
    "cola": "CoLA", "wic": "WiC", "boolq": "BoolQ",
}
METRIC_LABEL = {
    "accuracy": "Acc.", "f1": "F1", "f1_macro": "Macro-F1",
    "matthews": "MCC", "pearson": "Pearson r",
}
METHOD_LABEL = {"lora": "LoRA", "adalora": "AdaLoRA", "arlora": "AR-LoRA"}
MISSING = "n/a"
# The rank every method is budget-matched at; the sweep varies it for the baseline.
R_REF = 8
# How close to the constant-prediction score counts as having learned nothing. The
# failures land exactly on it, so this only has to survive float round-trips.
COLLAPSE_TOL = 1e-3


@dataclass
class Missing:
    what: str

    def __str__(self) -> str:
        return MISSING


class Results:
    def __init__(self, results_dir: Path):
        self.dir = results_dir
        self.gaps: list[str] = []
        csv = results_dir / "all_runs.csv"
        self.df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
        if self.df.empty:
            self.gaps.append("results/all_runs.csv is empty or absent")
        else:
            for col in ("tag", "train_n", "diverged"):
                if col not in self.df:
                    self.df[col] = np.nan
            self.df["tag"] = self.df["tag"].fillna("")
        self.probes = {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((results_dir / "probe").glob("*.json"))
        }
        base = results_dir / "majority_baselines.json"
        self.baselines = json.loads(base.read_text(encoding="utf-8")) if base.exists() else {}
        if not self.df.empty:
            self.df["collapsed"] = [self._is_collapsed(r) for r in self.df.itertuples()]

    def _is_collapsed(self, row) -> bool:
        """True when a run scored what a constant prediction would score.

        A run that fails to learn does not land on a random score, it lands on the
        best constant prediction, so every failed seed returns the identical number.
        Averaged in with runs that did learn, those numbers do not add noise, they
        move the mean toward a baseline that has nothing to do with the method.
        """
        ref = self.baselines.get(getattr(row, "task", ""))
        if not ref or not np.isfinite(getattr(row, "primary", np.nan)):
            return False
        return abs(float(row.primary) - float(ref["primary"])) < COLLAPSE_TOL

    def collapse_counts(self, task: str, method: str) -> tuple[int, int]:
        """Collapsed and total runs for one cell of the main table."""
        d = self.matched
        if d.empty:
            return 0, 0
        sub = d[(d.task == task) & (d.method == method)]
        return int(sub.collapsed.sum()), int(len(sub))

    def mean_with_collapsed(self, task: str, method: str) -> float:
        """The mean a reader would get by not excluding collapsed runs."""
        d = self.matched
        sub = d[(d.task == task) & (d.method == method)] if not d.empty else d
        return float(sub["primary"].mean() * 100) if not sub.empty else float("nan")

    def collapse_table(self) -> list[tuple[str, str, int, int]]:
        rows = []
        for task in self.tasks_present():
            for method in ("lora", "adalora", "arlora"):
                n_bad, n = self.collapse_counts(task, method)
                if n_bad:
                    rows.append((task, method, n_bad, n))
        return rows

    # ---------------------------------------------------------------- slices
    @property
    def core(self) -> pd.DataFrame:
        """Every untagged full-data run, at any rank: this is what the sweep feeds."""
        if self.df.empty:
            return self.df
        d = self.df
        return d[(d.tag == "") & d.train_n.isna() & (~d.diverged.fillna(False))]

    @property
    def matched(self) -> pd.DataFrame:
        """The budget-matched comparison only, at the reference rank.

        The rank sweep contributes extra fixed-rank LoRA runs at r in {2, 4, 16}.
        They belong in `core`, which is where the tuned baseline is chosen from,
        but averaging cost or parameter counts over them would describe a LoRA
        that is not the one AR-LoRA is matched against: a mean over four ranks
        understates the r=8 baseline and makes the comparison meaningless.
        """
        d = self.core
        return d if d.empty else d[d.r_ref == R_REF]

    def tasks_present(self) -> list[str]:
        if self.core.empty:
            return []
        return [t for t in TASK_ORDER if t in set(self.core.task)]

    def seeded(self, task: str, method: str, r_ref: int = 8) -> pd.DataFrame:
        """Surviving runs for one cell, indexed by seed and ordered.

        Collapsed runs are dropped here rather than at the point of averaging so
        that every statistic in the paper - means, paired tests, figures - sees the
        same set of runs and cannot disagree about which ones count.
        """
        d = self.core
        if d.empty:
            return d
        sub = d[(d.task == task) & (d.method == method) & (d.r_ref == r_ref)]
        return sub[~sub.collapsed].sort_values("seed")

    def cell(self, task: str, method: str, r_ref: int = 8) -> np.ndarray:
        sub = self.seeded(task, method, r_ref)
        return np.array([]) if sub.empty else sub["primary"].to_numpy() * 100

    def mean_std(self, task: str, method: str, r_ref: int = 8) -> tuple[float, float, int]:
        v = self.cell(task, method, r_ref)
        if v.size == 0:
            return float("nan"), float("nan"), 0
        return float(v.mean()), float(v.std(ddof=0)), int(v.size)

    def fmt(self, task: str, method: str, r_ref: int = 8) -> str:
        m, s, n = self.mean_std(task, method, r_ref)
        if n == 0:
            self.gaps.append(f"no runs for {task}/{method}/r={r_ref}")
            return MISSING
        n_bad, _ = self.collapse_counts(task, method)
        # The reader has to be able to see that a cell rests on fewer seeds than the
        # others, and why, without hunting for it in the caption.
        return f"{m:.2f} ({s:.2f})" + (f" [{n_bad}c]" if n_bad else "")

    # ------------------------------------------------------------- baselines
    def best_fixed_rank(self, task: str) -> tuple[int, float] | None:
        """Best fixed-rank LoRA for a task across every rank that was run."""
        d = self.core
        if d.empty:
            return None
        # Collapsed runs are excluded here for the same reason they are excluded
        # from the main table. Leaving them in would make the tuned baseline for
        # a task disagree with the r=8 column of that same task, and would credit
        # the proposed method with a gain over a number no method produced.
        lora = d[(d.task == task) & (d.method == "lora") & (~d.collapsed)]
        if lora.empty:
            return None
        per_rank = lora.groupby("r_ref")["primary"].mean() * 100
        r = int(per_rank.idxmax())
        return r, float(per_rank.max())

    def ranks_swept(self) -> list[int]:
        d = self.core
        if d.empty:
            return []
        return sorted(int(r) for r in d[d.method == "lora"].r_ref.unique())

    # ---------------------------------------------------------- significance
    def test(self, task: str, a: str = "arlora", b: str = "lora"):
        """Paired comparison over the seeds both methods completed without collapsing.

        Truncating two lists to a common length would pair seed 1 of one method
        with seed 3 of the other once a run is dropped, which silently destroys
        the pairing the test depends on. Intersecting on seed keeps it.
        """
        sa = self.seeded(task, a).set_index("seed")["primary"]
        sb = self.seeded(task, b).set_index("seed")["primary"]
        shared = sa.index.intersection(sb.index)
        if len(shared) < 3:
            return None
        return compare(sa[shared].to_numpy() * 100, sb[shared].to_numpy() * 100)

    def win_loss(self, a: str = "arlora", b: str = "lora") -> tuple[int, int, int]:
        wins = losses = ties = 0
        for task in self.tasks_present():
            ma, _, na = self.mean_std(task, a)
            mb, _, nb = self.mean_std(task, b)
            if na == 0 or nb == 0:
                continue
            if ma > mb:
                wins += 1
            elif ma < mb:
                losses += 1
            else:
                ties += 1
        return wins, losses, ties

    def average_delta(self, a: str = "arlora", b: str = "lora") -> float:
        deltas = []
        for task in self.tasks_present():
            ma, _, na = self.mean_std(task, a)
            mb, _, nb = self.mean_std(task, b)
            if na and nb:
                deltas.append(ma - mb)
        return float(np.mean(deltas)) if deltas else float("nan")

    # ----------------------------------------------------------------- costs
    def cost(self, method: str) -> dict[str, float]:
        d = self.matched
        if d.empty:
            return {}
        sub = d[d.method == method]
        if sub.empty:
            return {}
        return {
            "train_s": float(sub.train_seconds.mean()),
            "probe_s": float(sub.probe_seconds.fillna(0).mean()),
            "total_s": float((sub.train_seconds + sub.probe_seconds.fillna(0)).mean()),
            "memory_mb": float(sub.peak_memory_mb.mean()),
            "params": float(sub.adapter_params.mean()),
        }

    def total_gpu_hours(self) -> float:
        """Compute actually spent across every recorded run, for the ethics statement."""
        if self.df.empty:
            return float("nan")
        total = (self.df.train_seconds.fillna(0) + self.df.probe_seconds.fillna(0)).sum()
        return float(total) / 3600.0

    def n_runs(self) -> int:
        return int(len(self.df))

    def _ratio_vs_lora(self, method: str, column: str) -> float:
        d = self.matched
        if d.empty:
            return float("nan")
        d = d.copy()
        d["total"] = d.train_seconds + d.probe_seconds.fillna(0)
        base = d[d.method == "lora"].groupby("task")[column].mean()
        sub = d[d.method == method].groupby("task")[column].mean()
        shared = base.index.intersection(sub.index)
        if shared.empty:
            return float("nan")
        return float((sub[shared] / base[shared]).mean())

    def relative_overhead(self, method: str) -> float:
        """Mean per-task wall-clock ratio against LoRA, probe included."""
        return self._ratio_vs_lora(method, "total")

    def training_only_overhead(self, method: str) -> float:
        """Ratio of the training phase alone, which is what a per-step allocator costs.

        Reporting this separately matters: AR-LoRA's probe is a fixed one-off, so
        folding it into a single ratio understates how cheap its training is and
        hides that the cost shrinks as training lengthens.
        """
        return self._ratio_vs_lora(method, "train_seconds")

    def probe_share(self) -> float:
        """Probe time as a fraction of AR-LoRA's own training time."""
        d = self.matched
        sub = d[d.method == "arlora"] if not d.empty else d
        if sub.empty or not sub.train_seconds.sum():
            return float("nan")
        return float(sub.probe_seconds.fillna(0).sum() / sub.train_seconds.sum())

    def adapter_param_ratio(self, method: str) -> float:
        """Trainable adapter parameters against LoRA's, at the same final budget."""
        return self._ratio_vs_lora(method, "adapter_params")

    # --------------------------------------------------------- low-data study
    def budget_frame(self) -> pd.DataFrame:
        if self.df.empty:
            return pd.DataFrame()
        return self.df[self.df.train_n.notna()]

    def collapse_events(self, threshold: float = 10.0) -> list[dict]:
        """Low-budget cells where a method falls far below LoRA at the same size."""
        bf = self.budget_frame()
        if bf.empty:
            return []
        out = []
        grouped = bf.groupby(["task", "train_n", "method"])["primary"].mean() * 100
        for (task, n), sub in grouped.groupby(level=[0, 1]):
            flat = sub.droplevel([0, 1])
            if "lora" not in flat:
                continue
            for method in ("adalora", "arlora"):
                if method in flat and flat["lora"] - flat[method] >= threshold:
                    out.append(
                        {
                            "task": task, "train_n": int(n), "method": method,
                            "value": float(flat[method]), "lora": float(flat["lora"]),
                            "delta": float(flat[method] - flat["lora"]),
                        }
                    )
        return out

    def worst_case_gap(self, method: str) -> dict | None:
        """The single worst low-budget shortfall against LoRA, if any."""
        events = [e for e in self.collapse_events(threshold=0.0) if e["method"] == method]
        return min(events, key=lambda e: e["delta"]) if events else None

    # ------------------------------------------------------------- ablations
    def ablation(self, tag: str) -> tuple[float, int]:
        if self.df.empty:
            return float("nan"), 0
        sub = self.df[(self.df.tag == tag) & (~self.df.diverged.fillna(False))]
        if sub.empty:
            return float("nan"), 0
        return float(sub.primary.mean() * 100), len(sub)

    def ablation_tasks(self) -> list[str]:
        if self.df.empty:
            return []
        sub = self.df[self.df.tag.isin(["sensitivity", "depth", "uniform", "rmin1"])]
        return [t for t in TASK_ORDER if t in set(sub.task)]

    def arlora_on(self, tasks: list[str]) -> float:
        """Mean AR-LoRA score restricted to the tasks used in the ablation."""
        vals = [self.mean_std(t, "arlora")[0] for t in tasks]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    # ----------------------------------------------------------------- probe
    def probe_summary(self) -> dict | None:
        if not self.probes:
            return None
        rec = next(iter(self.probes.values()))
        er = np.array([m["erank"] for m in rec["modules"]])
        ranks = np.array([m["rank"] for m in rec["modules"]])
        sens = np.array([m["sensitivity"] for m in rec["modules"]])
        with np.errstate(divide="ignore"):
            corr = float(np.corrcoef(np.log10(sens + 1e-20), er)[0, 1])
        return {
            "task": rec["task"],
            "model": rec["model"],
            "min": float(er.min()),
            "max": float(er.max()),
            "mean": float(er.mean()),
            "dispersion": float(er.std() / er.mean()),
            "rank_min": int(ranks.min()),
            "rank_max": int(ranks.max()),
            "corr_with_sensitivity": corr,
            "n_modules": len(rec["modules"]),
            "probe_seconds": rec.get("probe_seconds", float("nan")),
        }

    def report_gaps(self) -> None:
        if self.gaps:
            print(f"\n{len(self.gaps)} data gaps; affected text is marked '{MISSING}':")
            for g in dict.fromkeys(self.gaps):
                print(f"  - {g}")
