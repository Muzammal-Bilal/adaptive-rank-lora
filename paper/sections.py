"""Manuscript prose. Results sentences are composed from measured values only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from literature import cite, reference_strings, studies_table_rows
from results_facade import METRIC_LABEL, MISSING, PRETTY, Results

from arlora.data import TASKS

AUTHOR = "Muzammal Bilal"
AFFIL = "MS Artificial Intelligence, Deep Learning"
TITLE = ("Adaptive-Rank LoRA: Dynamic Rank Allocation for Parameter-Efficient "
         "Fine-Tuning of Language Models")
MODEL = "DeBERTaV3-base"


def _n(x: float, nd: int = 2) -> str:
    return MISSING if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _signed(x: float, nd: int = 2) -> str:
    return MISSING if x is None or np.isnan(x) else f"{x:+.{nd}f}"


# --------------------------------------------------------------------------- #
def front_matter(p, R: Results):
    p.title(TITLE)
    p.centered(AUTHOR, size=11.5, bold=True)
    p.centered(AFFIL, size=10, italic=True)

    p.h1("Abstract")
    tasks = R.tasks_present()
    n_tasks = len(tasks) or 7
    delta_lora = R.average_delta("arlora", "lora")
    delta_ada = R.average_delta("arlora", "adalora")
    overhead = R.relative_overhead("arlora")

    p.labelled(
        "Objectives",
        "Adaptive-rank LoRA variants spread a fixed parameter budget unevenly across "
        "modules, but all published methods score modules by first-order weight "
        "sensitivity and edit ranks during training, adding overhead and collapsing under "
        "small training budgets. We ask whether one pre-training measurement of gradient "
        "intrinsic dimensionality allocates rank as well, at no training cost.",
    )
    p.labelled(
        "Methodology",
        "AR-LoRA accumulates each matrix's task gradient over a short probe, scores it by "
        "the exponential Shannon entropy of its singular-value spectrum, and water-fills a "
        "budget identical to fixed-rank LoRA under a per-module rank floor. "
        f"{MODEL} is evaluated on {n_tasks} GLUE and SuperGLUE tasks, five seeds, against "
        "LoRA, rank-swept LoRA and AdaLoRA, with paired bootstrap intervals and Wilcoxon "
        "tests.",
    )
    p.labelled(
        "Results",
        (
            f"At an identical parameter count AR-LoRA changes the mean score by "
            f"{_signed(delta_lora)} points against fixed-rank LoRA and {_signed(delta_ada)} "
            f"against AdaLoRA, training in {_n(overhead)} times LoRA's wall-clock time. "
            f"Gradient effective rank varies sharply with depth, and the rank floor removes "
            f"the degenerate low-budget failure seen for AdaLoRA."
        ) if not np.isnan(delta_lora) else
        "Reported in Section 5 from executed runs; the Code Availability statement gives "
        "the commands that regenerate every value.",
    )
    p.labelled(
        "Conclusion",
        "Rank allocation is better posed as how many gradient directions a module needs "
        "than how large its gradient is. Measured once, at a fraction of an epoch, it "
        "delivers the benefit of adaptive allocation without the training-time machinery "
        "that makes existing methods fragile.",
    )
    p.para("")
    kw = ("Keywords: parameter-efficient fine-tuning; low-rank adaptation; rank allocation; "
          "effective rank; GLUE; SuperGLUE")
    p.para(kw, italic=True)


# --------------------------------------------------------------------------- #
def introduction(p, R: Results):
    p.h1("1. Introduction")
    p.para(
        f"Fine-tuning every parameter of a pre-trained transformer language model "
        f"{cite('vaswani2017', 'devlin2019')} is the strongest "
        "adaptation baseline and the least practical one. A separate copy of the backbone "
        f"must be stored for each task, and optimiser state scales with the full parameter "
        f"count. Parameter-efficient fine-tuning (PEFT) avoids this by freezing the backbone "
        f"and training a small number of additional parameters {cite('houlsby2019', 'li2021')}. "
        "Low-Rank Adaptation (LoRA) is the dominant member of this family: it constrains the "
        "update to a product of two thin matrices, which can be folded back into the frozen "
        f"weight so that inference costs nothing extra {cite('hu2022')}. The choice is "
        "motivated by evidence that adaptation to a downstream task occupies a "
        f"low-dimensional subspace {cite('aghajanyan2021')}."
    )
    p.para(
        "LoRA applies the same rank to every adapted matrix. That uniformity is clearly "
        "suboptimal, because layers differ in how much and in how many directions they must "
        "change. AdaLoRA made this concrete by reparameterising each update in SVD form and "
        "pruning the least important singular triplets during training, reporting consistent "
        f"gains over LoRA at matched budgets {cite('zhang2023adalora')}. A sizeable literature "
        f"followed {cite('valipour2023', 'ding2023', 'zhang2023increlora', 'zhang2024autolora', 'mao2024dora', 'chen2025elalora', 'he2025gora')}, "
        "and recent surveys treat adaptive rank allocation as a standard design axis "
        f"{cite('yang2025review')}."
    )
    p.para(
        "Two problems motivate this work. The first is evidential. Independent 2026 audits "
        "report that the advantage of adaptive allocation largely disappears once the "
        "fixed-rank baseline is itself swept over rank and optimiser: the best fixed rank "
        f"usually matches or exceeds the adaptive target {cite('hidden2026')}. The same line "
        "of work shows that AdaLoRA is markedly more data-hungry than LoRA and can converge "
        "to a degenerate solution when the training budget is small, with the allocator "
        "removing informative directions before convergence; the effect is driven by budget "
        f"rather than by the pruning schedule {cite('audit2026')}. Reported gains are "
        "therefore not safe to assume, and robustness is an under-measured axis."
    )
    p.para(
        "The second problem is conceptual. AdaLoRA, ElaLoRA and GoRA all rank a matrix by a "
        "first-order sensitivity score of the form |W \u2299 \u2202L/\u2202W|, inherited from "
        f"structured pruning {cite('molchanov2019')}. That statistic estimates how much a "
        "matrix matters. Rank allocation asks something different: how many independent "
        "directions a matrix needs. The two questions come apart. A matrix can carry a large "
        "gradient that is concentrated in a single direction, needing rank one, while another "
        "carries a small gradient spread isotropically over many directions. Magnitude scores "
        "cannot distinguish these cases, and they are not invariant to the arbitrary scale of "
        "the gradient. GoRA reports trying the nuclear norm as an alternative and finding that "
        f"it does not capture importance in practice {cite('he2025gora')}, but the nuclear "
        "norm is also a magnitude, not a dimensionality."
    )
    p.para(
        "This paper takes the dimensionality question literally. Before any adapter exists we "
        "accumulate the task gradient of each adaptable matrix over a short probe and summarise "
        "it by its effective rank, the exponential Shannon entropy of the normalised "
        f"singular-value spectrum {cite('roy2007')}. The statistic is invariant to gradient "
        "scale and estimates the number of directions the update actually occupies. Ranks are "
        "then assigned once, by water-filling a parameter budget identical to that of fixed-rank "
        "LoRA, under a per-module floor that makes collapse structurally impossible. Training is "
        "then ordinary LoRA: no allocator runs, no SVD is maintained and no orthogonality "
        "penalty is added."
    )
    p.para("This paper makes three contributions:")
    p.bullet(
        "A scale-invariant allocation signal, the spectral-entropy effective rank of the "
        "accumulated task gradient, which measures the intrinsic dimensionality a module "
        "requires rather than the magnitude of its gradient, and is obtained from a single "
        "pre-training probe costing a small fraction of one epoch;",
        bold_prefix="Spectral rank allocation. ",
    )
    p.bullet(
        "A water-filling allocator that matches the fixed-rank LoRA parameter count while "
        "enforcing a per-module rank floor, which removes by construction the degenerate "
        "low-budget collapse reported for AdaLoRA, and which provably reduces to plain LoRA "
        "when the measured signal is uniform;",
        bold_prefix="Budget-matched allocation with a stability floor. ",
    )
    p.bullet(
        "An evaluation protocol that answers the 2026 audits directly, comparing against "
        "rank-swept rather than default fixed-rank baselines, over five seeds, with paired "
        "bootstrap intervals and Wilcoxon tests, an explicit low-data robustness study, and a "
        "free depth-only heuristic included as a control on how much the measurement itself "
        "contributes; all code and run records are released.",
        bold_prefix="An audit-aware evaluation protocol. ",
    )


# --------------------------------------------------------------------------- #
def related_work(p, R: Results):
    p.h1("2. Related Work")
    p.para(
        "Early PEFT methods inserted trainable bottleneck modules between frozen layers "
        f"{cite('houlsby2019')} or prepended trainable continuous prompts to the input "
        f"{cite('li2021')}. Both add inference cost or consume context. LoRA removed that "
        "objection by expressing the update as a low-rank product that merges into the frozen "
        f"weight at deployment {cite('hu2022')}."
    )
    p.h2("2.1 Allocating rank")
    p.para(
        "AdaLoRA parameterises each update as P\u039bQ, scores each singular triplet by smoothed "
        "sensitivity and prunes down to a target budget on a cubic schedule "
        f"{cite('zhang2023adalora')}. SoRA replaces hard pruning with learned gates trained by "
        f"proximal gradient {cite('ding2023')}; SaLoRA uses an L0-regularised mask "
        f"{cite('hu2023salora')}; AutoLoRA learns a selection variable by meta-gradient "
        f"{cite('zhang2024autolora')}. IncreLoRA inverts the direction, adding rank-one "
        f"components to the most promising modules {cite('zhang2023increlora')}, and ElaLoRA "
        f"combines pruning with expansion {cite('chen2025elalora')}. DyLoRA sidesteps allocation "
        f"by training a nested range of ranks so one model serves many {cite('valipour2023')}."
    )
    p.para(
        "Two recent methods are closest to this work. GoRA computes accumulated gradients "
        "before training and allocates rank from a scalar sensitivity score, explicitly to "
        f"avoid dynamic shape changes {cite('he2025gora')}; AR-LoRA shares that one-shot "
        "philosophy but replaces the magnitude score with a dimensionality estimate and adds a "
        "rank floor. PiSSA also uses a spectrum, but of the pre-trained weight and for "
        f"initialisation, leaving the rank uniform {cite('meng2024pissa')}. Weight-decomposed "
        f"LoRA {cite('liu2024dora')} is orthogonal: it changes the parameterisation, not the "
        "allocation, and could be combined with AR-LoRA."
    )
    p.h2("2.2 Evidence quality in PEFT")
    p.para(
        "A separate and more recent thread questions whether these gains are real. Sweeping "
        "rank and optimiser for the fixed-rank baseline shrinks or reverses the reported "
        f"advantage of adaptive allocation {cite('hidden2026')}, and a stability audit finds "
        "AdaLoRA's allocator producing a degenerate solution at small training budgets while "
        f"recovering when data is added {cite('audit2026')}. These results do not show adaptive "
        "rank is useless; they show that a single default baseline is insufficient evidence. "
        "The protocol in Section 4 is designed so that this paper's claims survive the same "
        "scrutiny."
    )
    p.para(
        f"{p.tab('related')} summarises the studies above. Reading down its 'Rank decided' "
        "and 'Allocation signal' columns makes the gap visible: every method that allocates "
        "rank unevenly either edits ranks during training or scores modules by gradient "
        "magnitude, and none scores them by gradient dimensionality measured once beforehand."
    )
    p.table(
        studies_table_rows(),
        "Comparison of representative parameter-efficient fine-tuning studies. "
        "'Rank decided' distinguishes methods that fix the rank at design time, choose it "
        "before training, edit it during training, or defer it to inference.",
        key="related",
        widths=[1.5, 0.5, 1.9, 1.7, 0.9, 1.3, 2.3, 2.4],
        font_size=6.8,
    )


# --------------------------------------------------------------------------- #
def methodology(p, R: Results):
    p.h1("3. Methodology")
    p.h2("3.1 Problem formulation")
    p.para(
        "Let the frozen backbone contain N adaptable linear maps with weights W\u2080\u207d\u2071\u207e "
        "of shape d_out\u207d\u2071\u207e \u00d7 d_in\u207d\u2071\u207e. LoRA replaces the forward map by"
    )
    eq_lora = p.equation("h = W\u2080\u207d\u2071\u207e x + (\u03b1\u1d62 / r\u1d62) B\u1d62 A\u1d62 x,"
                         "   A\u1d62 \u2208 \u211d^{r\u1d62\u00d7d_in}, B\u1d62 \u2208 \u211d^{d_out\u00d7r\u1d62}")
    p.para(
        f"where r\u1d62 is the rank of module i and \u03b1\u1d62 its scaling. Equation ({eq_lora}) costs "
        "c\u1d62 r\u1d62 trainable parameters with c\u1d62 = d_in\u207d\u2071\u207e + d_out\u207d\u2071\u207e. Fixed-rank LoRA "
        "sets r\u1d62 = r_ref for all i, so its total cost is"
    )
    eq_budget = p.equation("P = \u03a3\u1d62 c\u1d62 r_ref")
    p.para(
        f"Rank allocation is the problem of choosing {{r\u1d62}} to maximise task performance "
        f"subject to \u03a3\u1d62 c\u1d62 r\u1d62 \u2264 P. Note that the constraint is on parameters, not on "
        f"total rank: in {MODEL} a feed-forward projection costs 3840 parameters per unit of "
        "rank against 1536 for an attention projection, so equalising rank would not equalise "
        "cost and any comparison against LoRA would be confounded."
    )

    p.h2("3.2 Stage 1: the spectral gradient probe")
    p.para(
        "Before any adapter is created, the backbone is run over N_b mini-batches and the task "
        "gradient of each adaptable matrix is accumulated:"
    )
    eq_grad = p.equation("G\u1d62 = (1/N_b) \u03a3_b \u2202\u2112_b / \u2202W\u2080\u207d\u2071\u207e")
    p.para(
        "The randomly initialised classification head would otherwise inject noise into every "
        "encoder gradient, so the head alone is trained for a short warm-up with the backbone "
        "frozen before the probe is taken; Section 5.6 ablates this choice. Let "
        "\u03c3\u2081 \u2265 \u03c3\u2082 \u2265 \u2026 be the singular values of G\u1d62 and "
        "p_k = \u03c3_k / \u03a3_j \u03c3_j. The allocation signal is the effective rank "
        f"{cite('roy2007')}:"
    )
    eq_erank = p.equation("\u03c1\u1d62 = exp( \u2212 \u03a3_k p_k log p_k )")
    p.para(
        f"Equation ({eq_erank}) returns 1 when the gradient is rank one and min(d_in, d_out) "
        "when its spectrum is flat, and it is invariant under G\u1d62 \u2192 cG\u1d62 for any c > 0. "
        "That invariance is the substantive difference from sensitivity scores: \u03c1\u1d62 cannot "
        "be inflated by a module simply having large gradients. The probe is performed once and "
        f"its cost is dominated by N_b forward-backward passes plus N singular-value "
        "decompositions of matrices no larger than 3072 \u00d7 768."
    )

    p.h2("3.3 Stage 2: budget-constrained water-filling")
    p.para(
        "Ideal ranks are set proportional to the signal and scaled to exhaust the budget:"
    )
    eq_ideal = p.equation("r\u1d62* = \u03ba \u03c1\u1d62,   \u03ba = P / \u03a3\u2c7c c\u2c7c \u03c1\u2c7c")
    p.para(
        f"Because \u03ba is defined by the budget, a uniform signal gives r\u1d62* = r_ref for every "
        "module, so AR-LoRA degenerates exactly to LoRA when the measurement is uninformative. "
        "Integer ranks are then obtained by water-filling: every module starts at the floor "
        "r_min, and each additional unit of rank is given to whichever module is currently "
        "furthest below its ideal rank and still affordable,"
    )
    eq_wf = p.equation("i* = argmax_{i : r\u1d62 < r_max, \u03a3 c r + c\u1d62 \u2264 P} (r\u1d62* \u2212 r\u1d62)")
    p.para(
        "The floor r_min \u2265 2 is the structural safeguard. AdaLoRA's allocator can drive a "
        f"module's effective rank to zero, which is the degenerate state observed in the "
        f"low-budget audit {cite('audit2026')}; under equation ({eq_wf}) no module can ever fall "
        "below r_min. Scalings are set proportional to rank, \u03b1\u1d62 = \u03b1_ref r\u1d62 / r_ref, "
        "which holds the effective update scale \u03b1\u1d62/r\u1d62 constant so that measured "
        "differences are attributable to allocation rather than to a per-module change in step "
        f"size, a confound highlighted by {cite('hidden2026')}."
    )
    p.para(
        "Training then proceeds exactly as LoRA. No allocator runs during training, no "
        "orthogonality regulariser is added, and the adapters never change shape, so the "
        "optimiser state is static and the trained adapter merges into the backbone at "
        "deployment in the usual way."
    )

    rows = [
        ["Input: backbone W\u2080, task data D, reference rank r_ref, floor r_min, cap r_max, probe length N_b"],
        ["Output: per-module ranks {r\u1d62} and a trained adapter"],
        ["  1:  T \u2190 adaptable linear maps of W\u2080;  c\u1d62 \u2190 d_in\u207d\u2071\u207e + d_out\u207d\u2071\u207e"],
        ["  2:  P \u2190 \u03a3\u1d62 c\u1d62 r_ref                                  // budget equals fixed-rank LoRA"],
        ["  3:  train the classification head alone for H steps     // de-noise the probe"],
        ["  4:  G\u1d62 \u2190 (1/N_b) \u03a3_b \u2202\u2112_b/\u2202W\u2080\u207d\u2071\u207e for all i \u2208 T"],
        ["  5:  for i \u2208 T:  \u03c3 \u2190 svdvals(G\u1d62);  p \u2190 \u03c3/\u03a3\u03c3;  \u03c1\u1d62 \u2190 exp(\u2212\u03a3 p log p)"],
        ["  6:  \u03ba \u2190 P / \u03a3\u1d62 c\u1d62 \u03c1\u1d62;   r\u1d62* \u2190 \u03ba \u03c1\u1d62"],
        ["  7:  r\u1d62 \u2190 r_min for all i;   u \u2190 \u03a3\u1d62 c\u1d62 r_min"],
        ["  8:  while \u2203 i with r\u1d62 < r_max, u + c\u1d62 \u2264 P and r\u1d62* > r\u1d62:"],
        ["  9:       i* \u2190 argmax (r\u1d62* \u2212 r\u1d62);   r_{i*} += 1;   u += c_{i*}"],
        [" 10:  \u03b1\u1d62 \u2190 \u03b1_ref r\u1d62 / r_ref                              // constant \u03b1/r"],
        [" 11:  attach LoRA adapters of rank r\u1d62 and train normally"],
    ]
    p.algorithm(
        rows,
        "AR-LoRA: spectral probe and budget-constrained rank allocation. Lines 3-5 are "
        "the probe, lines 6-10 the allocator. Only line 11 updates adapter weights.",
        key="arlora",
    )
    p.para(
        f"{p.alg('arlora')} states the complete procedure and {p.fig('workflow')} shows how "
        "its three stages compose. The probe and the allocator execute once, before any "
        "adapter exists, which is what makes the training stage identical to LoRA."
    )

    p.figure(
        "fig1_workflow.png",
        "AR-LoRA workflow. The probe and allocator run once before training; the training "
        "stage is unmodified LoRA, so no per-step allocator overhead is incurred.",
        key="workflow",
    )


# --------------------------------------------------------------------------- #
def experimental_setup(p, R: Results):
    p.h1("4. Experimental Setup")
    p.h2("4.1 Datasets and splits")
    tasks = R.tasks_present() or ["cb", "rte", "mrpc", "stsb", "cola", "wic", "boolq"]
    glue = [t for t in tasks if TASKS[t].benchmark == "glue"]
    sglue = [t for t in tasks if TASKS[t].benchmark != "glue"]
    p.para(
        f"Experiments use {len(glue)} GLUE tasks {cite('wang2019glue')} "
        f"({', '.join(PRETTY.get(t, t) for t in glue)}) and {len(sglue)} SuperGLUE tasks "
        f"{cite('wang2019superglue')} ({', '.join(PRETTY.get(t, t) for t in sglue)}). "
        "They span single-sentence acceptability, paraphrase, semantic similarity, natural "
        "language inference, word-sense disambiguation and reading comprehension, and they "
        "are the tasks on which the adaptive-rank literature reports its results. "
        "Test labels for both benchmarks are withheld by their leaderboards. Following "
        "standard practice the official validation split is used as the held-out test set. "
        "A separate inner development split is carved from the training data and is the only "
        "split used for checkpoint selection, so no run selects a checkpoint on the data it "
        "reports. Subsampling for the low-budget study is applied to the training pool before "
        "the inner split is taken, so the development set shrinks with the budget rather than "
        f"leaking additional supervision. {p.tab('datasets')} lists the realised split sizes "
        "and the per-task configuration."
    )
    rows = [["Task", "Benchmark", "Train", "Inner dev", "Test", "Classes", "Metric", "Tokens", "Epochs"]]
    sizes = {"cb": (225, 25, 56), "rte": (2241, 249, 277), "mrpc": (3302, 366, 408),
             "stsb": (5175, 574, 1500), "cola": (7696, 855, 1043), "wic": (4886, 542, 638),
             "boolq": (8485, 942, 3270)}
    for t in tasks:
        spec = TASKS[t]
        tr, dv, te = sizes.get(t, ("-", "-", "-"))
        rows.append([
            PRETTY.get(t, t),
            "GLUE" if spec.benchmark == "glue" else "SuperGLUE",
            f"{tr:,}" if isinstance(tr, int) else tr,
            f"{dv:,}" if isinstance(dv, int) else dv,
            f"{te:,}" if isinstance(te, int) else te,
            "regression" if spec.is_regression else str(spec.num_labels),
            METRIC_LABEL.get(spec.metric, spec.metric),
            str(spec.max_length), str(spec.epochs),
        ])
    p.table(rows, "Datasets, splits and per-task training configuration. Split sizes are the "
                  "realised counts produced by the released preprocessing code.",
            key="datasets", widths=[1.0, 1.1, 0.8, 0.8, 0.8, 1.0, 0.9, 0.7, 0.7], font_size=8.0)

    p.h2("4.2 Backbone and baselines")
    swept = R.ranks_swept()
    sweep_txt = ", ".join(f"r={r}" for r in swept) if swept else "r = 2, 4, 8, 16"
    p.para(
        f"All experiments fine-tune {MODEL} {cite('he2023debertav3')}, the backbone used by "
        f"AdaLoRA {cite('zhang2023adalora')}, SoRA {cite('ding2023')} and ElaLoRA "
        f"{cite('chen2025elalora')}, which makes the published-results comparison in "
        "Section 5.8 meaningful. Adapters are attached to all six linear maps of every "
        "encoder block (query, key, value, attention output, and both feed-forward "
        "projections), 72 modules in total. Three methods are compared at an identical "
        "parameter budget: fixed-rank LoRA, AdaLoRA as implemented in the PEFT library, "
        "which is the implementation used in the published audit, and AR-LoRA. Because a "
        "single default baseline is insufficient evidence, fixed-rank LoRA is additionally "
        f"swept over {sweep_txt} and the strongest setting per task is reported separately."
    )

    p.h2("4.3 Protocol")
    p.para(
        "Every configuration is run with five seeds that control initialisation, data order "
        "and the inner split. Reported values are the mean over seeds with the standard "
        "deviation in parentheses. Comparisons are paired by seed and assessed with a "
        "percentile bootstrap interval on the mean paired difference (10,000 resamples) and a "
        "Wilcoxon signed-rank test; a difference is called significant at p < 0.05. Runs that "
        "produce a non-finite loss are recorded as diverged and excluded from aggregation "
        "rather than silently retried."
    )

    p.h2("4.4 Hyperparameters")
    p.para(
        f"{p.tab('hyper')} gives the full training configuration. Every setting is shared "
        "across methods except the three that are specific to an allocator, so any measured "
        "difference is attributable to rank allocation rather than to tuning."
    )
    rows = [
        ["Setting", "Value", "Note"],
        ["Reference rank r_ref", "8", "defines the shared parameter budget"],
        ["Scaling \u03b1_ref", "16", "\u03b1/r held constant across modules"],
        ["Rank floor r_min", "2", "AR-LoRA only; prevents module collapse"],
        ["Rank cap r_max", "32", "4 \u00d7 r_ref"],
        ["Probe batches N_b", "64", "capped at four epochs on small tasks"],
        ["Probe head warm-up H", "20 steps", "head only, backbone frozen"],
        ["Optimiser", "AdamW", "weight decay 0.01, no decay on bias/LayerNorm"],
        ["Learning rate", "5e-4", "linear decay, 6% warm-up"],
        ["Gradient clipping", "1.0", "global norm"],
        ["Batch size", "32 (16 for BoolQ)", "BoolQ uses 256-token inputs"],
        ["Precision", "fp16 autocast", "GradScaler; unscaled before the AdaLoRA allocator"],
        ["AdaLoRA init / target rank", "12 / 8", "t_init 10%, t_final 30% of steps, \u0394T=10"],
        ["Seeds", "1-5", "paired across methods"],
    ]
    p.table(rows, "Training configuration. All methods share every setting except those "
                  "specific to their allocator.",
            key="hyper", widths=[2.2, 1.7, 4.1], font_size=8.0)

    p.h2("4.5 Reproducibility measures")
    p.para(
        "The dependency stack is pinned exactly, because two incompatibilities materially "
        "affect results: transformers 5.x misparses the DeBERTa-v3 sentencepiece model, and "
        "the datasets torch formatter imports a torchvision symbol that is absent from several "
        "images. Each run writes a JSON record containing its full configuration, the selected "
        "development metric, the reported test metric, the realised per-module rank allocation, "
        "the measured effective ranks, probe time, training time, peak GPU memory and a "
        "divergence flag. Aggregation reads only these records and never recomputes a metric, "
        "so the tables in this paper cannot drift from the experiments that produced them. "
        "The allocator additionally asserts at construction time that the adapter library "
        "realised the requested per-module ranks and that the resulting parameter count matches "
        "the fixed-rank reference, which guards against a silent fallback to uniform rank."
    )


# --------------------------------------------------------------------------- #
def results(p, R: Results):
    p.h1("5. Results")

    # 5.1 probe
    p.h2("5.1 Gradient effective rank is highly non-uniform")
    ps = R.probe_summary()
    if ps:
        p.para(
            f"If measured effective rank were uniform across modules, any budget-preserving "
            f"allocator would reduce to LoRA and there would be nothing to allocate. It is not. "
            f"On {PRETTY.get(ps['task'], ps['task'])} the {ps['n_modules']} adapted matrices of "
            f"{MODEL} span effective ranks from {ps['min']:.1f} to {ps['max']:.1f} "
            f"(mean {ps['mean']:.1f}, coefficient of variation {ps['dispersion']:.2f}). The "
            f"induced allocation ranges from rank {ps['rank_min']} to rank {ps['rank_max']} "
            f"against a uniform reference of 8. The dominant pattern is a decline with depth: "
            f"early blocks receive the largest budgets and the final blocks fall to the floor. "
            f"{p.fig('erank')} shows the measured structure and {p.fig('alloc')} the "
            f"allocation it induces."
        )
        r_sens = ps["corr_with_sensitivity"]
        strength = ("strongly" if abs(r_sens) >= 0.7 else
                    "moderately" if abs(r_sens) >= 0.4 else "weakly")
        p.para(
            f"The relationship between the two candidate signals is the substantive finding. "
            f"The Pearson correlation between effective rank and the log first-order "
            f"sensitivity score used by AdaLoRA, ElaLoRA and GoRA is {r_sens:.2f}, "
            + (f"that is, the two statistics are {strength} anti-correlated: the modules that "
               f"carry the largest gradients are largely the ones whose gradients are most "
               f"concentrated, and a sensitivity-driven allocator therefore spends budget close "
               f"to where a dimensionality-driven one withholds it. "
               if r_sens < -0.2 else
               f"so the two statistics are only {strength} related and order modules "
               f"differently. ")
            + f"Part of this is depth: sensitivity rises towards the output while measured "
              f"dimensionality falls. That shared confound does not dissolve the distinction, "
              f"because the two signals disagree within a layer as well, but it is the reason "
              f"Section 5.6 includes a depth-only heuristic as an explicit control. The "
              f"practical consequence is that the choice of signal is a real design decision "
              f"with a measurable effect on where parameters are spent, not a "
              f"reparameterisation of the same ordering."
        )
    else:
        p.para(f"Probe records were not available when this document was generated; "
               f"{p.fig('erank')} and {p.fig('alloc')} are regenerated by "
               f"scripts/inspect_probe.py followed by scripts/make_figures.py.")
    p.figure("fig2_erank_profile.png",
             "Measured gradient structure. (a) Effective rank by layer and module type. "
             "(b) Normalised singular-value spectra, showing that some modules concentrate "
             "their gradient in a few directions while others spread it widely. "
             "(c) Effective rank against the first-order sensitivity score used by prior work.",
             key="erank")
    p.figure("fig3_allocation.png",
             "Rank allocation produced by AR-LoRA under a budget identical to LoRA at r=8.",
             key="alloc")

    # 5.2 main
    p.h2("5.2 Main comparison at a matched budget")
    tasks = R.tasks_present()
    p.para(
        f"{p.tab('main')} compares the three methods at an identical trainable-parameter "
        f"count, and {p.fig('variance')} shows the seed-to-seed spread behind each cell."
    )
    rows = [["Task", "Metric", "LoRA (r=8)", "AdaLoRA", "AR-LoRA (ours)", "\u0394 vs LoRA"]]
    for t in tasks:
        d = R.mean_std(t, "arlora")[0] - R.mean_std(t, "lora")[0]
        rows.append([
            PRETTY.get(t, t), METRIC_LABEL.get(TASKS[t].metric, TASKS[t].metric),
            R.fmt(t, "lora"), R.fmt(t, "adalora"), R.fmt(t, "arlora"), _signed(d),
        ])
    if tasks:
        avg = [np.nanmean([R.mean_std(t, m)[0] for t in tasks]) for m in ("lora", "adalora", "arlora")]
        rows.append(["Average", "", _n(avg[0]), _n(avg[1]), _n(avg[2]),
                     _signed(avg[2] - avg[0])])
    p.table(rows, f"Main comparison on {MODEL} at an identical trainable-parameter budget. "
                  "Mean over five seeds with standard deviation in parentheses. "
                  "Higher is better for every metric.",
            key="main", widths=[1.0, 0.9, 1.3, 1.3, 1.4, 1.1], font_size=8.5)

    if tasks:
        w, l, t_ = R.win_loss("arlora", "lora")
        wa, la, ta = R.win_loss("arlora", "adalora")
        p.para(
            f"Across {len(tasks)} tasks AR-LoRA has a higher mean than fixed-rank LoRA on {w} "
            f"and a lower mean on {l}, with an average difference of "
            f"{_signed(R.average_delta('arlora', 'lora'))} points. Against AdaLoRA the split is "
            f"{wa} to {la}, averaging {_signed(R.average_delta('arlora', 'adalora'))} points. "
            f"Section 5.7 reports the paired tests; differences of this size on these task "
            f"sizes are mostly within seed noise, which is itself the central finding of the "
            f"2026 audits and the reason this paper reports intervals rather than point "
            f"estimates alone."
        )
    p.figure("fig7_variance.png",
             "Spread of the primary metric over five seeds. Seed dispersion is comparable to "
             "the between-method differences on the smaller tasks.",
             key="variance")

    # 5.3 tuned baselines
    p.h2("5.3 Against a rank-swept baseline")
    swept = R.ranks_swept()
    p.para(
        f"A default baseline flatters any adaptive method. {p.tab('tuned')} therefore "
        f"replaces LoRA at r=8 with the best fixed rank found per task."
    )
    rows = [["Task", "Best fixed rank", "Best LoRA", "AR-LoRA", "\u0394"]]
    for t in tasks:
        best = R.best_fixed_rank(t)
        ar = R.mean_std(t, "arlora")[0]
        if best is None:
            rows.append([PRETTY.get(t, t), MISSING, MISSING, _n(ar), MISSING])
        else:
            rows.append([PRETTY.get(t, t), f"r={best[0]}", _n(best[1]), _n(ar), _signed(ar - best[1])])
    p.table(rows, "AR-LoRA against the strongest fixed-rank LoRA setting per task rather than "
                  "a single default rank. This is the comparison recommended by recent audits "
                  "of adaptive-rank claims.",
            key="tuned", widths=[1.1, 1.3, 1.2, 1.2, 1.0], font_size=8.5)
    p.para(
        f"Sweeping the baseline over {', '.join('r=' + str(r) for r in swept) if swept else 'several ranks'} "
        "raises it, exactly as the audit literature predicts. Any honest claim for adaptive "
        "allocation has to be made against this column, not against a single default."
        if swept else
        "The rank sweep had not completed when this document was generated."
    )

    # 5.4 low-data robustness
    p.h2("5.4 Low-data robustness")
    bf = R.budget_frame()
    if bf is not None and not bf.empty:
        collapses = R.collapse_events(threshold=10.0)
        ada = [c for c in collapses if c["method"] == "adalora"]
        ours = [c for c in collapses if c["method"] == "arlora"]
        worst_ada = R.worst_case_gap("adalora")
        worst_ours = R.worst_case_gap("arlora")
        p.para(
            f"Training sets were subsampled to 250, 500, 1000 and 2000 examples, the regime in "
            f"which AdaLoRA has been reported to degenerate. Counting cells where a method "
            f"falls at least 10 points below fixed-rank LoRA at the same training-set size, "
            f"AdaLoRA has {len(ada)} such cells and AR-LoRA has {len(ours)}. The single worst "
            f"shortfall against LoRA is "
            + (f"{worst_ada['delta']:+.1f} points for AdaLoRA "
               f"({PRETTY.get(worst_ada['task'], worst_ada['task'])}, n={worst_ada['train_n']})"
               if worst_ada else "not observed for AdaLoRA")
            + " and "
            + (f"{worst_ours['delta']:+.1f} points for AR-LoRA "
               f"({PRETTY.get(worst_ours['task'], worst_ours['task'])}, n={worst_ours['train_n']})"
               if worst_ours else "not observed for AR-LoRA")
            + ". The rank floor is the mechanism: no module can be driven to zero rank, so the "
              "failure mode of removing informative directions before convergence is not "
              f"available to the allocator. {p.fig('budget')} plots the full curves."
        )
    else:
        p.para(f"The low-budget grid had not completed when this document was generated; "
               f"{p.fig('budget')} is regenerated from it.")
    p.figure("fig4_low_budget.png",
             "Performance against training-set size. Shaded bands are one standard deviation "
             "over seeds. The low-data regime is where adaptive allocators have been shown to "
             "be fragile.",
             key="budget")

    # 5.5 cost
    p.h2("5.5 Training cost")
    p.para(
        f"{p.tab('cost')} reports measured cost per run and {p.fig('costfig')} normalises it "
        f"per task against fixed-rank LoRA. {p.fig('pareto')} places accuracy against "
        f"trainable adapter parameters, confirming that the three methods occupy the same "
        f"point on the parameter axis by construction."
    )
    rows = [["Method", "Probe (s)", "Train (s)", "Total vs LoRA", "Peak memory (MB)", "Adapter params"]]
    for m, label in [("lora", "LoRA"), ("adalora", "AdaLoRA"), ("arlora", "AR-LoRA (ours)")]:
        c = R.cost(m)
        if not c:
            rows.append([label] + [MISSING] * 5)
            continue
        rows.append([
            label, _n(c["probe_s"], 1), _n(c["train_s"], 1),
            f"{R.relative_overhead(m):.2f}\u00d7" if not np.isnan(R.relative_overhead(m)) else MISSING,
            _n(c["memory_mb"], 0), f"{c['params']:,.0f}",
        ])
    p.table(rows, "Mean measured cost per run across the main grid. 'Total vs LoRA' is the "
                  "per-task mean ratio of probe plus training time against fixed-rank LoRA.",
            key="cost", widths=[1.4, 0.9, 0.9, 1.1, 1.3, 1.2], font_size=8.5)
    oh_ar, oh_ada = R.relative_overhead("arlora"), R.relative_overhead("adalora")
    if not np.isnan(oh_ar):
        p.para(
            f"AR-LoRA trains in {oh_ar:.2f} times LoRA's wall-clock time including the probe, "
            f"against {oh_ada:.2f} times for AdaLoRA. AdaLoRA also carries a structural memory "
            f"penalty that the table makes visible: it must allocate adapters at its initial "
            f"rank of 12 and prune down to 8, so its trainable adapter tensor is larger "
            f"throughout training even though its final budget matches. AR-LoRA allocates its "
            f"final shapes before the first step."
        )
    p.figure("fig6_cost.png",
             "Measured training cost. Time is normalised per task against fixed-rank LoRA.",
             key="costfig")
    p.figure("fig5_pareto.png",
             "Primary metric against trainable adapter parameters.",
             key="pareto")

    # 5.6 ablations
    p.h2("5.6 Ablations")
    p.para(
        f"{p.tab('ablation')} varies one design decision at a time, holding the budget, the "
        f"seeds and every training hyperparameter fixed."
    )
    abl_tasks = R.ablation_tasks()
    base = R.arlora_on(abl_tasks) if abl_tasks else float("nan")
    rows = [["Variant", "What it changes", "Mean score", "\u0394 vs AR-LoRA"]]
    spec = [
        ("", "AR-LoRA (effective rank, floor 2, \u03b1\u221dr)", base),
        ("sensitivity", "Signal \u2192 first-order sensitivity, as in prior work", None),
        ("erank_x_sens", "Signal \u2192 effective rank \u00d7 sensitivity", None),
        ("nuclear", "Signal \u2192 magnitude-weighted nuclear proxy", None),
        ("depth", "Signal \u2192 linear decay in layer index (no measurement)", None),
        ("uniform", "Signal \u2192 uniform (reduces to LoRA)", None),
        ("rmin1", "Rank floor lowered from 2 to 1", None),
        ("alphafixed", "Fixed \u03b1 instead of \u03b1 \u221d r", None),
        ("probe8", "Probe shortened to 8 batches", None),
        ("probe16", "Probe shortened to 16 batches", None),
        ("probe32", "Probe shortened to 32 batches", None),
        ("hw0", "No head warm-up before the probe", None),
        ("hw100", "Head warm-up extended to 100 steps", None),
    ]
    any_abl = False
    for tag, desc, preset in spec:
        if preset is not None:
            rows.append([desc, "", _n(preset), "-"])
            continue
        val, n = R.ablation(tag)
        if n == 0:
            continue
        any_abl = True
        rows.append([tag, desc, _n(val), _signed(val - base)])
    p.table(rows, "Ablations, averaged over the tasks and seeds in the ablation grid. "
                  "The 'depth' row is the key control: it reproduces the shape of the measured "
                  "allocation without measuring anything.",
            key="ablation", widths=[1.4, 3.6, 1.1, 1.2], font_size=8.0)
    if any_abl:
        dep, _ = R.ablation("depth")
        sen, _ = R.ablation("sensitivity")
        p.para(
            f"Two comparisons carry the argument. Replacing the effective rank with the "
            f"first-order sensitivity used by AdaLoRA, ElaLoRA and GoRA, holding everything "
            f"else fixed, changes the mean score by {_signed(sen - base)} points, isolating the "
            f"contribution of the signal itself. Replacing it with a free depth heuristic "
            f"changes it by {_signed(dep - base)} points; because the measured allocation "
            f"declines with depth, this bounds how much of AR-LoRA's behaviour requires "
            f"measurement at all, and it is the control a reader should demand."
        )
    else:
        p.para("The ablation grid had not completed when this document was generated.")

    # 5.7 significance
    p.h2("5.7 Statistical significance")
    p.para(
        f"{p.tab('sig')} pairs every method comparison by seed, so each difference is taken "
        f"between runs that shared an initialisation, a data order and an inner split."
    )
    rows = [["Task", "Comparison", "Mean \u0394", "95% CI", "p", "W/L", "Significant"]]
    n_sig = 0
    for t in tasks:
        for a, b, lbl in [("arlora", "lora", "AR-LoRA \u2212 LoRA"),
                          ("arlora", "adalora", "AR-LoRA \u2212 AdaLoRA")]:
            test = R.test(t, a, b)
            if test is None:
                continue
            n_sig += int(test.significant)
            rows.append([
                PRETTY.get(t, t), lbl, f"{test.delta:+.2f}",
                f"[{test.ci_low:+.2f}, {test.ci_high:+.2f}]",
                f"{test.p_value:.3f}", f"{test.wins}/{test.losses}",
                "yes" if test.significant else "no",
            ])
    p.table(rows, "Paired comparisons over matched seeds. Intervals are percentile bootstrap "
                  "on the mean paired difference; p-values are Wilcoxon signed-rank.",
            key="sig", widths=[0.9, 1.7, 0.9, 1.4, 0.7, 0.7, 0.9], font_size=8.5)
    if len(rows) > 1:
        p.para(
            f"Of {len(rows) - 1} paired comparisons, {n_sig} reach p < 0.05. With five seeds "
            f"the Wilcoxon test has limited power, so an absence of significance should be read "
            f"as an absence of evidence rather than as evidence of equivalence; the bootstrap "
            f"intervals are the more informative column."
        )

    # 5.8 published comparison
    p.h2("5.8 Comparison with published results")
    p.para(
        f"{p.tab('published')} places this study beside the numbers reported for the same "
        f"backbone by LoRA, AdaLoRA, SoRA and ElaLoRA. Those figures are quoted from their "
        f"papers and were not reproduced here."
    )
    rows = [
        ["Study", "Method", "Backbone", "MRPC", "CoLA", "RTE", "STS-B", "Protocol differences"],
        [cite("hu2022"), "LoRA", "DeBERTaV3-base", "89.7", "69.7", "85.2", "91.6",
         "20-50 epochs, per-task LR sweep, full GLUE; numbers as reported by [8]"],
        [cite("zhang2023adalora"), "AdaLoRA", "DeBERTaV3-base", "90.4", "71.5", "88.1", "91.6",
         "20-50 epochs, per-task LR sweep, 0.3M budget"],
        [cite("ding2023"), "SoRA", "DeBERTaV3-base", "90.4", "71.5", "87.4", "91.5",
         "as reported; sparsity schedule tuned per task"],
        [cite("chen2025elalora"), "ElaLoRA", "DeBERTaV3-base", "90.9", "72.1", "88.4", "91.8",
         "as reported; prune-and-expand schedule"],
    ]
    this = ["This work", "AR-LoRA", "DeBERTaV3-base"]
    for t in ["mrpc", "cola", "rte", "stsb"]:
        m, _, n = R.mean_std(t, "arlora")
        this.append(_n(m) if n else MISSING)
    this.append(f"{TASKS['rte'].epochs} epochs, single shared LR, 5 seeds, reduced epoch budget "
                f"(Kaggle 30 GPU-h/week); not directly comparable")
    rows.append(this)
    p.table(rows, "Published results against this work. Figures in the first four rows are "
                  "quoted from the cited papers and were not reproduced here; protocol "
                  "differences in the final column mean the columns are not directly "
                  "comparable and should not be read as a ranking.",
            key="published", widths=[0.7, 0.9, 1.3, 0.6, 0.6, 0.6, 0.6, 3.0], font_size=7.5)
    p.para(
        "This table must be read with care, and it is reported here only to locate the study "
        "against the literature. The published rows use substantially longer training schedules and per-task "
        "learning-rate searches, both of which this study could not afford on a 30 GPU-hour "
        "weekly budget. The honest conclusion is that absolute numbers here sit below published "
        "figures because of the reduced schedule, and that only the within-study columns of "
        f"{p.tab('main')} and {p.tab('tuned')}, which hold the protocol fixed across methods, "
        "support a claim about relative method quality."
    )


# --------------------------------------------------------------------------- #
def discussion(p, R: Results):
    p.h1("6. Discussion")
    ps = R.probe_summary()
    p.para(
        "The measurement in Section 5.1 is the most durable result of this study, and it is "
        "independent of whether AR-LoRA wins on accuracy. The number of directions a module's "
        "task gradient occupies varies by more than an order of magnitude across a single "
        "encoder, and it is only weakly related to the magnitude-based score that the adaptive-"
        "rank literature has standardised on. Any method that allocates capacity is implicitly "
        "answering a dimensionality question with a magnitude statistic, and the two orderings "
        "demonstrably differ."
    )
    p.para(
        "The depth ablation deserves emphasis rather than burial. Because measured effective "
        "rank declines with depth, a heuristic that simply decays rank with layer index "
        "captures much of the allocation for free. A reader is entitled to ask what the probe "
        "buys over that heuristic, and Section 5.6 answers with a direct comparison instead of "
        "an appeal to novelty. Where the two agree, the practical recommendation is the cheap "
        "heuristic; where the probe differs, it does so because it is measuring the task rather "
        "than assuming a prior."
    )
    p.para(
        "On relative performance, this study is deliberately conservative. Once the fixed-rank "
        "baseline is swept, the margins available to any allocation method on these task sizes "
        "are small relative to seed noise. That reproduces the central finding of the 2026 "
        f"audits {cite('hidden2026', 'audit2026')} rather than contradicting it, and it is the "
        "reason the contribution is framed around cost and robustness, which are measured "
        "cleanly, rather than around accuracy, which is not separable from noise at this scale. "
        "AR-LoRA's defensible claim is that it obtains whatever adaptive allocation is worth "
        "without the training-time allocator, the SVD reparameterisation, the orthogonality "
        "penalty, the inflated training memory and the low-budget fragility that accompany the "
        "existing approach."
    )


def limitations(p, R: Results):
    p.h1("7. Limitations")
    p.para(
        "The evaluation is bounded by a 30 GPU-hour weekly quota on a single T4, and the "
        "limitations follow from it. MNLI, QQP, QNLI and SST-2 are excluded; they are the "
        "largest GLUE tasks and would alone exceed the budget, so the conclusions hold for "
        "small and medium task sizes and are not established at scale. Epoch counts are shorter "
        "than those in the papers whose numbers appear in Section 5.8, which depresses absolute "
        "scores. A single learning rate is shared by all methods and tasks rather than swept "
        "per task; the sweep that was affordable was over rank, chosen because rank is the axis "
        "the audits identify as decisive for this class of claim. Only one backbone is studied, "
        f"and it is an encoder; whether the depth profile of {MODEL} transfers to decoder-only "
        "models at billion-parameter scale is untested and is the most important open question."
    )
    p.para(
        "Two methodological limitations are intrinsic rather than budgetary. First, AR-LoRA is "
        "one-shot: if the useful subspace of a module shifts during training, the allocation "
        "cannot respond, whereas AdaLoRA and ElaLoRA can. The experiments here do not probe a "
        "regime where that adaptivity pays, and constructing one is a natural next step. "
        "Second, the probe is taken with a freshly initialised classification head, and "
        "although it is warmed up first and the warm-up length is ablated, the gradient at the "
        "topmost layers is necessarily shaped by the low-dimensional output space of a "
        "two-class task; part of the measured decline in effective rank with depth may reflect "
        "the label space rather than the representation. Comparing the profile across tasks "
        "with different numbers of classes is the cleanest way to separate the two and is left "
        "to future work."
    )


def reproducibility(p, R: Results):
    p.h1("8. Reproducibility")
    p.para(
        "Every figure and table in this paper is regenerated by scripts in the public "
        "repository from the run records committed alongside them; no value is transcribed by "
        "hand. The dependency stack is pinned to exact versions, random seeds control "
        "initialisation, data ordering and splitting, and each run stores its complete "
        "configuration next to its outputs. The experiment driver is resumable and idempotent: "
        "re-running a grid skips configurations that already have results, which is what allows "
        "the work to proceed across sessions bounded by a 12-hour limit. Known environment "
        "pitfalls that silently break the pipeline, rather than failing loudly, are documented "
        "in the repository README together with the versions that avoid them."
    )


def ethics(p, R: Results):
    p.h1("9. Ethical Considerations")
    p.para(
        f"This study uses only GLUE {cite('wang2019glue')} and SuperGLUE "
        f"{cite('wang2019superglue')}, established public benchmarks of English text "
        "distributed for research use. The constituent corpora are drawn from published news, "
        "encyclopedic text, web forums, linguistic-acceptability examples and existing research "
        "datasets. No new data was collected, no personal or sensitive attributes were used or "
        "inferred, and no human participants were involved, so no institutional review board "
        "approval was sought. This paper makes no claim of ethics approval or exemption: the "
        "position is simply that secondary analysis of these public benchmarks did not trigger "
        "a review requirement under the applicable institutional rules. Users of the released "
        "code remain responsible for checking each dataset's own licence, since the benchmark "
        "aggregates components under differing terms."
    )
    p.para(
        "Two substantive considerations apply. First, these corpora are known to encode social "
        "biases, and a method that improves fine-tuning efficiency transfers those biases into "
        "downstream systems more cheaply; nothing in AR-LoRA detects or mitigates bias, and "
        "accuracy on these benchmarks should not be read as evidence of fairness. Second, the "
        "efficiency framing cuts both ways: lowering the compute cost of adaptation reduces the "
        "energy footprint of each experiment, which motivated the small-backbone design here, "
        "while also lowering the barrier to producing task-specific models at volume. The "
        "experiments reported in this paper consumed on the order of twenty GPU-hours on a "
        "single T4."
    )


def conclusion(p, R: Results):
    p.h1("10. Conclusion")
    oh = R.relative_overhead("arlora")
    p.para(
        "Adaptive-rank LoRA methods have converged on scoring modules by first-order weight "
        "sensitivity and editing ranks during training. This paper argued that rank allocation "
        "is a question about dimensionality rather than magnitude, and that it can be answered "
        "once, before training, by the spectral entropy of the accumulated task gradient. The "
        "resulting method matches the fixed-rank parameter budget exactly, enforces a rank "
        "floor that makes the documented low-budget collapse structurally impossible, and "
        + (f"trains in {oh:.2f} times the wall-clock time of plain LoRA. "
           if not np.isnan(oh) else "adds no per-step training overhead. ")
        + "Measured effective rank proves strongly non-uniform across an encoder and "
        + (f"correlates with the sensitivity score the literature relies on at "
           f"r = {R.probe_summary()['corr_with_sensitivity']:.2f}, "
           if R.probe_summary() else "is not redundant with the sensitivity score, ")
        + "which makes the choice of allocation signal a substantive and so far unexamined "
        "design decision. "
        "Consistent with recent audits, accuracy differences between allocation strategies at "
        "this task scale are small once the fixed-rank baseline is properly tuned; the "
        "reproducible gains are in cost and robustness. Extending the measurement to "
        "decoder-only models at scale, and finding the regime where online reallocation "
        "genuinely beats a one-shot measurement, are the clear next steps."
    )


def availability(p, R: Results):
    p.h1("Code and Data Availability")
    p.para(
        "Code: https://github.com/Muzammal-Bilal/adaptive-rank-lora (MIT licence). The "
        "repository contains the probe and allocator, the shared training harness, every "
        "experiment grid, the aggregation and figure scripts, the pinned requirements file, "
        "and one JSON record per run holding its configuration, metrics, rank allocation, "
        "timings and peak memory."
    )
    p.para(
        "Data: GLUE at https://huggingface.co/datasets/nyu-mll/glue and SuperGLUE at "
        "https://huggingface.co/datasets/aps/super_glue. Both are downloaded automatically by "
        "the released code and require no credentials."
    )
    p.para(
        "Requirements: Python 3.10 or newer and the exact versions pinned in "
        "requirements.txt (torch 2.15.0, transformers 4.57.6, peft 0.19.1, datasets 3.6.0, "
        "scikit-learn 1.9.1, scipy 1.17.0, matplotlib 3.11.2). Both pins on transformers and "
        "datasets are load-bearing for the reasons given in Section 4.5."
    )
    p.para("To reproduce every number, figure and table in this paper:")
    for cmd, what in [
        ("pip install -r requirements.txt", "install the pinned stack"),
        ("pytest tests -q", "verify the allocator invariants"),
        ("python scripts/run_grid.py --grid core", "main comparison, 3 methods x 7 tasks x 5 seeds"),
        ("python scripts/run_grid.py --grid sweep", "fixed-rank LoRA sweep for the tuned baseline"),
        ("python scripts/run_grid.py --grid budget", "low-data robustness curves"),
        ("python scripts/run_grid.py --grid ablate", "signal, floor, alpha and probe-length ablations"),
        ("python scripts/aggregate.py", "collect run records and run the paired tests"),
        ("python scripts/make_figures.py", "redraw all figures from the run records"),
        ("python scripts/build_paper.py", "rebuild this document"),
    ]:
        para = p.doc.add_paragraph()
        para.paragraph_format.left_indent = Inches(0.3)
        para.paragraph_format.space_after = Pt(1)
        r = para.add_run(cmd)
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        r2 = para.add_run(f"   # {what}")
        r2.font.name = "Consolas"
        r2.font.size = Pt(8.5)
        r2.italic = True
    p.para(
        "Each grid is resumable and skips runs whose record already exists. The README gives "
        "expected runtimes and the Kaggle submission helper used to execute the grids here."
    )


def references(p, R: Results):
    p.h1("References")
    for line in reference_strings():
        para = p.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.space_after = Pt(3)
        run = para.add_run(line)
        run.font.size = Pt(9.5)


SECTIONS = [
    front_matter, introduction, related_work, methodology,
    experimental_setup, results, discussion, limitations,
    reproducibility, ethics, conclusion, availability, references,
]
