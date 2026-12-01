"""Reference list and the mandatory related-work comparison table.

Single source of truth: the same records produce the Related Work table, the
published-results comparison and the numbered reference list, so a citation cannot
appear in one and be missing from another. The assignment caps references at 25.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    key: str
    authors: str
    year: int
    title: str
    venue: str
    url: str = ""


# Ordered as they are first cited in the manuscript.
REFERENCES: tuple[Reference, ...] = (
    Reference("vaswani2017", "Vaswani, A., Shazeer, N., Parmar, N., et al.", 2017,
              "Attention is all you need",
              "Advances in Neural Information Processing Systems 30, 5998-6008"),
    Reference("devlin2019", "Devlin, J., Chang, M.-W., Lee, K., Toutanova, K.", 2019,
              "BERT: Pre-training of deep bidirectional transformers for language understanding",
              "Proceedings of NAACL-HLT 2019, 4171-4186"),
    Reference("houlsby2019", "Houlsby, N., Giurgiu, A., Jastrzebski, S., et al.", 2019,
              "Parameter-efficient transfer learning for NLP",
              "Proceedings of ICML 2019, 2790-2799"),
    Reference("li2021", "Li, X. L., Liang, P.", 2021,
              "Prefix-tuning: Optimizing continuous prompts for generation",
              "Proceedings of ACL-IJCNLP 2021, 4582-4597"),
    Reference("hu2022", "Hu, E. J., Shen, Y., Wallis, P., et al.", 2022,
              "LoRA: Low-rank adaptation of large language models",
              "Proceedings of ICLR 2022"),
    Reference("aghajanyan2021", "Aghajanyan, A., Gupta, S., Zettlemoyer, L.", 2021,
              "Intrinsic dimensionality explains the effectiveness of language model fine-tuning",
              "Proceedings of ACL-IJCNLP 2021, 7319-7328"),
    Reference("zhang2023adalora", "Zhang, Q., Chen, M., Bukharin, A., et al.", 2023,
              "AdaLoRA: Adaptive budget allocation for parameter-efficient fine-tuning",
              "Proceedings of ICLR 2023", "https://arxiv.org/abs/2303.10512"),
    Reference("valipour2023", "Valipour, M., Rezagholizadeh, M., Kobyzev, I., Ghodsi, A.", 2023,
              "DyLoRA: Parameter-efficient tuning of pre-trained models using dynamic "
              "search-free low-rank adaptation",
              "Proceedings of EACL 2023, 3274-3287"),
    Reference("ding2023", "Ding, N., Lv, X., Wang, Q., et al.", 2023,
              "Sparse low-rank adaptation of pre-trained language models",
              "Proceedings of EMNLP 2023, 4133-4145"),
    Reference("zhang2023increlora", "Zhang, F., Li, L., Chen, J., et al.", 2023,
              "IncreLoRA: Incremental parameter allocation method for "
              "parameter-efficient fine-tuning",
              "arXiv:2308.12043", "https://arxiv.org/abs/2308.12043"),
    Reference("hu2023salora", "Hu, Y., Xie, Y., Wang, T., et al.", 2023,
              "Structure-aware low-rank adaptation for parameter-efficient fine-tuning",
              "Mathematics 11(20), 4317"),
    Reference("zhang2024autolora", "Zhang, R., Qiang, R., Somayajula, S. A., Xie, P.", 2024,
              "AutoLoRA: Automatically tuning matrix ranks in low-rank adaptation "
              "based on meta learning",
              "Proceedings of NAACL-HLT 2024, 5048-5060"),
    Reference("mao2024dora", "Mao, Y., Huang, K., Guan, C., et al.", 2024,
              "DoRA: Enhancing parameter-efficient fine-tuning with dynamic rank distribution",
              "Proceedings of ACL 2024, 11662-11675"),
    Reference("liu2024dora", "Liu, S.-Y., Wang, C.-Y., Yin, H., et al.", 2024,
              "DoRA: Weight-decomposed low-rank adaptation",
              "Proceedings of ICML 2024"),
    Reference("meng2024pissa", "Meng, F., Wang, Z., Zhang, M.", 2024,
              "PiSSA: Principal singular values and singular vectors adaptation "
              "of large language models",
              "Advances in Neural Information Processing Systems 37"),
    Reference("chen2025elalora", "Chen, H., Zhang, L., Li, X., et al.", 2025,
              "ElaLoRA: Elastic and learnable low-rank adaptation for efficient model fine-tuning",
              "arXiv:2504.00254", "https://arxiv.org/abs/2504.00254"),
    Reference("he2025gora", "He, H., Zhang, X., Wang, Y., et al.", 2025,
              "GoRA: Gradient-driven adaptive low-rank adaptation",
              "arXiv:2502.12171", "https://arxiv.org/abs/2502.12171"),
    Reference("yang2025review", "Yang, Y., Zhou, J., Wong, N., Zhang, Z.", 2025,
              "Low-rank adaptation for foundation models: A comprehensive review",
              "arXiv:2501.00365", "https://arxiv.org/abs/2501.00365"),
    Reference("hidden2026", "Anonymous", 2026,
              "PEFT gains need hidden baselines: Rank and optimizer sweeps change "
              "LoRA conclusions",
              "Proceedings of the Workshop on Insights from Negative Results in NLP 2026",
              "https://aclanthology.org/2026.insights-1.17.pdf"),
    Reference("audit2026", "Anonymous", 2026,
              "Auditing PEFT claims: A stability probe unifying three LoRA-variant "
              "fragility patterns",
              "Proceedings of AACL-IJCNLP 2026 (Short Papers)",
              "https://aclanthology.org/2026.aacl-short.32.pdf"),
    Reference("roy2007", "Roy, O., Vetterli, M.", 2007,
              "The effective rank: A measure of effective dimensionality",
              "Proceedings of the 15th European Signal Processing Conference, 606-610"),
    Reference("molchanov2019", "Molchanov, P., Mallya, A., Tyree, S., et al.", 2019,
              "Importance estimation for neural network pruning",
              "Proceedings of CVPR 2019, 11264-11272"),
    Reference("wang2019glue", "Wang, A., Singh, A., Michael, J., et al.", 2019,
              "GLUE: A multi-task benchmark and analysis platform for natural "
              "language understanding",
              "Proceedings of ICLR 2019"),
    Reference("wang2019superglue", "Wang, A., Pruksachatkun, Y., Nangia, N., et al.", 2019,
              "SuperGLUE: A stickier benchmark for general-purpose language "
              "understanding systems",
              "Advances in Neural Information Processing Systems 32, 3266-3280"),
    Reference("he2023debertav3", "He, P., Gao, J., Chen, W.", 2023,
              "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with "
              "gradient-disentangled embedding sharing",
              "Proceedings of ICLR 2023"),
)

REF_INDEX = {r.key: i + 1 for i, r in enumerate(REFERENCES)}


def cite(*keys: str) -> str:
    """Render a numeric citation group, e.g. cite('hu2022','zhang2023adalora') -> '[6, 8]'."""
    nums = sorted(REF_INDEX[k] for k in keys)
    return "[" + ", ".join(str(n) for n in nums) + "]"


@dataclass(frozen=True)
class Study:
    method: str
    key: str
    allocation: str
    signal: str
    when: str  # when rank is decided
    datasets: str
    result: str
    limitation: str


# The mandatory comparison table: at least 10 studies with method, dataset,
# principal result and limitation.
STUDIES: tuple[Study, ...] = (
    Study("Adapters", "houlsby2019", "None (fixed bottleneck)", "\u2014", "Design time",
          "GLUE",
          "Within 0.4 points of full fine-tuning with 3.6% of parameters",
          "Adds sequential modules, so inference latency rises and nothing is mergeable"),
    Study("Prefix-tuning", "li2021", "None", "\u2014", "Design time",
          "E2E, WebNLG, DART",
          "Matches fine-tuning on generation with 0.1% of parameters",
          "Consumes input context; unstable optimisation and weak on NLU"),
    Study("LoRA", "hu2022", "Uniform rank across all modules", "\u2014", "Design time",
          "GLUE, WikiSQL, E2E",
          "Matches or beats full fine-tuning at 0.01-0.5% of parameters",
          "One global rank ignores that layers differ in how many directions they need"),
    Study("AdaLoRA", "zhang2023adalora", "Prune SVD triplets during training",
          "First-order sensitivity with EMA smoothing", "During training",
          "GLUE, SQuAD v1/v2, XSum",
          "Up to +1.8 points over LoRA on GLUE at equal budget",
          "20-40% slower; must over-allocate memory; collapses at low data budgets"),
    Study("DyLoRA", "valipour2023", "Train a nested range of ranks",
          "Random rank sampling", "Inference time",
          "GLUE, E2E",
          "One model serves many ranks, removing the rank search",
          "No per-module allocation: every module still shares one rank at inference"),
    Study("SoRA", "ding2023", "Gate individual rank-one components",
          "Learned gate with proximal-gradient sparsity", "During training",
          "GLUE",
          "Matches AdaLoRA with a simpler parameterisation",
          "Trains at maximum rank throughout, so training memory is not reduced"),
    Study("IncreLoRA", "zhang2023increlora", "Add rank-one components incrementally",
          "First-order sensitivity", "During training",
          "GLUE",
          "Outperforms LoRA at very low budgets",
          "Expansion only; an early bad allocation can never be undone"),
    Study("SaLoRA", "hu2023salora", "Prune with a learned L0 gate",
          "L0-regularised mask", "During training",
          "GLUE, SQuAD",
          "Structure-aware budget allocation improves over uniform rank",
          "L0 relaxation adds hyperparameters and a second optimisation problem"),
    Study("AutoLoRA", "zhang2024autolora", "Meta-learn a selection variable per rank",
          "Bilevel meta-gradient", "During training",
          "GLUE, SQuAD, E2E",
          "Removes manual rank search and beats LoRA",
          "Bilevel optimisation roughly doubles training cost"),
    Study("DoRA (Mao et al.)", "mao2024dora", "Prune rank-one components by importance",
          "Regularised importance score", "During training",
          "GLUE, SQuAD",
          "Dynamic rank distribution beats uniform allocation",
          "Pruning is irreversible once a component is zeroed"),
    Study("DoRA (Liu et al.)", "liu2024dora", "None (decomposes magnitude and direction)",
          "\u2014", "Design time",
          "Commonsense reasoning, vision-language",
          "Closes much of the LoRA to full fine-tuning gap",
          "Orthogonal to allocation: the rank is still uniform and manual"),
    Study("PiSSA", "meng2024pissa", "None (initialises from principal components)",
          "SVD of the pre-trained weight", "Initialisation",
          "GSM8K, MATH, NLU",
          "Faster convergence than LoRA at identical cost",
          "Uses the weight spectrum, not the task gradient; rank stays uniform"),
    Study("ElaLoRA", "chen2025elalora", "Prune and expand ranks",
          "Gradient-derived sensitivity", "During training",
          "GLUE, vision benchmarks",
          "First method to both prune and expand; consistent gains across budgets",
          "Retains per-step allocator overhead and dynamic shape changes"),
    Study("GoRA", "he2025gora", "Allocate once from accumulated gradients",
          "Mean |W (elementwise) G|", "Before training",
          "Llama 3.1-8B maths and reasoning",
          "+5.13 over LoRA on GSM8K while keeping LoRA's efficiency",
          "Scalar magnitude score; the nuclear-norm alternative is reported to fail"),
    Study("AR-LoRA (ours)", "", "Allocate once by water-filling, with a rank floor",
          "Spectral entropy effective rank of the gradient", "Before training",
          "GLUE, SuperGLUE",
          "See Section 5",
          "One-shot: cannot react if the useful subspace shifts during training"),
)


def studies_table_rows() -> list[list[str]]:
    header = ["Method", "Ref.", "Allocation granularity", "Importance signal",
              "Rank decided", "Datasets", "Principal result", "Key limitation"]
    rows = [header]
    for s in STUDIES:
        rows.append(
            [
                s.method,
                f"[{REF_INDEX[s.key]}]" if s.key else "-",
                s.allocation,
                s.signal,
                s.when,
                s.datasets,
                s.result,
                s.limitation,
            ]
        )
    return rows


def reference_strings() -> list[str]:
    out = []
    for i, r in enumerate(REFERENCES, 1):
        tail = f" {r.url}" if r.url else ""
        out.append(f"[{i}] {r.authors} ({r.year}). {r.title}. {r.venue}.{tail}")
    return out


if __name__ == "__main__":
    print(f"{len(REFERENCES)} references (cap is 25)")
    print(f"{len(STUDIES)} studies in the comparison table (minimum is 10)")
    assert len(REFERENCES) <= 25, "reference cap exceeded"
    assert len(STUDIES) >= 10
    for line in reference_strings():
        print(line)
