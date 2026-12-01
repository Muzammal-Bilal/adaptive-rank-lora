"""GLUE and SuperGLUE loading, formatting and splitting.

Test labels for both benchmarks are withheld, so the official validation split is
used as the held-out test set and an inner development split is carved out of the
training data for checkpoint selection. No run ever selects on the reported split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from datasets import DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class TaskSpec:
    name: str
    benchmark: str  # glue | super_glue
    keys: tuple[str, ...]  # columns forming the input pair
    num_labels: int
    metric: str  # primary metric reported in the paper
    extra_metrics: tuple[str, ...] = ()
    max_length: int = 128
    epochs: int = 10
    is_regression: bool = False
    batch_size: int = 32
    hf_config: str = field(default="")

    @property
    def config_name(self) -> str:
        return self.hf_config or self.name


# Epoch counts are set by the Kaggle quota: 30 GPU-hours per week has to cover the
# main grid, a rank sweep, the low-budget study and the ablations. Published GLUE
# recipes use up to 20 epochs on the small tasks; the shortfall is a stated limitation.
TASKS: dict[str, TaskSpec] = {
    "rte": TaskSpec("rte", "glue", ("sentence1", "sentence2"), 2, "accuracy", epochs=10),
    "mrpc": TaskSpec("mrpc", "glue", ("sentence1", "sentence2"), 2, "f1", ("accuracy",), epochs=10),
    "stsb": TaskSpec(
        "stsb", "glue", ("sentence1", "sentence2"), 1, "pearson", ("spearman",),
        epochs=10, is_regression=True,
    ),
    "cola": TaskSpec("cola", "glue", ("sentence",), 2, "matthews", ("accuracy",), epochs=10),
    "sst2": TaskSpec("sst2", "glue", ("sentence",), 2, "accuracy", epochs=3),
    "cb": TaskSpec(
        "cb", "super_glue", ("premise", "hypothesis"), 3, "f1_macro", ("accuracy",),
        max_length=256, epochs=15,
    ),
    "wic": TaskSpec("wic", "super_glue", ("sentence1", "sentence2"), 2, "accuracy", epochs=10),
    "boolq": TaskSpec(
        "boolq", "super_glue", ("question", "passage"), 2, "accuracy",
        max_length=256, epochs=5, batch_size=16,
    ),
}

# Dataset repositories are tried in order; hubs rename these periodically.
_REPO_CANDIDATES = {
    "glue": ("nyu-mll/glue", "glue"),
    "super_glue": ("aps/super_glue", "super_glue", "nyu-mll/super_glue"),
}


def _load_raw(spec: TaskSpec) -> DatasetDict:
    """Try each known repository id.

    ``trust_remote_code`` is required by datasets<3 for the script-based SuperGLUE
    repositories and was removed in datasets>=4, so both call styles are attempted.
    """
    errors = []
    for repo in _REPO_CANDIDATES[spec.benchmark]:
        for kwargs in ({}, {"trust_remote_code": True}):
            try:
                return load_dataset(repo, spec.config_name, **kwargs)
            except Exception as exc:  # noqa: BLE001 - surface every attempt if all fail
                errors.append(f"{repo} {kwargs or '{}'}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        f"Could not load {spec.benchmark}/{spec.config_name}. Attempts:\n  " + "\n  ".join(errors)
    )


def _format_pair(spec: TaskSpec, batch: dict) -> tuple[list[str], list[str] | None]:
    if spec.name == "wic":
        # Prefixing the target word is the standard WiC encoder formatting.
        first = [f"{w}: {s}" for w, s in zip(batch["word"], batch["sentence1"])]
        return first, list(batch["sentence2"])
    if len(spec.keys) == 1:
        return list(batch[spec.keys[0]]), None
    return list(batch[spec.keys[0]]), list(batch[spec.keys[1]])


def build_datasets(
    spec: TaskSpec,
    tokenizer: PreTrainedTokenizerBase,
    seed: int,
    train_n: int | None = None,
    inner_dev_fraction: float = 0.1,
    max_inner_dev: int = 1000,
) -> DatasetDict:
    """Tokenize and split one task.

    ``train_n`` subsamples the training pool, which drives the low-budget
    robustness study. Subsampling happens before the inner split so the inner
    development set shrinks with the budget rather than leaking extra data.
    """
    raw = _load_raw(spec)
    train_full = raw["train"]
    test_split = raw["validation"]

    if train_n is not None and train_n < len(train_full):
        train_full = train_full.shuffle(seed=seed).select(range(train_n))

    n_dev = min(max_inner_dev, max(16, int(len(train_full) * inner_dev_fraction)))
    n_dev = min(n_dev, len(train_full) // 2)
    split = train_full.train_test_split(test_size=n_dev, seed=seed)

    def tokenize(batch):
        first, second = _format_pair(spec, batch)
        enc = tokenizer(
            first,
            second,
            truncation=True,
            max_length=spec.max_length,
            padding=False,
        )
        enc["labels"] = (
            [float(x) for x in batch["label"]] if spec.is_regression else list(batch["label"])
        )
        return enc

    out = DatasetDict(train=split["train"], inner_dev=split["test"], test=test_split)
    # The tokenizer declares which inputs its model consumes; DeBERTa-v3 wants
    # token_type_ids while RoBERTa does not, so the column set is not hard-coded.
    keep = [*tokenizer.model_input_names, "labels"]
    for name, ds in out.items():
        tokenized = ds.map(tokenize, batched=True, remove_columns=ds.column_names)
        drop = [c for c in tokenized.column_names if c not in keep]
        # Deliberately left in plain Python lists: with_format("torch") routes through
        # datasets' torch formatter, which imports torchvision.io.VideoReader and fails
        # on image builds where that symbol is absent. The collator makes the tensors.
        out[name] = tokenized.remove_columns(drop)
    return out
