"""Compatibility shims for interpreters newer than the pinned dependency stack.

The pinned stack (transformers 4.57 / datasets 3.6) is the combination that runs on
Kaggle's Python 3.11 images and produced every reported result. These shims only let
the same code run on a newer local interpreter; each one checks the condition it
fixes and does nothing when the underlying library already behaves correctly.
"""

from __future__ import annotations

import inspect
import sys


def patch_datasets_pickler() -> bool:
    """Widen ``datasets.utils._dill.Pickler._batch_setitems`` for CPython 3.14.

    datasets<4 overrides this hook with the historical ``(self, items)`` signature.
    CPython 3.14 began passing the dict being pickled as a second argument, so the
    override raises ``TypeError`` during dataset fingerprinting and every
    ``load_dataset`` call fails. Returns True when a patch was applied.
    """
    if sys.version_info < (3, 14):
        return False
    try:
        import dill
        from datasets.fingerprint import Hasher
        from datasets.utils import _dill
    except Exception:  # noqa: BLE001 - datasets may not be installed at all
        return False

    pickler = getattr(_dill, "Pickler", None)
    original = getattr(pickler, "_batch_setitems", None)
    if pickler is None or original is None:
        return False
    try:
        if len(inspect.signature(original).parameters) >= 3:
            return False  # already accepts the new argument
    except (TypeError, ValueError):
        return False

    # The override cannot simply delegate: it forwards to the parent with the old
    # arity too, so the whole method is reimplemented here.
    parent = dill.Pickler._batch_setitems
    try:
        parent_arity = len(inspect.signature(parent).parameters)
    except (TypeError, ValueError):
        parent_arity = 3

    def _batch_setitems(self, items, obj=None):  # noqa: ANN001
        # datasets sorts dict items so key order cannot perturb a cache fingerprint.
        try:
            items = sorted(items)
        except Exception:  # noqa: BLE001 - unorderable keys fall back to hashing
            items = sorted(items, key=lambda kv: Hasher.hash(kv[0]))
        if parent_arity >= 3:
            return parent(self, items, obj)
        return parent(self, items)

    pickler._batch_setitems = _batch_setitems
    return True


def apply_all() -> dict[str, bool]:
    return {"datasets_pickler": patch_datasets_pickler()}
