"""Prespecified contrasts. Aggregate decisions within each fit before averaging across fits."""
from collections import OrderedDict
import numpy as np

from registry import BUDGETS


def build(correct):
    comparisons = OrderedDict()

    def low(name, b=None):
        if b is None:
            return sum(low(name, z) for z in BUDGETS) / len(BUDGETS)
        if name in ("null", "large_null"):
            return sum(low(name+str(k), b) for k in range(3))/3
        return correct[f"low/{name}/{b}"]

    def add(family, key, a, b, margin=0.):
        left, right = np.broadcast_arrays(a, b)
        assert left.ndim == 2 and key not in comparisons
        comparisons[key] = (family, left.astype("d") - right.astype("d"), margin)

    for control in ("score", "score_matched", "null", "gold", "gold_matched"):
        add("primary", "aligned - " + control, low("aligned"), low(control))
    add("specificity", "aligned - reverse", low("aligned"), low("reverse"))

    for method in ("gold20", "gold28"):
        add("practical", f"aligned64 - {method}_256", low("aligned", 64), low(method, 256), -1.)
    add("practical", "ordered25 - ordered28", correct["full/ordered25"], correct["full/ordered28"], -1.)
    add("practical", "adapter features - scores", correct["adapter/features/direct"],
        correct["adapter/scores/direct"])

    for control in ("self_only", "self_score", "prior", "partial", "hidden_only", "gold20", "gold28"):
        add("diagnostic", "aligned - " + control, low("aligned"), low(control))
    for method in ("large_score", "large_score_matched", "large_null", "aligned"):
        add("diagnostic", "large_aligned - " + method, low("large_aligned"), low(method))
    for size in BUDGETS:
        for method in ("gold", "score", "null", "reverse", "gold20", "gold28",
                       "large_aligned", "self_only"):
            add("by_budget", f"aligned{size} - {method}_{size}", low("aligned", size), low(method, size))
    for b in (16, 256):
        for control in ("gold20", "gold28"):
            if b != 256:
                add("by_budget", f"aligned{b} - {control}_256", low("aligned", b), low(control, 256))
    for name in ("gold20", "gold28"):
        add("diagnostic", name + "_64 - " + name + "_256", low(name, 64), low(name, 256))
    for control in ("ordinary", "one_order", "fake_order", "original28", "ordered20", "ordered14"):
        add("ordered", "ordered25 - " + control, correct["full/ordered25"], correct["full/"+control])
    for role in ("teacher", "large"):
        for control in ("score", "null", "blend", "prior"):
            add("full", f"{role}_aligned - {control}", correct[f"full/{role}_aligned"],
                correct[f"full/{role}_{control}"])
        add("full", role + "_aligned - ordered25", correct[f"full/{role}_aligned"],
            correct["full/ordered25"])
        add("full", "ordered25 - " + role, correct["full/ordered25"], correct["ref/"+role])
    for control in ("frozen", "labels", "scores", "shuffle"):
        for head in ("direct", "adj", "matched", "ordered"):
            if head == "direct" and control == "scores":
                continue
            add("adapter", f"adapter features - {control} {head}", correct["adapter/features/"+head],
                correct[f"adapter/{control}/{head}"])
    for k in ("teacher", "large", "teacher_calibrated", "large_calibrated", "nli", "student"):
        add("external_model", "live delta20 - "+k, correct["live/delta20"], correct[f"ref/{k}"])
        add("external_model", "live ordered25 - "+k, correct["live/ordered25"], correct[f"ref/{k}"])
    return comparisons
