"""Threshold the saved ensemble with conservative bounds on unscored trees."""
import math

import numpy as np
from scipy.special import expit

from features import FEATURE


WEAK_SIMILARITY = {
    "compact_edit": 0.55, "compact_ratio": 0.74, "full_name_ratio": 0.80,
    "token_sort": 0.74, "first_token_ratio": 0.80,
}
WEAK_WITHOUT = ("tfidf", "from_token", "date_exact_certain", "date_exact_ambiguous", "address_same")


def highest_leaf(nodes, ranges, position=0):
    node = nodes[position]
    if node["is_leaf"]:
        return float(node["value"])
    interval = ranges.get(node["feature_idx"])
    if interval is not None:
        low, high = interval
        split = node["num_threshold"]
        if high <= split:
            return highest_leaf(nodes, ranges, node["left"])
        if low > split:
            return highest_leaf(nodes, ranges, node["right"])
    return max(highest_leaf(nodes, ranges, node["left"]),
               highest_leaf(nodes, ranges, node["right"]))


class ThresholdScorer:
    """Skip work only when the same saved ensemble must reject a pair."""

    def __init__(self, model, threshold):
        self.model = model
        self.threshold = threshold
        self.logit = math.log(threshold / (1 - threshold)) if 0 < threshold < 1 else None
        if self.logit is None:
            return
        # These sklearn internals are version-pinned in requirements.txt. They use the
        # same compiled tree traversal as predict_proba, with the same tree order.
        self.trees = model._predictors
        self.baseline = model._baseline_prediction.item()
        nodes = [group[0].nodes for group in self.trees]
        leaf_maxima = [highest_leaf(tree, {}) for tree in nodes]
        self.remaining = np.r_[np.cumsum(leaf_maxima[::-1])[::-1], 0]
        largest_sum = abs(self.baseline) + sum(float(np.max(np.abs(tree["value"]))) for tree in nodes)
        self.padding = 8 * np.finfo(np.float64).eps * len(nodes) * max(1, largest_sum)

        self.weak_ranges = {FEATURE[key]: (-np.inf, float(np.float32(value)))
                            for key, value in WEAK_SIMILARITY.items()}
        self.weak_ranges.update({FEATURE[key]: (0.0, 0.0) for key in WEAK_WITHOUT})
        weak_maximum = self.baseline + sum(highest_leaf(tree, self.weak_ranges) for tree in nodes)
        self.skip_weak = weak_maximum + self.padding < self.logit

    def accept(self, x):
        result = np.zeros(len(x), dtype=bool)
        if not len(x):
            return result
        if self.logit is None:
            return self.model.predict_proba(x)[:, 1] >= self.threshold
        if self.skip_weak:
            weak = np.ones(len(x), dtype=bool)
            for column, (low, high) in self.weak_ranges.items():
                if low == high:
                    weak &= x[:, column] == high
                else:
                    weak &= x[:, column] <= high
            indices = np.flatnonzero(~weak)
        else:
            indices = np.arange(len(x))

        if not indices.size:
            return result

        values = np.asarray(x[indices], dtype=np.float64, order="C")
        raw = np.full((len(indices), 1), self.baseline, dtype=np.float64)
        start = 0
        for end in sorted({min(35, len(self.trees)), min(50, len(self.trees)), len(self.trees)}):
            self.model._predict_iterations(values, self.trees[start:end], raw, False, 1)
            if end == len(self.trees):
                result[indices] = expit(raw[:, 0]) >= self.threshold
                break
            keep = raw[:, 0] + self.remaining[end] + self.padding >= self.logit
            if not keep.any():
                break
            indices, values, raw = indices[keep], values[keep], raw[keep]
            start = end
        return result
