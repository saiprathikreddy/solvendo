"""Measure candidate recall and nested grouped CV, then export the model and claims."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from candidates import CONTACT, TOKEN, TRIGRAM, CandidateIndex
from features import FEATURE, FEATURE_NAMES, PairFeatures, group_starts
from normalization import read_register


SEED = 5149
OUTER_FOLDS = 5
INNER_FOLDS = 4
HARD_NEGATIVES = 28
OTHER_NEGATIVES = 12


def read_key(path, a, b):
    ids_a = {record.record_id: i for i, record in enumerate(a)}
    ids_b = {record.record_id: i for i, record in enumerate(b)}
    truth = {}
    with open(path, encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            i = ids_a[row["a_record_id"].strip()]
            targets = truth.setdefault(i, set())
            target = row["b_record_id"].strip()
            if target:
                targets.add(ids_b[target])
    return truth


def labeled_candidates(a, b, truth):
    index = CandidateIndex(b)
    features = PairFeatures(a, b)
    data, labels, source, target = [], [], [], []
    discovered = set()
    reach = dict.fromkeys(("trigram", "token", "contact"), 0)
    for batch in index.batches(a, sorted(truth)):
        if not len(batch.a):
            continue
        y = np.fromiter(
            (j in truth[i] for i, j in zip(batch.a, batch.b)), dtype=bool, count=len(batch.a)
        )
        discovered.update(zip(batch.a[y].tolist(), batch.b[y].tolist()))
        for label, block in (("trigram", TRIGRAM), ("token", TOKEN), ("contact", CONTACT)):
            reach[label] += int(np.count_nonzero(batch.paths[y] & block))
        data.append(features.build(batch))
        labels.append(y)
        source.append(batch.a)
        target.append(batch.b)

    gold = {(i, j) for i, targets in truth.items() for j in targets}
    if not discovered:
        raise ValueError("Candidate generation found no labeled positive pairs")
    y = np.concatenate(labels)
    print(json.dumps({
        "sample_a_rows": len(truth), "true_pairs": len(gold), "candidate_pairs": int(y.size),
        "true_pairs_retrieved": len(discovered), "candidate_recall": len(discovered) / len(gold),
        "true_pairs_by_path": reach,
    }), flush=True)
    return np.concatenate(data), y, np.concatenate(source), np.concatenate(target), gold - discovered


def training_rows(x, y, groups):
    """Keep all positives, confusing negatives, and a spread of the remaining negatives."""
    def column(name):
        return np.nan_to_num(x[:, FEATURE[name]], nan=0.0)

    priority = (
        column("compact_edit") + 0.20 * column("token_sort") + 0.15 * column("tfidf")
        + 0.32 * column("address_same") + 0.28 * column("date_exact_certain")
        + 0.20 * column("date_exact_ambiguous") + 0.08 * column("year_same")
        + 0.06 * column("city_prefix_same") - 0.20 * column("jurisdiction_diff")
    )
    keep = y.copy()
    starts = group_starts(groups)
    for lo, hi in zip(starts, np.r_[starts[1:], len(y)]):
        negatives = np.flatnonzero(~y[lo:hi]) + lo
        order = np.argsort(-priority[negatives], kind="stable")
        selected = negatives[order[:HARD_NEGATIVES]]
        rest = negatives[order[HARD_NEGATIVES:]]
        spread = np.linspace(0, len(rest) - 1, min(OTHER_NEGATIVES, len(rest)), dtype=np.intp)
        keep[selected] = True
        keep[rest[spread]] = True
    return keep


def fit(x, y):
    if not y.any() or y.all():
        raise ValueError("Every model training split needs both positive and negative pairs")
    estimator = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.08, max_leaf_nodes=15, max_depth=5,
        min_samples_leaf=15, l2_regularization=2.0,
        early_stopping=False, random_state=SEED,
    )
    return estimator.fit(x, y)


def grouped_folds(sample, n_splits):
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for train, held_out in splitter.split(sample, groups=sample):
        yield sample[train], sample[held_out]


def predict_fold(x, y, source, eligible, train, held_out):
    rows_train = np.isin(source, train) & eligible
    rows_test = np.isin(source, held_out)
    model = fit(x[rows_train], y[rows_train])
    probabilities = model.predict_proba(x[rows_test])[:, 1] if rows_test.any() else np.empty(0)
    return rows_test, probabilities


def choose_threshold(y, probabilities, positives):
    """Maximize micro F1 over score ties, including positives missed by retrieval."""
    if not probabilities.size or not positives:
        raise ValueError("Threshold calibration requires predictions and labeled positives")
    order = np.argsort(-probabilities, kind="stable")
    ranked = probabilities[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    true_positives = np.cumsum(y[order])[ends]
    best = np.argmax(2 * true_positives / (ends + 1 + positives))
    return float(ranked[ends[best]])


def metrics(y, accepted, positives):
    tp = int(np.sum(y & accepted))
    fp = int(accepted.sum()) - tp
    fn = positives - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
    }


def cross_validate(x, y, source, truth, eligible):
    sample = np.array(sorted(truth))
    total = sum(map(len, truth.values()))
    oof_probabilities = np.full(len(y), np.nan)
    accepted = np.zeros(len(y), dtype=bool)
    for fold, (train, held_out) in enumerate(grouped_folds(sample, OUTER_FOLDS), 1):
        inner = np.full(len(y), np.nan)
        for inner_train, calibration in grouped_folds(train, INNER_FOLDS):
            mask, probabilities = predict_fold(x, y, source, eligible, inner_train, calibration)
            inner[mask] = probabilities

        usable = np.isfinite(inner)
        assert np.array_equal(usable, np.isin(source, train))
        threshold = choose_threshold(y[usable], inner[usable], sum(len(truth[i]) for i in train))
        mask, probabilities = predict_fold(x, y, source, eligible, train, held_out)
        oof_probabilities[mask] = probabilities
        accepted[mask] = probabilities >= threshold
        result = metrics(y[mask], accepted[mask], sum(len(truth[i]) for i in held_out))
        print(json.dumps({"fold": fold, "threshold": threshold, **result}), flush=True)

    assert np.isfinite(oof_probabilities).all()
    threshold = choose_threshold(y, oof_probabilities, total)
    result = metrics(y, accepted, total)
    print(json.dumps({"held_out": result, "deployment_threshold": threshold}), flush=True)
    return result, threshold, oof_probabilities, accepted


def show_errors(a, b, x, y, source, target, missed, probabilities, accepted):
    def describe(i, j):
        fields = ("record_id", "name", "jurisdiction", "city", "address", "year", "date", "alternate")
        return {
            side: {field: getattr(record, field) for field in fields}
            for side, record in (("a", a[i]), ("b", b[j]))
        }

    def highest(mask):
        indices = np.flatnonzero(mask)
        return indices[np.argsort(-probabilities[indices], kind="stable")[:8]]

    evidence = ("compact_edit", "token_sort", "best_name_gap", "city_prefix_same",
                "address_same", "date_exact_certain", "date_exact_ambiguous", "date_conflict",
                "year_conflict", "jurisdiction_diff", "suffix_diff")
    for label, mask in (("false_positive", ~y & accepted), ("scored_false_negative", y & ~accepted)):
        for k in highest(mask):
            values = {name: round(float(x[k, FEATURE[name]]), 4) for name in evidence
                      if np.isfinite(x[k, FEATURE[name]])}
            print(json.dumps({"error": label, "score": float(probabilities[k]), **values,
                              **describe(source[k], target[k])}))
    for i, j in sorted(missed)[:8]:
        print(json.dumps({"error": "unretrieved_false_negative", **describe(i, j)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register_a")
    parser.add_argument("register_b")
    parser.add_argument("sample_key")
    parser.add_argument("--write-artifacts", action="store_true",
                        help="save the final model and claims next to this script")
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        a, b = read_register(args.register_a), read_register(args.register_b)
        truth = read_key(args.sample_key, a, b)
        x, y, source, target, missed = labeled_candidates(a, b, truth)
        eligible = training_rows(x, y, source)
        print(json.dumps({"training_pairs": int(eligible.sum()), "positives": int(y.sum())}), flush=True)
        result, threshold, probabilities, accepted = cross_validate(x, y, source, truth, eligible)
        show_errors(a, b, x, y, source, target, missed, probabilities, accepted)

        if args.write_artifacts:
            root = Path(__file__).resolve().parent
            model = fit(x[eligible], y[eligible])
            joblib.dump({"model": model, "threshold": threshold, "features": FEATURE_NAMES},
                        root / "model.joblib", compress=3)
            claims = {
                "expected_precision": result["precision"],
                "expected_recall": result["recall"],
                "expected_f1": result["f1"],
                "how_you_measured": (
                    f"Micro-averaged pair metrics on {len(truth):,} sample A IDs using seeded "
                    f"{OUTER_FOLDS}-fold GroupKFold. Each outer threshold maximized F1 on "
                    f"{INNER_FOLDS}-fold out-of-fold predictions inside the outer training set. "
                    f"Missed candidates were counted as false negatives. "
                    f"TP={result['tp']}, FP={result['fp']}, FN={result['fn']}. "
                    "The deployment threshold was selected from pooled outer out-of-fold scores "
                    "and the saved model was refit on all labeled A IDs."
                ),
            }
            (root / "claims.json").write_text(json.dumps(claims, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
