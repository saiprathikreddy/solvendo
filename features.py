"""Pair evidence shared by validation and inference."""
from collections import Counter

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import DamerauLevenshtein

from candidates import CONTACT, TOKEN, TRIGRAM


TEXT = ("name", "compact", "core_sorted", "first", "jurisdiction", "city", "address", "number", "suffix")
NUMERIC = ("year", "date", "alternate")
SIMILARITIES = (
    ("compact_edit", "compact", DamerauLevenshtein.normalized_similarity, 1.0),
    ("compact_ratio", "compact", fuzz.ratio, 0.01),
    ("full_name_ratio", "name", fuzz.ratio, 0.01),
    ("token_sort", "core_sorted", fuzz.ratio, 0.01),
    ("first_token_ratio", "first", fuzz.ratio, 0.01),
    ("city_ratio", "city", fuzz.ratio, 0.01),
    ("address_ratio", "address", fuzz.ratio, 0.01),
)
AGREEMENT = ("jurisdiction", "city", "address", "number", "suffix")
MISSING_FIELDS = ("name", "jurisdiction", "city", "address", "year")
FEATURE_NAMES = (
    tuple(name for name, *_ in SIMILARITIES)
    + tuple(label + state for label in AGREEMENT for state in ("_same", "_diff"))
    + tuple(label + side for label in MISSING_FIELDS for side in ("_missing_a", "_missing_b"))
    + (
        "city_prefix_same", "date_exact_certain", "date_exact_ambiguous", "date_conflict",
        "year_same", "year_conflict", "date_only_year_a", "date_only_year_b",
        "core_count_a", "core_count_b", "core_a_in_b", "core_b_in_a",
        "best_name_gap", "tfidf", "from_trigram", "from_token", "from_contact",
    )
)
FEATURE = {name: i for i, name in enumerate(FEATURE_NAMES)}


class PairFeatures:
    def __init__(self, left, right):
        self.tables = [
            {field: np.array([getattr(record, field) for record in rows], dtype=object)
             for field in TEXT if field != "core_sorted"}
            | {"core_sorted": np.array([" ".join(sorted(r.core.split())) for r in rows],
                                       dtype=object)}
            | {field: np.array([getattr(record, field) for record in rows], dtype=np.int32)
               for field in NUMERIC}
            | {"city_prefix": np.array([r.city[:3] if len(r.city) >= 3 else "" for r in rows],
                                       dtype=object)}
            for rows in (left, right)
        ]
        counts = [Counter(r.compact for r in rows if r.compact) for rows in (left, right)]
        for side, rows in enumerate((left, right)):
            self.tables[side]["count"] = np.array(
                [counts[side][r.compact] for r in rows], dtype=np.int32
            )
            self.tables[side]["count_other"] = np.array(
                [counts[1 - side][r.compact] for r in rows], dtype=np.int32
            )

    def build(self, batch):
        left = {field: values[batch.a] for field, values in self.tables[0].items()}
        right = {field: values[batch.b] for field, values in self.tables[1].items()}
        present = {field: (left[field] != "", right[field] != "") for field in TEXT}
        present["year"] = (left["year"] != 0, right["year"] != 0)
        x = np.empty((len(batch.a), len(FEATURE_NAMES)), dtype=np.float32)

        for name, field, scorer, scale in SIMILARITIES:
            both = present[field][0] & present[field][1]
            column = x[:, FEATURE[name]]
            column[:] = np.nan
            if both.any():
                column[both] = process.cpdist(
                    left[field][both], right[field][both], scorer=scorer,
                    dtype=np.float32, workers=1,
                ) * scale

        for field in AGREEMENT:
            both = present[field][0] & present[field][1]
            same = left[field] == right[field]
            x[:, FEATURE[field + "_same"]] = both & same
            x[:, FEATURE[field + "_diff"]] = both & ~same

        for field in MISSING_FIELDS:
            x[:, FEATURE[field + "_missing_a"]] = ~present[field][0]
            x[:, FEATURE[field + "_missing_b"]] = ~present[field][1]

        x[:, FEATURE["city_prefix_same"]] = (
            (left["city_prefix"] != "") & (left["city_prefix"] == right["city_prefix"])
        )

        a_date, b_date = left["date"], right["date"]
        a_alt, b_alt = left["alternate"], right["alternate"]
        both_full = (a_date != 0) & (b_date != 0)
        exact = both_full & ((a_date == b_date) | (a_date == b_alt) | (a_alt == b_date)
                             | ((a_alt != 0) & (a_alt == b_alt)))
        certain = exact & (a_alt == 0) & (b_alt == 0)
        both_year = present["year"][0] & present["year"][1]
        same_year = left["year"] == right["year"]
        x[:, FEATURE["date_exact_certain"]] = certain
        x[:, FEATURE["date_exact_ambiguous"]] = exact & ~certain
        x[:, FEATURE["date_conflict"]] = both_full & ~exact
        x[:, FEATURE["year_same"]] = both_year & same_year
        x[:, FEATURE["year_conflict"]] = both_year & ~same_year
        x[:, FEATURE["date_only_year_a"]] = present["year"][0] & (a_date == 0)
        x[:, FEATURE["date_only_year_b"]] = present["year"][1] & (b_date == 0)
        x[:, FEATURE["core_count_a"]] = left["count"]
        x[:, FEATURE["core_count_b"]] = right["count"]
        x[:, FEATURE["core_a_in_b"]] = left["count_other"]
        x[:, FEATURE["core_b_in_a"]] = right["count_other"]

        if len(batch.a):
            starts = group_starts(batch.a)
            edit = x[:, FEATURE["compact_edit"]]
            strength = np.where(x[:, FEATURE["jurisdiction_diff"]], 0, np.nan_to_num(edit))
            best = np.maximum.reduceat(strength, starts)
            x[:, FEATURE["best_name_gap"]] = np.repeat(
                best, np.diff(starts, append=len(batch.a))
            ) - edit

        x[:, FEATURE["tfidf"]] = batch.cosine
        x[:, FEATURE["from_trigram"]] = (batch.paths & TRIGRAM) != 0
        x[:, FEATURE["from_token"]] = (batch.paths & TOKEN) != 0
        x[:, FEATURE["from_contact"]] = (batch.paths & CONTACT) != 0
        return x


def group_starts(sorted_indices):
    if not len(sorted_indices):
        return np.empty(0, dtype=np.intp)
    return np.r_[0, np.flatnonzero(sorted_indices[1:] != sorted_indices[:-1]) + 1]
