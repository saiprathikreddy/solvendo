"""Bounded name retrieval with independent token and contact-detail blocks."""
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn


TOP_K = 32
TOKEN_K = 12
CHUNK_SIZE = 512
LOCATION_K = 256
LOCATION_MAX_SIMILARITY = 0.85
MAX_BLOCK_POSTING = 8192
TRIGRAM, TOKEN, CONTACT = 1, 2, 4
SOUNDEX = str.maketrans("bfpvcgjkqsxzdtlmnr", "111122222222334556")


def phonetic(first):
    if len(first) < 3 or not first[0].isalpha():
        return ""
    digits = first.translate(SOUNDEX)
    codes = [char for i, char in enumerate(digits[1:], 1)
             if char in "123456" and char != digits[i - 1]]
    return first[0] + ("".join(codes) + "000")[:3]


def contact_keys(record):
    """Yield (key, maximum posting size) for corroborating details."""
    if record.address:
        yield ("address", record.address), 64
    if record.number and record.city:
        yield ("number_city", record.number, record.city[:3]), 32
    if record.number and record.jurisdiction:
        yield ("number_jurisdiction", record.number, record.jurisdiction), 48
    for day in (record.date, record.alternate):
        if day:
            yield ("date", day), 32
    if record.year and record.city:
        yield ("year_city", record.year, record.city[:3]), 32
    if record.year and record.suffix:
        yield ("year_suffix", record.year, record.suffix), 80


@dataclass
class CandidateBatch:
    a: np.ndarray
    b: np.ndarray
    paths: np.ndarray
    cosine: np.ndarray


class CandidateIndex:
    def __init__(self, records):
        self.names = [r.compact for r in records]
        self.name_array = np.asarray(self.names, dtype=object)
        self.jurisdictions = np.array([r.jurisdiction for r in records], dtype=object)
        self.years = np.array([r.year for r in records], dtype=np.int32)
        self.numbers = np.array([r.number for r in records], dtype=object)
        self.exact = defaultdict(list)
        self.token = defaultdict(dict)
        self.contact = defaultdict(list)
        locations = defaultdict(list)
        for i, record in enumerate(records):
            if record.compact:
                self.exact[record.compact].append(i)
            if record.first:
                self.token[("first", record.first)][i] = record.compact
                if record.suffix:
                    self.token[("first_suffix", record.first, record.suffix)][i] = record.compact
                code = phonetic(record.first)
                if code:
                    self.token[("phonetic", code)][i] = record.compact
            for key, _ in contact_keys(record):
                self.contact[key].append(i)
            if record.city and record.suffix:
                locations[record.city[:3], record.suffix].append(i)
        self.city_suffix = {key: np.asarray(posting, dtype=np.int32)
                            for key, posting in locations.items() if len(posting) <= MAX_BLOCK_POSTING}
        self.vectorizer = None
        self.trigrams = None
        if any(self.names):
            self.vectorizer = TfidfVectorizer(
                analyzer="char", ngram_range=(3, 3), lowercase=False,
                binary=True, max_df=0.12 if len(records) >= 128 else 1.0,
                dtype=np.float32,
            )
            try:
                matrix = self.vectorizer.fit_transform([" " + name + " " for name in self.names])
            except ValueError as error:
                if "no terms remain" not in str(error).lower():
                    raise
                self.vectorizer = None
            else:
                self.trigrams = matrix.T.tocsr()

    def location_candidates(self, record):
        """Broaden retrieval when there is no convincing name candidate."""
        posting = self.city_suffix.get((record.city[:3], record.suffix))
        if posting is None:
            return ()
        keep = np.ones(len(posting), dtype=bool)
        if record.jurisdiction:
            jurisdiction = self.jurisdictions[posting]
            keep &= (jurisdiction == "") | (jurisdiction == record.jurisdiction)
        if record.year:
            year = self.years[posting]
            keep &= (year == 0) | (year == record.year)
        if record.number:
            number = self.numbers[posting]
            keep &= (number == "") | (number == record.number)
        plausible = posting[keep]
        if len(plausible) <= LOCATION_K:
            return plausible.tolist()

        corroboration = np.zeros(len(plausible), dtype=np.int8)
        if record.year:
            corroboration += self.years[plausible] != 0
        if record.number:
            corroboration += self.numbers[plausible] != ""
        similarity = process.cpdist(
            [record.compact] * len(plausible), self.name_array[plausible],
            scorer=fuzz.ratio, dtype=np.float64, workers=1,
        )
        order = np.lexsort((plausible, -similarity, -corroboration))
        return plausible[order[:LOCATION_K]].tolist()

    def batches(self, records, a_indices=None, timings=None):
        if a_indices is None:
            a_indices = range(len(records))
        for start in range(0, len(a_indices), CHUNK_SIZE):
            indices = a_indices[start:start + CHUNK_SIZE]
            batch = [records[i] for i in indices]

            t0 = perf_counter()
            sparse = None
            if self.vectorizer is not None:
                matrix = self.vectorizer.transform([" " + r.compact + " " for r in batch])
                sparse = sp_matmul_topn(
                    matrix, self.trigrams, top_n=TOP_K, threshold=0.02,
                    sort=False, n_threads=1,
                )
            t1 = perf_counter()
            left, right, paths, scores = [], [], [], []
            for row, record in enumerate(batch):
                hits = {}
                cosine = {}
                if sparse is not None and record.compact:
                    lo, hi = sparse.indptr[row:row + 2]
                    neighbors = sparse.indices[lo:hi].tolist()
                    hits.update(dict.fromkeys(neighbors, TRIGRAM))
                    cosine.update(zip(neighbors, sparse.data[lo:hi].tolist()))
                if record.compact:
                    for j in self.exact.get(record.compact, ())[:256]:
                        hits[j] = hits.get(j, 0) | TOKEN
                if record.first:
                    for key in (("first", record.first), ("phonetic", phonetic(record.first))):
                        names = self.token.get(key)
                        if not names or len(names) > MAX_BLOCK_POSTING:
                            continue
                        for _, _, j in process.extract(
                            record.compact, names, scorer=fuzz.ratio,
                            limit=TOKEN_K, score_cutoff=45,
                        ):
                            hits[j] = hits.get(j, 0) | TOKEN
                    names = self.token.get(("first_suffix", record.first, record.suffix), {})
                    if len(names) <= TOKEN_K:
                        for j in names:
                            hits[j] = hits.get(j, 0) | TOKEN
                for key, limit in contact_keys(record):
                    posting = self.contact.get(key, ())
                    if len(posting) <= limit:
                        for j in posting:
                            hits[j] = hits.get(j, 0) | CONTACT
                if record.city and record.suffix and max(cosine.values(), default=0) < LOCATION_MAX_SIMILARITY:
                    for j in self.location_candidates(record):
                        hits[j] = hits.get(j, 0) | CONTACT
                for j, path in sorted(hits.items()):
                    left.append(indices[row])
                    right.append(j)
                    paths.append(path)
                    scores.append(cosine.get(j, 0.0))
            result = CandidateBatch(
                np.asarray(left, dtype=np.int32), np.asarray(right, dtype=np.int32),
                np.asarray(paths, dtype=np.uint8), np.asarray(scores, dtype=np.float32),
            )
            if timings is not None:
                timings["trigram retrieval"] += t1 - t0
                timings["block retrieval and union"] += perf_counter() - t1
            yield result
