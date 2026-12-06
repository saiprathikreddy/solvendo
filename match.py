"""Apply the saved pair model and write a headerless CSV."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
from threadpoolctl import threadpool_limits

from candidates import CandidateIndex
from features import FEATURE_NAMES, PairFeatures
from normalization import read_register
from scoring import ThresholdScorer


MODEL_PATH = Path(__file__).with_name("model.joblib")


def infer(a_path, b_path, output_path):
    times = defaultdict(float)
    start = perf_counter()
    with threadpool_limits(limits=1):
        bundle = joblib.load(MODEL_PATH)
        if tuple(bundle["features"]) != FEATURE_NAMES:
            raise ValueError("saved model feature schema differs from inference")
        scorer = ThresholdScorer(bundle["model"], bundle["threshold"])
        times["load model"] = perf_counter() - start

        tick = perf_counter()
        a, b = read_register(a_path), read_register(b_path)
        times["read and normalize"] = perf_counter() - tick
        tick = perf_counter()
        index = CandidateIndex(b)
        features = PairFeatures(a, b)
        times["build indexes"] = perf_counter() - tick

        pairs = []
        candidate_count = 0
        for batch in index.batches(a, timings=times):
            candidate_count += len(batch.a)
            if not len(batch.a):
                continue
            tick = perf_counter()
            x = features.build(batch)
            times["pair features"] += perf_counter() - tick
            tick = perf_counter()
            accept = scorer.accept(x)
            times["model scoring"] += perf_counter() - tick
            tick = perf_counter()
            pairs.extend((a[i].record_id, b[j].record_id)
                         for i, j in zip(batch.a[accept], batch.b[accept]))
            times["collect matches"] += perf_counter() - tick

        tick = perf_counter()
        temporary = None
        try:
            output = Path(output_path)
            with NamedTemporaryFile(dir=output.parent, suffix=".tmp", prefix="matches-",
                                    mode="w", encoding="utf-8", newline="", delete=False) as f:
                temporary = Path(f.name)
                csv.writer(f, lineterminator="\n").writerows(sorted(pairs))
            temporary.replace(output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        times["sort and write"] = perf_counter() - tick

    profile = {
        "records_a": len(a), "records_b": len(b), "candidates": candidate_count,
        "matches": len(pairs), "total_seconds": round(perf_counter() - start, 3),
        "stage_seconds": {key: round(value, 3) for key, value in times.items()},
    }
    print(json.dumps(profile), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("register_a")
    parser.add_argument("register_b")
    parser.add_argument("output")
    args = parser.parse_args()
    infer(args.register_a, args.register_b, args.output)


if __name__ == "__main__":
    main()
