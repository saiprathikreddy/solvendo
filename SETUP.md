# Company register linkage

## Offline Linux setup

Use x86-64 Linux with glibc 2.28 or later, CPython 3.12, and Python's `venv` module. The pinned wheels in `vendor/` include every Python dependency.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip --isolated install --no-index --find-links=./vendor -r requirements.txt
.venv/bin/python -m pip check
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv
```

The launcher uses the saved `model.joblib` and resolves its code relative to `run.sh`. It defaults to the local `.venv` and also accepts a `PYTHON` executable override. It sets numerical libraries to one thread. Output is a sorted UTF-8 CSV with two columns and no header. Inference writes a timing breakdown and the candidate and match counts to stderr.

```sh
.venv/bin/python check_format.py matches.csv
python3.12 -m unittest -v test_run
```

The test creates a new venv, installs only from the wheel directory, and runs the launcher twice from a separate directory. It checks byte-for-byte output on a fixture with one-to-many matches, a same-name distractor, an unmatched A record, and paths containing spaces.

## Input audit

Both inputs contain 50,000 rows and have unique record IDs. A has 24 groups of duplicate rows after excluding the ID (28 additional rows), and B has 22 (22 additional rows). There are 584 repeated literal nonblank names in A and 437 in B. Accounting for case, accents, punctuation and whitespace raises those counts to 1,396 and 1,225.

| Blank field | A | B |
|---|---:|---:|
| `record_id` | 0.00% | 0.00% |
| `name` | 0.63% | 0.65% |
| `jurisdiction` | 8.29% | 8.15% |
| `city` | 22.23% | 22.23% |
| `address_line` | 54.78% | 55.02% |
| `incorporated` | 37.80% | 37.64% |
| `registry_ref` | 71.87% | 72.28% |

- In the key, 920 sampled A rows have zero matches, 1,514 have one, 63 have two, and three have three. Two B records each appear for two distinct A rows. The 2,569 key rows contain 1,649 true pairs.
- True pairs include `Bharith International Systems Pte Ltd` and `Bharith Intl. Systems Pte Ltd`, and `Juno Brothers Resins Kabushiki Kaisha` and `Juno Brother sResins KK`. Some linked names have little similarity.
- A uses day-first dates with hyphens, slash dates, abbreviated month names, and year-only values. B uses mixed-order slash dates, ISO dates, month names, and year-only values. There are 6,219 year-only dates in A, 6,189 in B, and 4,777 ambiguous slash dates in B. Invalid inputs include `0000-00-00`, `N/A`, and `31/02/1990`.
- None of the 142 true pairs with registry references on both sides agree on that field.

## Matching method

Unicode case folding, accent and punctuation normalization, and aliases for legal suffixes and common abbreviations produce both full and core names. Numeric date parsing preserves year-only values and both valid day/month interpretations of ambiguous slash dates. The matcher omits registry references from pair features.

The candidate index searches compact core names using character trigram TF-IDF and sparse top-32 multiplication in batches of 512 A rows. Exact core names and first-token and phonetic blocks provide independent name retrieval. Date and contact detail blocks recover links with weak or missing names. A bounded city and legal-suffix block also searches for candidates when trigram scores are weak.

| Candidate measurement | Count |
|---|---:|
| Distinct pairs across both full inputs | 5,520,923 |
| Distinct pairs for the 2,500 sampled A rows | 276,056 |
| True pairs retrieved by trigram block | 1,546 |
| True pairs retrieved by token or exact-name block | 1,544 |
| True pairs retrieved by contact or location blocks | 864 |
| True pairs retrieved by the union | 1,624 of 1,649 (98.48%) |

Retrieval paths overlap. The classifier uses 44 features covering name similarities, field agreement and missingness, date precision and conflicts, name frequency, competing candidates, and retrieval evidence. Training includes all retrieved labeled positives, the strongest 28 negatives per A row, and up to 12 additional negatives sampled across the remaining candidate ranks. A fixed seed controls the grouped splits and model.

## Validation and claims

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python validate.py register_a.csv register_b.csv sample_key.csv
```

Add `--write-artifacts` to regenerate `model.joblib` and `claims.json`. The command prints candidate recall, per-fold results, the deployment threshold, and the highest-scoring errors with field-level evidence.

Five outer GroupKFold splits hold out entire A records, including sampled rows with an empty B ID. For each outer fold, the acceptance threshold maximizes F1 on four inner out-of-fold splits. Every labeled pair missed by retrieval counts as a false negative. The reported metrics pool decisions from the five outer test folds.

| Precision | Recall | F1 | True positives | False positives | False negatives |
|---:|---:|---:|---:|---:|---:|
| 98.28% | 93.81% | 96.00% | 1,547 | 27 | 102 |

The deployed cutoff of 0.3624613737 maximizes F1 on pooled outer out-of-fold scores. The final model is fit on all 2,500 sampled A IDs and applies that cutoff to each pair, so either record may appear in several accepted pairs. Exploratory choices about normalization and candidate blocking used the supplied sample. The reported scores estimate performance on that sample under grouped evaluation, and the hidden registers may have a different mix of errors.

### Error analysis

- The highest-scoring false positive, `A025265,B004876` (0.986), has an identical normalized name. The A row lacks jurisdiction, city, and address, and the B row lacks an incorporation date. Other high-scoring false positives include similarly under-specified exact-name matches.
- `A036138,B026185` (0.929) shows the opposite pattern. The names are very different, while jurisdiction, city, and full incorporation date agree.
- Of 102 false negatives, 77 were retrieved and fell below their fold thresholds. For example, `A021616,B030526` (0.510) has a misspelling of `Imports` on both sides and no date on either side. In `A009337,B021053` (0.465), the date agrees but a misplaced space obscures the legal suffix and there is a closer name candidate.
- The other 25 false negatives were missed by retrieval. These had unrelated or blank names and no common full date or exact address. For example, `A007542` has only a usable jurisdiction, which is shared by thousands of records.

## Runtime profile

The final full run took **70.82 seconds wall time**, including Python startup, and peaked at 309 MiB RSS. It ran on Ubuntu under WSL with CPython 3.12, one logical CPU, a 90-second timeout, and networking disabled. Two full runs produced byte-identical output. The 31,549 unique pairs passed the supplied format checker. The fresh-venv test also passed with networking disabled.

| Stage | Seconds |
|---|---:|
| Load model | 0.40 |
| Read and normalize | 3.83 |
| Build indexes | 1.73 |
| Sparse trigram retrieval | 12.38 |
| Other blocks and candidate union | 14.15 |
| Pair features | 28.48 |
| Model scoring | 8.09 |
| Collect, sort, and write output | 0.08 |

Inference stops evaluating a pair when an upper bound on the remaining tree scores proves that it will fall below the cutoff. Its decisions agreed with standard scikit-learn scoring on all 276,056 sampled candidates.

```sh
taskset -c 0 /usr/bin/time -v timeout 90s ./run.sh register_a.csv register_b.csv matches.csv
```

Use a CPU index allowed on your machine. Prefix the command with `unshare -n` if your Linux environment permits creating a network namespace.
