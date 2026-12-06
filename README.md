# ENSF 612 Group 2 Course Project - Movie Recommendation System

## ENSF 612 Group 2 - Praise

    # Setup
    pip install -r requirements.txt

### Data Pipeline

    python test_pipeline.py     # sanity checks on fake data, no download needed
    python download_data.py     # downloads and verifies MovieLens 25M into data/raw
    python preprocess.py --ratings data/raw/ml-25m/ratings.csv --movies data/raw/ml-25m/movies.csv --out data/processed

- `preprocess.py`: time split, positive ratings, nested 10/30/100% user groups, movie x user tables, evaluation users
- `minhash.py`: Member 1's MinHash prototype (the LSH step uses Member 3's `src/minhash.py`)
- `FORMAT.md`: the files in `data/processed/` for easy understanding

`data/` is git-ignored because GroupLens does not allow redistributing the dataset.


---

## Member 2 — Popularity Baseline and Exact Jaccard Similarity

**Contributor:** Riyaz
**Project:** Movie Recommendation System — ENSF 612, University of Calgary
**Dataset:** MovieLens 25M

### Overview

Member 2 implements two recommendation baselines:

1. **Popularity Baseline:** Recommends the most popular movies that a user has not previously interacted with in the training data.
2. **Exact Jaccard Similarity:** Identifies similar movies using overlapping positive user interactions and produces personalized recommendations.

The implementation also provides a shared recommendation scoring function, runtime and memory measurement utilities, automated testing, and a command-line runner.

### Files Implemented

| File | Purpose |
|---|---|
| `src/popularity.py` | Popularity-based top-K recommendations |
| `src/exact_jaccard.py` | Exact item-to-item Jaccard similarity using sparse data |
| `src/scoring.py` | Shared similarity-based recommendation scoring |
| `src/timing.py` | Execution-time and process-memory measurements |
| `scripts/run_member2.py` | Runs popularity and Exact Jaccard recommenders |
| `tests/test_real_data.py` | Tests Exact Jaccard using prepared data |
| `results/member2/` | Generated recommendations and benchmarking results |

### 1. Installation

Open Terminal and navigate to the repository:

```bash
cd ~/Documents/Movie-Recommendation-System
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The Member 2 implementation requires NumPy, SciPy, pandas, and psutil, alongside the project's other dependencies.

### 2. Required Data

Before running Member 2, the preprocessing pipeline must have generated the required files in `data/processed/`.

These include:

- `item_user_10.npz`
- `item_user_30.npz`
- `item_user_100.npz`
- `eval_train_history.csv`
- `eval_users.npy`
- Supporting movie and user index mappings produced by preprocessing

The processed matrices are sparse representations of positive training interactions.

**Important:** The dataset and processed data are not included in this README's execution instructions as downloadable repository assets. Obtain or generate them using the project's data-preparation pipeline.

### 3. Run the Popularity and Exact Jaccard Recommenders

The main entry point is:

```bash
python -m scripts.run_member2 --scale 10 --users 5
```

This runs both algorithms on five evaluation users using the 10% dataset.

#### Run a 50-user benchmark at each scale

```bash
python -m scripts.run_member2 --scale 10 --users 50
python -m scripts.run_member2 --scale 30 --users 50
python -m scripts.run_member2 --scale 100 --users 50
```

#### Run all 580 evaluation users on the 10% dataset

```bash
python -m scripts.run_member2 --scale 10 --users 580
```

The runner prints progress for each user and summarizes the number of recommendations generated.

### 4. Run the Automated Tests

Run the real-data Exact Jaccard test:

```bash
python -m pytest tests/test_real_data.py -v
```

Run all discovered project tests:

```bash
python -m pytest tests/ -v
```

The real-data Exact Jaccard test has been executed successfully.

### 5. Recommendation Algorithms

#### Popularity Baseline

The popularity baseline counts positive training interactions for each movie, excludes previously seen movies, and ranks eligible movies by popularity.

Implementation:

`src/popularity.py`

Main function:

```python
popular_recommendations(user_item, user_id, k=10)
```

#### Exact Jaccard Similarity

Exact Jaccard measures similarity between two movies based on the users who positively interacted with each movie.

\[
J(i,j)=\frac{|U_i\cap U_j|}{|U_i\cup U_j|}
\]

Where \(U_i\) and \(U_j\) are the sets of users who positively interacted with movies \(i\) and \(j\).

The implementation uses sparse matrices and an inverted-index approach to identify overlapping users efficiently.

Implementation:

`src/exact_jaccard.py`

#### Shared Recommendation Scoring

The shared scoring function aggregates similarity scores from a user's query movies, excludes previously seen movies, and returns the highest-scoring candidates.

\[
Score(j)=\sum_{i\in Q_u}J(i,j)
\]

Where \(Q_u\) is the set of selected positive training-history movies for user \(u\).

Implementation:

`src/scoring.py`

Main function:

```python
score_recommendations(query_items, seen_items, neighbor_lookup, k=10)
```

### 6. Generated Output Files

All results are written to:

`results/member2/`

For example, running:

```bash
python -m scripts.run_member2 --scale 10 --users 50
```

generates:

```text
results/member2/
├── popularity_scale10_users50.csv
├── exact_jaccard_scale10_users50.csv
└── timing_scale10_users50.json
```

Recommendation CSV columns:

| Column | Description |
|---|---|
| `user_idx` | Evaluation user identifier |
| `movieId` | Original MovieLens movie identifier |
| `rank` | Recommendation rank, starting at 1 |
| `score` | Popularity count or aggregated similarity score |
| `method` | Recommendation method |

Timing JSON records include operation labels, elapsed time, and process RSS before and after measurement.

### 7. Benchmark Results

Each scale was benchmarked using 50 evaluation users.

| Dataset scale | Popularity (ms/user) | Exact Jaccard (ms/user) | Maximum observed RSS (MB) |
|---|---:|---:|---:|
| 10% | 2.383 | 11.707 | 193.50 |
| 30% | 6.876 | 26.547 | 222.67 |
| 100% | 22.559 | 79.275 | 495.23 |

Popularity was faster than Exact Jaccard at every tested scale. Exact Jaccard performs personalized similarity-based ranking at additional computational cost.

Memory values represent process-wide RSS sampled at measurement boundaries, not isolated algorithm memory usage or guaranteed peak memory.

### 8. Recommendation Validation

Both recommendation methods were validated on 580 evaluation users using the 10% dataset.

| Validation | Popularity | Exact Jaccard |
|---|---:|---:|
| Users evaluated | 580 | 580 |
| Recommendations generated | 5,800 | 5,800 |
| Previously seen movies | 0 | 0 |
| Duplicate recommendations | 0 | 0 |
| Users receiving 10 recommendations | 580 | 580 |
| Valid recommendation ranks | Yes | Yes |

These checks validate recommendation output structure and exclusion of movies present in the evaluated training history. They do not establish recommendation accuracy.

### 9. Evaluation and Team Integration

The recommendation CSV files can be used by the evaluation component to calculate metrics such as Precision@10 and Recall@10 against held-out test interactions.

Both methods use the same recommendation output schema, enabling comparisons with the approximate similarity method developed by another team member.

### 10. Limitations

- Exact Jaccard is more computationally expensive than popularity.
- Benchmark timings depend on hardware, data size, query caching, and execution conditions.
- Memory measurements reflect the Python process rather than individual algorithm allocations.
- Recommendation-quality metrics must be calculated separately using held-out test data.
- Processed MovieLens data must be prepared locally before executing the runner.


---

## Member 3 — MinHash and LSH

**Project:** Movie Recommendation System — ENSF 612. Approximate item-item neighbours: MinHash signatures, banded LSH, exact Jaccard re-scoring on candidates only.

| File | Purpose |
|---|---|
| `src/minhash.py` | 128 random hash functions `(a*u+b) mod 2^31-1`, signature matrix `(items, 128)` |
| `src/lsh.py` | banding for (64,2), (32,4), (16,8), (8,16); bucket index; theoretical S-curve |
| `src/candidates.py` | candidate sets, candidate sizes, candidate recall vs the exact top-50 |
| `src/rescore.py` | exact Jaccard on the candidates only; same output layout as `exact_neighbors_for_queries` |
| `src/s_curve.py` | theory vs measured candidate rate, as a PDF |
| `scripts/run_member3.py` | runs everything for one scale, writes `results/member3/` |
| `tests/test_minhash.py`, `tests/test_lsh_recall.py` | MinHash accuracy (incl. datasketch cross-check), S-curve agreement, re-scoring equals exact |

```bash
python -m scripts.run_member3 --scale 10 --users 50                    # quick check
python -m scripts.run_member3 --scale 10 --users 580 --seeds 0 1 2 --reps 3
python -m src.s_curve --scale 10 --queries 300 --seeds 0 1 2
python -m pytest tests/test_minhash.py tests/test_lsh_recall.py -v
```

Outputs per seed and setting (`results/member3/`): `lsh_b{b}_r{r}_scale{S}_seed{s}_users{N}.csv` (same columns as `results/member2/*.csv`, `method = lsh_{b}_{r}`),
`lsh_neighbours_*.npz` (row indices, `-1` padded, plus per-query `candidate_sizes` and `candidate_recall`), `lsh_candidate_stats_*.json`.

Notes: the signature matrix is the same for all four settings (every setting has b x r = 128), so it is computed once per seed.
Latency in the stats JSON is candidate lookup + re-scoring per unique query item, build time excluded, next to Member 2's exact search timed in the same process with the same repetitions. Per-user latency (`lsh_user_ms_mean`, `lsh_user_ms_p95`) shares a neighbour cache across users, like `scripts/run_member2.py`.
Candidate recall = |candidates and exact top-50| / |exact top-50|.

---

## Member 4 — Evaluation, Statistics, Tables and Figures

| File | Purpose |
|---|---|
| `src/metrics.py` | Precision, Recall, NDCG at K = 10 and 20 (binary relevance); users with no recommendations score 0 |
| `src/bootstrap.py` | 95% percentile bootstrap CIs over users (10,000 resamples, seed 612); paired ratio/difference against exact Jaccard |
| `scripts/run_all.py` | runs the full grid (3 scales x 6 methods x 3 hash seeds x 3 timing repetitions), evaluates, applies the viability rule, writes `results/final/*.csv` |
| `scripts/analyze_popularity.py` | bucket sizes and candidate recall by query-movie popularity quintile (the proposal's popularity-skew question), writes `bucket_stats.csv`, `popularity_analysis.csv` |
| `scripts/record_environment.py` | records OS, CPU, RAM, Python and package versions to `results/final/environment.json` |
| `scripts/measure_memory.py` | traced peak and retained memory per method and scale, writes `results/final/memory.csv` |
| `src/tables.py` | markdown + LaTeX tables in `results/final/tables/` (quality, candidates, viability, timing, break-even, per-user LSH latency, memory) |
| `src/figures.py` | PDF figures in `figures/` |
| `tests/test_metrics.py` | hand-computed metric examples, bootstrap properties, viability rule |

Viability rule per LSH setting and scale: candidate recall >= 0.80 AND NDCG@10 >= 95% of exact Jaccard.
The final CSVs are in `results/final/`. `results/runs/` holds raw per-run files and is git-ignored.

## Reproduce everything

Run from the project root. The MovieLens data is not in the repository (GroupLens forbids redistribution).

```bash
pip install -r requirements.txt
python download_data.py                  # MovieLens 25M into data/raw
python preprocess.py --ratings data/raw/ml-25m/ratings.csv --movies data/raw/ml-25m/movies.csv   # -> data/processed (10/30/100% scales, 580 evaluation users)
python -m pytest tests -q                # tests that need the real data are skipped if it is missing
python -m scripts.run_all --memory       # about 1-2 hours: runs, metrics, bootstrap, viability, memory, popularity analysis, environment record
python -m src.s_curve --scale 10 --queries 300 --seeds 0 1 2
python -m src.tables
python -m src.figures
```

Timed runs are started with OMP/OpenBLAS/MKL thread counts set to 1 (the proposal specifies single-threaded timing). Close other programs while it runs.

Quick check on one scale: `python -m scripts.run_all --scales 10`. Re-evaluate without re-running: `--skip-run`.

### Evaluation protocol

- One global time cutoff splits training and test ratings (see `data/processed/data_stats.json`).
- A positive is a rating of 4.0 or more. Relevance is binary.
- The same 580 evaluation users (`eval_users.npy`) are scored for every method and scale.
- Precision@K divides by K even for a short list. Recall@K divides by the user's number of test positives. NDCG@K divides by the ideal DCG for min(K, test positives) hits.
- A user with no recommendations scores 0 and is kept, so a method that often returns nothing cannot look better.
- 10,000 bootstrap resamples of users (seed 612). For LSH, each user's scores are averaged over the 3 hash seeds first, so a user counts once. Comparisons with exact Jaccard use the same resampled users (paired).
- The intervals describe uncertainty from which users were sampled, not from the hash seed.

### Results (NDCG@10, mean over 580 users)

| Scale | Popularity | Exact Jaccard | LSH (64, 2) | LSH (32, 4) |
|---|---:|---:|---:|---:|
| 10% | 0.061 | 0.098 | 0.098 | 0.080 |
| 30% | 0.061 | 0.102 | 0.098 | 0.074 |
| 100% | 0.061 | 0.104 | 0.100 | 0.071 |

LSH (16, 8) and (8, 16) score at or near 0.00 at every scale.

All 12 setting-and-scale pairs fail the viability rule. LSH (64, 2) meets the quality condition on its point estimate (0.997, 0.952, 0.962 of exact) but its candidate recall is only 0.49, 0.43 and 0.39. It is 1.8x, 2.4x and 4.3x faster than exact search per query.

### Limitations

- Only 580 users were eligible, so the 1,000-user sample in the proposal was not reached.
- Intervals cover user sampling, not hash-seed variation (only 3 seeds).
- The verdict uses the point estimate for the 5% rule. At 30% and 100% the interval's lower end (0.914, 0.923) is below 0.95.
- `scripts/measure_memory.py` reports traced allocation size, not total process memory. Process RSS in the timing table is dominated by the loaded data.
- Timings come from one machine (see `results/final/environment.json`).

Original metrics, bootstrap, runner, tables and figures code by Godsfavour Akande. Later restructuring into `src/` and `scripts/`, the memory, popularity and environment scripts, and the fixes were done by Nikita Williams with AI assistance.