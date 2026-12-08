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
- `scripts/data_diagnostics.py`: reproduces the data checks quoted in the report (evaluation-user funnel, behaviour around the cutoff, similarity of true neighbours); run `python scripts/data_diagnostics.py --ratings data/raw/ml-25m/ratings.csv --processed data/processed`

`data/` is git-ignored because GroupLens does not allow redistributing the dataset.

---

## Member 2 — Popularity Baseline and Exact Jaccard Similarity

**Contributor:** Riyaz

### Files

| File                      | What it does                                                   |
| ------------------------- | -------------------------------------------------------------- |
| `src/popularity.py`       | Popularity top-K recommendations                               |
| `src/exact_jaccard.py`    | Exact Jaccard similarity between movies, using sparse matrices |
| `src/scoring.py`          | Scoring step shared by all similarity-based methods            |
| `src/timing.py`           | Measures run time and process memory                           |
| `scripts/run_member2.py`  | Runs both baselines                                            |
| `tests/test_real_data.py` | Tests Exact Jaccard on the prepared data                       |
| `results/member2/`        | Output recommendations and timings                             |

### 1. Installation

Go to the repository folder:

```bash
cd ~/Documents/Movie-Recommendation-System
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

This part needs NumPy, SciPy, pandas and psutil.

### 2. Data you need first

Run the preprocessing step first. It creates these files in `data/processed/`:

- `item_user_10.npz`
- `item_user_30.npz`
- `item_user_100.npz`
- `eval_train_history.csv`
- `eval_users.npy`
- the movie and user index files made by preprocessing

The `.npz` files are sparse matrices of the positive training ratings.

**Note:** the dataset and the processed data are not stored in the repository. Create them with the data pipeline above.

### 3. Run the baselines

```bash
python -m scripts.run_member2 --scale 10 --users 5
```

This runs both methods for 5 evaluation users on the 10% dataset.

#### Run 50 users at each scale

```bash
python -m scripts.run_member2 --scale 10 --users 50
python -m scripts.run_member2 --scale 30 --users 50
python -m scripts.run_member2 --scale 100 --users 50
```

#### All 580 evaluation users on the 10% dataset

```bash
python -m scripts.run_member2 --scale 10 --users 580
```

The runner prints its progress for each user and the number of recommendations it made.

### 4. Run the tests

Test Exact Jaccard on real data:

```bash
python -m pytest tests/test_real_data.py -v
```

Run all the tests:

```bash
python -m pytest tests/ -v
```

The real-data Exact Jaccard test passes.

### 5. Output files

Everything is saved in `results/member2/`. For example, this command:

```bash
python -m scripts.run_member2 --scale 10 --users 50
```

creates:

```text
results/member2/
├── popularity_scale10_users50.csv
├── exact_jaccard_scale10_users50.csv
└── timing_scale10_users50.json
```

---

## Member 3 — MinHash and LSH (Nikita)

| File                                                | What it does                                                                                                          |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `src/minhash.py`                                    | 128 random hash functions `(a*u+b) mod 2^31-1`, signature matrix of size (items, 128)                                 |
| `src/lsh.py`                                        | Banding for (64,2), (32,4), (16,8), (8,16); bucket index; the theoretical S-curve                                     |
| `src/candidates.py`                                 | Candidate sets, their sizes, and candidate recall against the exact top-50                                            |
| `src/rescore.py`                                    | Exact Jaccard on the candidates only, in the same format as `exact_neighbors_for_queries`                             |
| `src/s_curve.py`                                    | Plots the theoretical and measured S-curve to a PDF                                                                   |
| `scripts/run_member3.py`                            | Runs everything for one scale and writes `results/member3/`                                                           |
| `tests/test_minhash.py`, `tests/test_lsh_recall.py` | Check MinHash accuracy (including a `datasketch` comparison), the S-curve, and that re-scoring gives the exact result |

```bash
python -m scripts.run_member3 --scale 10 --users 50                    # quick check
python -m scripts.run_member3 --scale 10 --users 580 --seeds 0 1 2 --reps 3
python -m src.s_curve --scale 10 --queries 300 --seeds 0 1 2
python -m pytest tests/test_minhash.py tests/test_lsh_recall.py -v
```

Output files for each seed and setting (in `results/member3/`):

- `lsh_b{b}_r{r}_scale{S}_seed{s}_users{N}.csv`: same columns as `results/member2/*.csv`, with `method = lsh_{b}_{r}`
- `lsh_neighbours_*.npz`: neighbour row indices (`-1` means no neighbour), plus `candidate_sizes` and `candidate_recall` for each query
- `lsh_candidate_stats_*.json`: summary numbers for the run

---

## Member 4 — Evaluation, Statistics, Tables and Figures(Godsfavour)

| File                            | What it does                                                                                                               |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `src/metrics.py`                | Precision, Recall and NDCG at K = 10 and 20 (a movie is either relevant or not); a user with no recommendations scores 0   |
| `src/bootstrap.py`              | 95% bootstrap confidence intervals over users (10,000 resamples, seed 612); paired comparison with exact Jaccard           |
| `scripts/run_all.py`            | Runs every scale, method and seed, evaluates the results, applies the viability rule, and writes `results/final/*.csv`     |
| `scripts/analyze_popularity.py` | Bucket sizes, and candidate recall for rare versus popular movies; writes `bucket_stats.csv` and `popularity_analysis.csv` |
| `scripts/record_environment.py` | Saves the computer and package versions to `results/final/environment.json`                                                |
| `scripts/measure_memory.py`     | Measures peak and kept memory for each method and scale; writes `results/final/memory.csv`                                 |
| `src/tables.py`                 | Makes Markdown and LaTeX tables in `results/final/tables/`                                                                 |
| `src/figures.py`                | Makes the PDF charts in `figures/`                                                                                         |
| `tests/test_metrics.py`         | Tests the metrics, the bootstrap and the viability rule with hand-calculated examples                                      |

The final CSV files are in `results/final/`. `results/runs/` has the raw output of each run and is git-ignored.

Run these from the project root. The MovieLens data is not in the repository (GroupLens does not allow redistribution).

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

Quick check on one scale: `python -m scripts.run_all --scales 10`. To re-evaluate without running the methods again, add `--skip-run`.
