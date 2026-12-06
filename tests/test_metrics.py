"""Hand-computed checks for the metrics, bootstrap and the viability rule (Member 4's code)."""
import numpy as np
import pandas as pd
import pytest

from scripts.run_all import decide_viability
from src.bootstrap import mean_ci, paired_ci
from src.metrics import candidate_recall, evaluate_users, ndcg_at_k, precision_at_k, recall_at_k


def test_worked_example():
    # relevant {1, 2}, ranked [1, 3, 2]: hits at ranks 1 and 3
    # DCG = 1 + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3) = 1.6309 ; NDCG = 0.9197
    assert ndcg_at_k([1, 3, 2], {1, 2}, 3) == pytest.approx(0.9197, abs=1e-4)
    assert precision_at_k([1, 3, 2], {1, 2}, 3) == pytest.approx(2 / 3)
    assert recall_at_k([1, 3, 2], {1, 2}, 3) == pytest.approx(1.0)


def test_perfect_and_empty_lists():
    assert ndcg_at_k([1, 2], {1, 2}, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], {1, 2}, 10) == 0.0


def test_short_list_is_not_rewarded():
    assert precision_at_k([1], {1}, 10) == pytest.approx(0.1)


def test_duplicates_are_rejected():
    with pytest.raises(ValueError):
        precision_at_k([1, 1], {1}, 10)


def test_candidate_recall_ignores_padding():
    assert candidate_recall([5, 6, 7], [5, 6, 8, -1, -1]) == pytest.approx(2 / 3)
    assert np.isnan(candidate_recall([1], [-1, -1]))


def test_user_without_recommendations_scores_zero():
    recs = pd.DataFrame({'user_idx': [0, 0], 'movieId': [10, 11], 'rank': [1, 2]})
    test = pd.DataFrame({'user_idx': [0, 1], 'movieId': [10, 12]})
    out = evaluate_users(recs, test, [0, 1]).set_index('user_idx')
    assert out.loc[1, 'n_recs'] == 0 and out.loc[1, 'ndcg@10'] == 0.0
    assert out.loc[0, 'precision@10'] == pytest.approx(0.1)


def test_unknown_user_is_rejected():
    recs = pd.DataFrame({'user_idx': [5], 'movieId': [1], 'rank': [1]})
    test = pd.DataFrame({'user_idx': [0], 'movieId': [1]})
    with pytest.raises(ValueError):
        evaluate_users(recs, test, [0])


def test_bootstrap_constant_array_is_degenerate():
    mean, low, high = mean_ci(np.full(50, 0.3), n_boot=500)
    assert mean == pytest.approx(0.3) and low == pytest.approx(0.3) and high == pytest.approx(0.3)


def test_bootstrap_identical_arrays_give_ratio_one():
    x = np.random.default_rng(0).random(100)
    out = paired_ci(x, x, n_boot=500)
    assert out['ratio'] == pytest.approx(1.0) and out['diff'] == pytest.approx(0.0)
    assert out['ratio_low'] == pytest.approx(1.0) and out['ratio_high'] == pytest.approx(1.0)


def test_bootstrap_is_reproducible_and_interval_contains_mean():
    x = np.random.default_rng(1).random(200)
    a, b = mean_ci(x, n_boot=1000), mean_ci(x, n_boot=1000)
    assert a == b and a[1] <= a[0] <= a[2]


def test_bootstrap_rejects_nan():
    with pytest.raises(ValueError):
        mean_ci(np.array([0.1, np.nan]))


def _cand(recall):
    return pd.DataFrame({'scale': [10], 'method': ['lsh_64_2'], 'candidate_recall_mean': [recall]})


def _comp(ratio):
    return pd.DataFrame({'scale': [10], 'method': ['lsh_64_2'], 'metric': ['ndcg@10'],
                         'ratio': [ratio], 'ratio_low': [ratio - .01], 'ratio_high': [ratio + .01]})


def test_viability_rule():
    assert decide_viability(_cand(0.5), _comp(0.99)).verdict[0] == 'FAIL'    # recall too low
    assert decide_viability(_cand(0.9), _comp(0.90)).verdict[0] == 'FAIL'    # NDCG dropped more than 5%
    assert decide_viability(_cand(0.9), _comp(0.97)).verdict[0] == 'PASS'
    assert decide_viability(_cand(0.9)).verdict[0] == 'undecided'            # NDCG not measured
    assert decide_viability(_cand(0.5)).verdict[0] == 'FAIL'


def test_environment_record_and_bucket_stats():
    from scipy import sparse

    from scripts.analyze_popularity import bucket_stats
    from scripts.record_environment import collect
    from src.lsh import LSHIndex
    from src.minhash import minhash_signatures

    info = collect()
    assert info['python'] and info['packages']['numpy']
    rng = np.random.default_rng(0)
    item_user = sparse.csr_matrix((rng.random((30, 200)) < 0.2).astype(np.int8))
    stats = bucket_stats(LSHIndex(minhash_signatures(item_user, k=128, seed=0), 64, 2))
    assert 1 <= stats['largest_bucket'] <= 30 and stats['mean_bucket_size_seen_by_items'] >= 1
