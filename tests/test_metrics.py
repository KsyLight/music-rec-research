import math

from src.metrics import (
    artist_diversity_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    norm_recall_at_k,
    paired_bootstrap_ci,
    precision_at_k,
    recall_at_k,
)


def test_ranking_metrics_exact():
    recs = [10, 20, 30, 40, 50]
    rel = {10, 30, 60}

    assert math.isclose(hit_rate_at_k(recs, rel, 5), 1.0)
    assert math.isclose(recall_at_k(recs, rel, 5), 2.0 / 3.0)
    assert math.isclose(norm_recall_at_k(recs, rel, 5), 2.0 / 3.0)
    assert math.isclose(precision_at_k(recs, rel, 5), 2.0 / 5.0)

    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert math.isclose(ndcg_at_k(recs, rel, 5), expected_dcg / expected_idcg)


def test_artist_diversity():
    track_to_artist = {1: "A", 2: "A", 3: "B", 4: "C"}
    assert math.isclose(artist_diversity_at_k([1, 2, 3, 4], track_to_artist, 4), 0.75)


def test_paired_bootstrap_positive_effect():
    a = [0.20, 0.25, 0.30, 0.22, 0.28, 0.24, 0.26, 0.29]
    b = [0.10, 0.12, 0.15, 0.11, 0.14, 0.10, 0.12, 0.13]
    res = paired_bootstrap_ci(a, b, n_resamples=500, seed=42)
    assert res["significant_positive"] is True
    assert res["ci_low"] > 0.0
