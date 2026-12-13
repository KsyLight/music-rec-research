import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def dcg_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    score = 0.0
    for idx, item in enumerate(recs[:k]):
        if item in relevant:
            score += 1.0 / math.log2(idx + 2)
    return score


def ndcg_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(recs, relevant, k) / idcg


def recall_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in recs[:k] if item in relevant)
    return hits / len(relevant)


def norm_recall_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in recs[:k] if item in relevant)
    return hits / min(k, len(relevant))


def precision_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    top_k = recs[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def hit_rate_at_k(recs: Sequence[int], relevant: Set[int], k: int) -> float:
    return 1.0 if any(item in relevant for item in recs[:k]) else 0.0


def artist_diversity_at_k(recs: Sequence[int], track_to_artist: Dict[int, str], k: int) -> float:
    top_k = recs[:k]
    if not top_k:
        return 0.0
    artists = {track_to_artist.get(item, str(item)) for item in top_k}
    return len(artists) / len(top_k)


def novelty_at_k(recs: Sequence[int], track_self_info: Dict[int, float], default_info: float, k: int) -> float:
    top_k = recs[:k]
    if not top_k:
        return 0.0
    return float(np.mean([track_self_info.get(item, default_info) for item in top_k]))


def mean_popularity_at_k(recs: Sequence[int], track_listeners: Dict[int, int], k: int) -> float:
    top_k = recs[:k]
    if not top_k:
        return 0.0
    return float(np.mean([track_listeners.get(item, 0) for item in top_k]))


def evaluate_recommendations(
    recs_by_user: Dict[str, List[int]],
    relevant_by_user: Dict[str, Set[int]],
    catalog_df: pd.DataFrame,
    pools_by_user: Optional[Dict[str, List[int]]] = None,
    n_train_users: Optional[int] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Compute per-user and aggregate offline recommendation metrics."""
    track_to_artist = dict(zip(catalog_df["track_idx"], catalog_df["artist_name"]))
    track_listeners = dict(zip(catalog_df["track_idx"], catalog_df["train_listeners"]))

    denom_users = float(n_train_users if n_train_users is not None else max(catalog_df["train_listeners"].max(), 1))
    track_self_info = {
        int(tid): -math.log2(max(cnt, 1) / denom_users)
        for tid, cnt in track_listeners.items()
    }
    default_info = -math.log2(1.0 / denom_users)

    rows = []
    shown_top10: Set[int] = set()

    for user_id, relevant in relevant_by_user.items():
        if not relevant:
            continue
        recs = recs_by_user.get(user_id, [])
        shown_top10.update(recs[:10])

        row = {
            "user_id": user_id,
            "n_relevant": len(relevant),
            "ndcg@5": ndcg_at_k(recs, relevant, 5),
            "ndcg@10": ndcg_at_k(recs, relevant, 10),
            "recall@5": recall_at_k(recs, relevant, 5),
            "recall@10": recall_at_k(recs, relevant, 10),
            "norm_recall@10": norm_recall_at_k(recs, relevant, 10),
            "precision@10": precision_at_k(recs, relevant, 10),
            "hit_rate@10": hit_rate_at_k(recs, relevant, 10),
            "novelty@10": novelty_at_k(recs, track_self_info, default_info, 10),
            "mean_pop@10": mean_popularity_at_k(recs, track_listeners, 10),
            "artist_div@10": artist_diversity_at_k(recs, track_to_artist, 10),
        }
        if pools_by_user is not None:
            pool = pools_by_user.get(user_id, [])
            row["candidate_recall"] = recall_at_k(pool, relevant, len(pool))
        rows.append(row)

    per_user = pd.DataFrame(rows)
    metric_cols = [c for c in per_user.columns if c not in ("user_id", "n_relevant")]
    summary = {col: float(per_user[col].mean()) for col in metric_cols}
    summary["coverage@10"] = len(shown_top10) / max(len(catalog_df), 1)
    summary["n_users"] = int(len(per_user))
    return summary, per_user


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap confidence interval for mean(scores_a - scores_b)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    low = float(np.percentile(means, 100 * (alpha / 2)))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": low,
        "ci_high": high,
        "significant_positive": bool(low > 0.0),
    }
