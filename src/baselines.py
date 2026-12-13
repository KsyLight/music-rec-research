from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def build_user_histories(
    df: pd.DataFrame,
    max_recent: Optional[int] = None,
) -> Tuple[Dict[str, Set[int]], Dict[str, List[int]]]:
    """Return full seen track sets and chronologically ordered unique recent tracks per user."""
    ordered = df.sort_values("timestamp_utc")
    seen_by_user: Dict[str, Set[int]] = {}
    recent_by_user: Dict[str, List[int]] = {}

    for uid, grp in ordered.groupby("user_id", sort=False):
        tracks = grp["track_idx"].to_numpy()
        seen_by_user[uid] = set(tracks.tolist())
        # Keep last occurrence of each unique track to preserve recency order
        last_seen = {}
        for pos, tid in enumerate(tracks):
            last_seen[int(tid)] = pos
        unique_ordered = [tid for tid, _ in sorted(last_seen.items(), key=lambda x: x[1])]
        if max_recent is not None:
            unique_ordered = unique_ordered[-max_recent:]
        recent_by_user[uid] = unique_ordered

    return seen_by_user, recent_by_user


def build_discovery_targets(
    eval_df: pd.DataFrame,
    seen_by_user: Dict[str, Set[int]],
) -> Dict[str, Set[int]]:
    """Return unique new tracks per user in eval_df that were not seen in history."""
    targets: Dict[str, Set[int]] = {}
    for uid, grp in eval_df.groupby("user_id", sort=False):
        seen = seen_by_user.get(uid)
        if not seen:
            continue
        new_tracks = set(grp["track_idx"].unique().tolist()) - seen
        if new_tracks:
            targets[uid] = new_tracks
    return targets


class PopularityRecommender:
    """Ranks catalog tracks by unique listeners in training window."""

    def __init__(self) -> None:
        self.popular_tracks: List[int] = []

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        stats = (
            train_df.groupby("track_idx", as_index=False)
            .agg(listeners=("user_id", "nunique"), plays=("user_id", "count"))
            .sort_values(["listeners", "plays", "track_idx"], ascending=[False, False, True])
        )
        self.popular_tracks = stats["track_idx"].astype(int).tolist()
        return self

    def recommend(self, seen: Set[int], top_k: int = 30) -> List[int]:
        recs = []
        for tid in self.popular_tracks:
            if tid not in seen:
                recs.append(tid)
                if len(recs) >= top_k:
                    break
        return recs


def _build_interaction_matrix(
    train_df: pd.DataFrame,
    n_items: int,
    weighting: str = "log1p",
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> Tuple[sparse.csr_matrix, Dict[str, int]]:
    """Build sparse user-item interaction matrix (rows: users, cols: track_idx 1..n_items)."""
    users = sorted(train_df["user_id"].unique().tolist())
    user_to_row = {u: i for i, u in enumerate(users)}

    counts = train_df.groupby(["user_id", "track_idx"]).size().reset_index(name="cnt")
    rows = counts["user_id"].map(user_to_row).to_numpy(dtype=np.int32)
    cols = counts["track_idx"].to_numpy(dtype=np.int32) - 1  # track_idx is 1-based
    vals = counts["cnt"].to_numpy(dtype=np.float32)

    if weighting == "binary":
        data = np.ones_like(vals, dtype=np.float32)
    elif weighting == "log1p":
        data = np.log1p(vals).astype(np.float32)
    elif weighting == "bm25":
        mat = sparse.csr_matrix((np.ones_like(vals, dtype=np.float32), (rows, cols)), shape=(len(users), n_items))
        item_df = np.asarray(mat.sum(axis=0)).ravel()
        idf = np.log((len(users) - item_df + 0.5) / (item_df + 0.5) + 1.0).astype(np.float32)
        user_len = np.asarray(mat.sum(axis=1)).ravel()
        avg_len = float(user_len.mean()) if len(user_len) else 1.0
        tf = np.log1p(vals).astype(np.float32)
        denom = tf + bm25_k1 * (1.0 - bm25_b + bm25_b * (user_len[rows] / avg_len))
        data = (idf[cols] * (tf * (bm25_k1 + 1.0) / denom)).astype(np.float32)
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    X = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), n_items), dtype=np.float32)
    return X, user_to_row


class ItemKNNRecommender:
    """Fast implicit Item-kNN using L2-normalized item columns without dense I x I materialization."""

    def __init__(self, weighting: str = "bm25", recency_decay: float = 0.0) -> None:
        self.weighting = weighting
        self.recency_decay = recency_decay
        self.X_norm: Optional[sparse.csr_matrix] = None
        self.X_norm_T: Optional[sparse.csr_matrix] = None
        self.n_items: int = 0
        self.pop_fallback: PopularityRecommender = PopularityRecommender()

    def fit(self, train_df: pd.DataFrame, n_items: int) -> "ItemKNNRecommender":
        self.n_items = n_items
        self.pop_fallback.fit(train_df)
        X, _ = _build_interaction_matrix(train_df, n_items=n_items, weighting=self.weighting)
        # Normalize columns (items) so X_norm.T @ X_norm gives cosine item-item similarity
        self.X_norm = normalize(X, norm="l2", axis=0, copy=True).tocsr()
        self.X_norm_T = self.X_norm.T.tocsr()
        return self

    def score_from_history(self, recent_tracks: Sequence[int]) -> np.ndarray:
        if not recent_tracks:
            return np.zeros(self.n_items, dtype=np.float32)
        cols = np.asarray(recent_tracks, dtype=np.int32) - 1
        if self.recency_decay > 0.0:
            n = len(cols)
            weights = np.exp(-self.recency_decay * (n - 1 - np.arange(n, dtype=np.float32)))
        else:
            weights = np.ones(len(cols), dtype=np.float32)
        q = sparse.csr_matrix((weights, (np.zeros(len(cols), dtype=np.int32), cols)), shape=(1, self.n_items), dtype=np.float32)
        # s = (q @ X_norm.T) @ X_norm  -> shape (1, n_items)
        user_proj = q @ self.X_norm_T
        scores = np.asarray((user_proj @ self.X_norm).todense()).ravel()
        return scores

    def recommend(self, recent_tracks: Sequence[int], seen: Set[int], top_k: int = 30) -> List[int]:
        scores = self.score_from_history(recent_tracks)
        if seen:
            seen_cols = np.asarray(list(seen), dtype=np.int32) - 1
            scores[seen_cols] = -np.inf

        # Pick top_k positive-score items, then pad with popular tracks if needed
        pos_mask = scores > 0
        n_pos = int(pos_mask.sum())
        recs: List[int] = []
        if n_pos > 0:
            take = min(top_k, n_pos)
            top_idx = np.argpartition(scores, -take)[-take:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            recs = [int(i + 1) for i in top_idx if scores[i] > 0]

        if len(recs) < top_k:
            used = seen | set(recs)
            for tid in self.pop_fallback.popular_tracks:
                if tid not in used:
                    recs.append(tid)
                    if len(recs) >= top_k:
                        break
        return recs[:top_k]


class EASERecommender:
    """Exact closed-form EASE^R solved via Woodbury identity on the U x U Gram matrix (U << I)."""

    def __init__(self, l2_reg: float = 200.0, weighting: str = "binary") -> None:
        self.l2_reg = float(l2_reg)
        self.weighting = weighting
        self.X: Optional[sparse.csr_matrix] = None
        self.X_T: Optional[sparse.csr_matrix] = None
        self.M: Optional[np.ndarray] = None
        self.inv_diag_scale: Optional[np.ndarray] = None
        self.n_items: int = 0
        self.pop_fallback: PopularityRecommender = PopularityRecommender()

    def fit(self, train_df: pd.DataFrame, n_items: int) -> "EASERecommender":
        self.n_items = n_items
        self.pop_fallback.fit(train_df)
        X, _ = _build_interaction_matrix(train_df, n_items=n_items, weighting=self.weighting)
        self.X = X.tocsr()
        self.X_T = X.T.tocsr()

        n_users = X.shape[0]
        gram_u = (X @ self.X_T).toarray().astype(np.float64)
        gram_u[np.diag_indices(n_users)] += self.l2_reg
        self.M = np.linalg.inv(gram_u)

        # Diagonal of P = (1/lam) * (I - X^T M X): diag_scale_j = 1 - (X^T M X)_{jj}
        MX = self.M @ X.toarray().astype(np.float64)
        diag_quad = np.einsum("ij,ij->j", MX, X.toarray().astype(np.float64))
        diag_scale = np.maximum(1.0 - diag_quad, 1e-8)
        self.inv_diag_scale = (1.0 / diag_scale).astype(np.float32)
        return self

    def score_from_history(self, recent_tracks: Sequence[int]) -> np.ndarray:
        if not recent_tracks:
            return np.zeros(self.n_items, dtype=np.float32)
        cols = np.asarray(recent_tracks, dtype=np.int32) - 1
        q = sparse.csr_matrix(
            (np.ones(len(cols), dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), cols)),
            shape=(1, self.n_items),
            dtype=np.float32,
        )
        # For unseen items (q_j = 0): (q B)_j = (q X^T M X)_j / (1 - (X^T M X)_{jj})
        qXt = (q @ self.X_T).toarray().astype(np.float64)  # (1, U)
        qXtM = qXt @ self.M  # (1, U)
        raw_scores = np.asarray(qXtM @ self.X).ravel()
        return (raw_scores * self.inv_diag_scale).astype(np.float32)

    def recommend(self, recent_tracks: Sequence[int], seen: Set[int], top_k: int = 30) -> List[int]:
        scores = self.score_from_history(recent_tracks)
        if seen:
            seen_cols = np.asarray(list(seen), dtype=np.int32) - 1
            scores[seen_cols] = -np.inf

        take = min(top_k, self.n_items - len(seen))
        recs: List[int] = []
        if take > 0:
            top_idx = np.argpartition(scores, -take)[-take:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            recs = [int(i + 1) for i in top_idx if np.isfinite(scores[i])]

        if len(recs) < top_k:
            used = seen | set(recs)
            for tid in self.pop_fallback.popular_tracks:
                if tid not in used:
                    recs.append(tid)
                    if len(recs) >= top_k:
                        break
        return recs[:top_k]


class MetadataReranker:
    """TF-IDF cosine reranker over track metadata (artist, title, genres, tags, country)."""

    def __init__(self, recency_decay: float = 0.05, ngram_max: int = 2, max_features: int = 40000) -> None:
        self.recency_decay = recency_decay
        self.ngram_max = ngram_max
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.item_matrix: Optional[sparse.csr_matrix] = None

    @staticmethod
    def _build_doc(row: pd.Series) -> str:
        parts = []
        artist = str(row["artist_name"]) if pd.notna(row["artist_name"]) else ""
        title = str(row["track_name"]) if pd.notna(row["track_name"]) else ""
        if artist:
            # Slight boost to artist tokens
            parts.append(f"{artist} {artist}")
        if title:
            parts.append(title)
        genres = row["genres"]
        if genres is not None and len(genres) > 0:
            g_str = " ".join(str(g) for g in genres)
            parts.append(f"{g_str} {g_str}")
        tags = row["tags"]
        if tags is not None and len(tags) > 0:
            parts.append(" ".join(str(t) for t in tags))
        country = row["artist_country"]
        if pd.notna(country) and str(country).strip():
            parts.append(f"country_{country}")
        return " ".join(parts)

    def fit(self, catalog_df: pd.DataFrame) -> "MetadataReranker":
        ordered = catalog_df.sort_values("track_idx").reset_index(drop=True)
        docs = ordered.apply(self._build_doc, axis=1).tolist()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, self.ngram_max),
            max_features=self.max_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.item_matrix = self.vectorizer.fit_transform(docs).tocsr()
        return self

    def rerank(self, recent_tracks: Sequence[int], candidate_pool: Sequence[int]) -> List[int]:
        if not candidate_pool:
            return []
        if not recent_tracks:
            return list(candidate_pool)

        hist_cols = np.asarray(recent_tracks, dtype=np.int32) - 1
        n = len(hist_cols)
        if self.recency_decay > 0.0:
            weights = np.exp(-self.recency_decay * (n - 1 - np.arange(n, dtype=np.float32)))
        else:
            weights = np.ones(n, dtype=np.float32)
        weights = weights / weights.sum()

        hist_vecs = self.item_matrix[hist_cols]
        user_vec = sparse.csr_matrix(weights) @ hist_vecs
        user_vec = normalize(user_vec, norm="l2", axis=1)

        cand_cols = np.asarray(candidate_pool, dtype=np.int32) - 1
        cand_vecs = self.item_matrix[cand_cols]
        sims = np.asarray((cand_vecs @ user_vec.T).todense()).ravel()

        # Stable sort: preserve candidate_pool order on exact ties
        order = sorted(range(len(candidate_pool)), key=lambda i: (-float(sims[i]), i))
        return [int(candidate_pool[i]) for i in order]
