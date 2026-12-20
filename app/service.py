import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from app.metrics import (
    REC_AGENT_BUDGET_EXHAUSTED_TOTAL,
    REC_AGENT_STEPS,
    REC_AGENT_TOOL_CALLS_TOTAL,
    REC_FALLBACKS_TOTAL,
    REC_LLM_CALLS_TOTAL,
    REC_LLM_COST_USD_TOTAL,
    REC_LLM_TOKENS_TOTAL,
    REC_REQUEST_DURATION_SECONDS,
    REC_REQUESTS_TOTAL,
    REC_STAGE_DURATION_SECONDS,
    sanitize_reason,
    sanitize_tool,
)
from src.baselines import (
    EASERecommender,
    MetadataReranker,
    PopularityRecommender,
    build_user_histories,
)
from src.llm_client import LLMConfig, OpenAICompatibleClient, load_admin_providers
from src.langgraph_agent import LangGraphCriticAgent
from src.llm_pipeline import (
    AgentLLMReranker,
    CatalogIndex,
    DirectLLMReranker,
    MetadataWithLLMFeaturesReranker,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RecommendationService:
    """Loads frozen artifacts and serves all 6 recommendation methods with Prometheus telemetry."""

    METHODS = [
        "popularity",
        "cf_ease",
        "metadata_tfidf",
        "metadata_llm_features",
        "llm_direct",
        "llm_agent",
        "llm_agent_critic",
    ]

    def __init__(self) -> None:
        self.data_dir = PROJECT_ROOT / "data" / "processed"
        self.artifacts_dir = PROJECT_ROOT / "data" / "artifacts"

        self.catalog = pd.read_parquet(self.data_dir / "catalog_metadata.parquet")
        self.listens = pd.read_parquet(self.data_dir / "listens.parquet")
        self.catalog_index = CatalogIndex(self.catalog)
        self.n_items = int(self.catalog["track_idx"].max())

        with open(self.artifacts_dir / "baseline_config.json", "r", encoding="utf-8") as f:
            self.baseline_config = json.load(f)

        self.pool_size = int(self.baseline_config.get("pool_size", 30))
        self.max_recent = int(self.baseline_config.get("max_recent_tracks", 20))

        trainval_df = self.listens[self.listens["split"].isin(["train", "val"])]
        self.seen_by_user, self.recent_all_by_user = build_user_histories(trainval_df, max_recent=None)

        # Fit frozen baseline models matching notebook 02_baselines
        self.pop_model = PopularityRecommender().fit(trainval_df)
        self.cf_model = EASERecommender(l2_reg=200.0, weighting="binary").fit(trainval_df, n_items=self.n_items)

        decay = float(self.baseline_config.get("best_metadata_recency_decay", 0.05))
        self.meta_model = MetadataReranker(recency_decay=decay).fit(self.catalog)

        llm_feat_path = self.artifacts_dir / "llm_catalog_features.parquet"
        self.has_llm_features = llm_feat_path.exists()
        llm_feat_df = pd.read_parquet(llm_feat_path) if self.has_llm_features else None
        self.meta_llm_model = MetadataWithLLMFeaturesReranker(recency_decay=decay).fit_with_llm_features(
            self.catalog, llm_feat_df
        )

        # OpenAI-compatible LLM client and rerankers
        self.llm_config = LLMConfig()
        self.llm_client = OpenAICompatibleClient(self.llm_config)
        self.admin_providers = load_admin_providers(self.llm_config)
        self.llm_direct = DirectLLMReranker(self.catalog_index, self.llm_client)
        self.llm_agent = AgentLLMReranker(self.catalog_index, self.llm_client, max_steps=3)
        self.llm_agent_critic = LangGraphCriticAgent(self.catalog_index, self.llm_client)

        # Load sample profiles from frozen test_pools.parquet
        self.test_pools_df = pd.read_parquet(self.artifacts_dir / "test_pools.parquet")
        self._search_df = self.catalog[["track_idx", "artist_name", "track_name", "train_listeners"]].copy()
        self._search_df["search_key"] = (
            self._search_df["artist_name"].fillna("") + " " + self._search_df["track_name"].fillna("")
        ).str.lower()

    def list_profiles(self, limit: int = 30) -> List[Dict[str, Any]]:
        sub = self.test_pools_df[self.test_pools_df["is_llm_subsample"]].head(limit)
        items = []
        for row in sub.itertuples(index=False):
            recent_ids = [int(x) for x in list(row.recent_tracks_20)[-5:]]
            preview = [
                f"{self.catalog_index.by_id[t]['artist_name']} - {self.catalog_index.by_id[t]['track_name']}"
                for t in recent_ids
                if t in self.catalog_index.by_id
            ]
            items.append({
                "user_id": row.user_id,
                "history_len_total": int(row.history_len_total),
                "is_short_history_p20": bool(row.is_short_history_p20),
                "recent_preview": preview,
            })
        return items

    def search_tracks(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        if not q:
            df = self._search_df.head(limit)
        else:
            df = self._search_df[self._search_df["search_key"].str.contains(q, regex=False)].head(limit)
        return [
            {
                "track_idx": int(r.track_idx),
                "artist_name": str(r.artist_name),
                "track_name": str(r.track_name),
                "train_listeners": int(r.train_listeners),
            }
            for r in df.itertuples(index=False)
        ]

    def _format_tracks(self, track_ids: Sequence[int]) -> List[Dict[str, Any]]:
        out = []
        for rank, tid in enumerate(track_ids, start=1):
            info = self.catalog_index.by_id.get(int(tid))
            if not info:
                continue
            out.append({
                "rank": rank,
                "track_idx": info["track_idx"],
                "artist_name": info["artist_name"],
                "track_name": info["track_name"],
                "genres": info["genres"][:4],
                "tags": info["tags"][:4],
                "train_listeners": info["train_listeners"],
            })
        return out

    def list_admin_providers(self) -> List[Dict[str, Any]]:
        """Return safe metadata of admin-only server LLM presets (never exposes API keys)."""
        return [
            {
                "id": p["id"],
                "label": p["label"],
                "model": p["model"],
                "base_url": p["base_url"],
            }
            for p in self.admin_providers.values()
        ]

    def recommend(
        self,
        method: str,
        user_id: Optional[str] = None,
        custom_track_ids: Optional[List[int]] = None,
        top_k: int = 10,
        model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_folder_id: Optional[str] = None,
        admin_provider_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")

        t_start = time.perf_counter()
        model_label = (model or self.llm_config.model) if method.startswith("llm_") else "none"

        # Resolve user history
        if user_id:
            seen: Set[int] = set(self.seen_by_user.get(user_id, set()))
            full_hist: List[int] = list(self.recent_all_by_user.get(user_id, []))
            recent_20 = full_hist[-self.max_recent :]
        elif custom_track_ids:
            valid_custom = [int(t) for t in custom_track_ids if int(t) in self.catalog_index.by_id]
            seen = set(valid_custom)
            full_hist = valid_custom
            recent_20 = valid_custom[-self.max_recent :]
        else:
            raise ValueError("Provide either user_id or custom_track_ids")

        # Stage 1: Candidate generation (or direct popularity)
        t_cand = time.perf_counter()
        if method == "popularity":
            ranked = self.pop_model.recommend(seen, top_k=top_k)
            cand_sec = time.perf_counter() - t_cand
            REC_STAGE_DURATION_SECONDS.labels(method=method, model=model_label, stage="candidate_generation").observe(cand_sec)
            total_sec = time.perf_counter() - t_start
            REC_REQUEST_DURATION_SECONDS.labels(method=method, model=model_label).observe(total_sec)
            REC_REQUESTS_TOTAL.labels(method=method, model=model_label, status="ok").inc()
            return {
                "requested_method": method,
                "actual_method": method,
                "model": model_label,
                "used_fallback": False,
                "fallback_reason": None,
                "latency_ms": round(total_sec * 1000.0, 2),
                "stage_latency_ms": {"candidate_generation": round(cand_sec * 1000.0, 2)},
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "trace": [],
                "recommendations": self._format_tracks(ranked[:top_k]),
            }

        cf_pool = self.cf_model.recommend(full_hist, seen, top_k=self.pool_size)
        cand_sec = time.perf_counter() - t_cand
        REC_STAGE_DURATION_SECONDS.labels(method=method, model=model_label, stage="candidate_generation").observe(cand_sec)

        if method == "cf_ease":
            total_sec = time.perf_counter() - t_start
            REC_REQUEST_DURATION_SECONDS.labels(method=method, model=model_label).observe(total_sec)
            REC_REQUESTS_TOTAL.labels(method=method, model=model_label, status="ok").inc()
            return {
                "requested_method": method,
                "actual_method": method,
                "model": model_label,
                "used_fallback": False,
                "fallback_reason": None,
                "latency_ms": round(total_sec * 1000.0, 2),
                "stage_latency_ms": {"candidate_generation": round(cand_sec * 1000.0, 2)},
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "trace": [],
                "recommendations": self._format_tracks(cf_pool[:top_k]),
            }

        if method in ("metadata_tfidf", "metadata_llm_features"):
            t_rerank = time.perf_counter()
            reranker = self.meta_model if method == "metadata_tfidf" else self.meta_llm_model
            ranked = reranker.rerank(recent_20, cf_pool)[:top_k]
            rerank_sec = time.perf_counter() - t_rerank
            REC_STAGE_DURATION_SECONDS.labels(method=method, model=model_label, stage="rerank").observe(rerank_sec)
            total_sec = time.perf_counter() - t_start
            REC_REQUEST_DURATION_SECONDS.labels(method=method, model=model_label).observe(total_sec)
            REC_REQUESTS_TOTAL.labels(method=method, model=model_label, status="ok").inc()
            return {
                "requested_method": method,
                "actual_method": method if (method == "metadata_tfidf" or self.has_llm_features) else "metadata_tfidf",
                "model": model_label,
                "used_fallback": False,
                "fallback_reason": None,
                "latency_ms": round(total_sec * 1000.0, 2),
                "stage_latency_ms": {
                    "candidate_generation": round(cand_sec * 1000.0, 2),
                    "rerank": round(rerank_sec * 1000.0, 2),
                },
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "trace": [],
                "recommendations": self._format_tracks(ranked),
            }

        # Stage 2: LLM Direct or LLM Agent (shuffle pool deterministically to mitigate position bias)
        rng = np.random.default_rng(42)
        shuffled_pool = list(cf_pool)
        rng.shuffle(shuffled_pool)

        # Build ephemeral per-request client if admin selected a server preset or user supplied session-only credentials
        if admin_provider_id:
            preset = self.admin_providers.get(admin_provider_id)
            if not preset:
                raise ValueError(f"Unknown admin provider: {admin_provider_id}")
            base_preset_cfg: LLMConfig = preset["config"]
            req_cfg = LLMConfig(
                base_url=base_preset_cfg.base_url,
                api_key=base_preset_cfg.api_key,
                model=model or base_preset_cfg.model,
                temperature=base_preset_cfg.temperature,
                timeout_sec=base_preset_cfg.timeout_sec,
                max_retries=base_preset_cfg.max_retries,
                max_rpm=base_preset_cfg.max_rpm,
                max_budget_usd=base_preset_cfg.max_budget_usd,
                price_in_per_1m=base_preset_cfg.price_in_per_1m,
                price_out_per_1m=base_preset_cfg.price_out_per_1m,
                extra_folder_id=base_preset_cfg.extra_folder_id,
                extra_headers=dict(base_preset_cfg.extra_headers),
                tls_verify=base_preset_cfg.tls_verify,
                proxy=base_preset_cfg.proxy,
            )
            req_client = OpenAICompatibleClient(req_cfg)
            direct_runner = DirectLLMReranker(self.catalog_index, req_client)
            agent_runner = AgentLLMReranker(self.catalog_index, req_client, max_steps=3)
            critic_runner = LangGraphCriticAgent(self.catalog_index, req_client)
            effective_model = req_cfg.model
        elif llm_api_key or llm_base_url or llm_folder_id:
            req_cfg = LLMConfig(
                base_url=(llm_base_url or self.llm_config.base_url).rstrip("/"),
                api_key=llm_api_key or self.llm_config.api_key,
                model=model or self.llm_config.model,
                temperature=self.llm_config.temperature,
                timeout_sec=self.llm_config.timeout_sec,
                max_retries=self.llm_config.max_retries,
                max_rpm=self.llm_config.max_rpm,
                max_budget_usd=self.llm_config.max_budget_usd,
                price_in_per_1m=self.llm_config.price_in_per_1m,
                price_out_per_1m=self.llm_config.price_out_per_1m,
                extra_folder_id=llm_folder_id if llm_folder_id is not None else self.llm_config.extra_folder_id,
            )
            req_client = OpenAICompatibleClient(req_cfg)
            direct_runner = DirectLLMReranker(self.catalog_index, req_client)
            agent_runner = AgentLLMReranker(self.catalog_index, req_client, max_steps=3)
            critic_runner = LangGraphCriticAgent(self.catalog_index, req_client)
            effective_model = req_cfg.model
        else:
            direct_runner = self.llm_direct
            agent_runner = self.llm_agent
            critic_runner = self.llm_agent_critic
            effective_model = model

        if method == "llm_direct":
            res = direct_runner.rerank(recent_20, shuffled_pool, fallback_order=cf_pool, top_k=top_k, model=effective_model)
        elif method == "llm_agent":
            res = agent_runner.rerank(recent_20, shuffled_pool, fallback_order=cf_pool, top_k=top_k, model=effective_model)
        else:
            res = critic_runner.rerank(recent_20, shuffled_pool, fallback_order=cf_pool, top_k=top_k, model=effective_model)

        model_label = res.model
        total_sec = time.perf_counter() - t_start
        REC_REQUEST_DURATION_SECONDS.labels(method=method, model=model_label).observe(total_sec)
        if res.llm_latency_ms > 0:
            REC_STAGE_DURATION_SECONDS.labels(method=method, model=model_label, stage="llm_call").observe(res.llm_latency_ms / 1000.0)
        if res.tool_latency_ms > 0:
            REC_STAGE_DURATION_SECONDS.labels(method=method, model=model_label, stage="agent_tool").observe(res.tool_latency_ms / 1000.0)

        llm_status = "fallback" if res.used_fallback else "ok"
        REC_LLM_CALLS_TOTAL.labels(method=method, model=model_label, status=llm_status).inc(res.llm_calls)
        if res.prompt_tokens > 0:
            REC_LLM_TOKENS_TOTAL.labels(method=method, model=model_label, direction="input").inc(res.prompt_tokens)
        if res.completion_tokens > 0:
            REC_LLM_TOKENS_TOTAL.labels(method=method, model=model_label, direction="output").inc(res.completion_tokens)
        if res.cost_usd > 0:
            REC_LLM_COST_USD_TOTAL.labels(method=method, model=model_label).inc(res.cost_usd)

        if method in ("llm_agent", "llm_agent_critic"):
            REC_AGENT_STEPS.labels(model=model_label).observe(res.llm_calls)
            for step_info in res.trace:
                if step_info.get("tool"):
                    REC_AGENT_TOOL_CALLS_TOTAL.labels(
                        model=model_label,
                        tool=sanitize_tool(str(step_info.get("tool", "unknown"))),
                    ).inc()
            if res.budget_exhausted:
                REC_AGENT_BUDGET_EXHAUSTED_TOTAL.labels(model=model_label).inc()

        if res.used_fallback:
            reason_lbl = sanitize_reason(str(res.fallback_reason or "other"))
            REC_FALLBACKS_TOTAL.labels(method=method, model=model_label, reason=reason_lbl).inc()
            REC_REQUESTS_TOTAL.labels(method=method, model=model_label, status="fallback").inc()
        else:
            REC_REQUESTS_TOTAL.labels(method=method, model=model_label, status="ok").inc()

        return {
            "requested_method": method,
            "actual_method": "cf_ease (fallback)" if res.used_fallback else method,
            "model": model_label,
            "used_fallback": res.used_fallback,
            "fallback_reason": res.fallback_reason,
            "latency_ms": round(total_sec * 1000.0, 2),
            "stage_latency_ms": {
                "candidate_generation": round(cand_sec * 1000.0, 2),
                "llm_call": round(res.llm_latency_ms, 2),
                "agent_tool": round(res.tool_latency_ms, 2),
            },
            "llm_calls": res.llm_calls,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "cost_usd": round(res.cost_usd, 6),
            "trace": res.trace,
            "recommendations": self._format_tracks(res.ranked_tracks[:top_k]),
        }
