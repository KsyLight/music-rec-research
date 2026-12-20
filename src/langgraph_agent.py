import json
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from src.llm_client import OpenAICompatibleClient, extract_json_object
from src.llm_pipeline import CatalogIndex, RerankResult, _validate_ranked_list
from src.mlflow_tracking import mlflow_span


class CriticAgentState(TypedDict, total=False):
    recent_tracks: List[int]
    candidate_pool: List[int]
    fallback_order: List[int]
    top_k: int
    model: Optional[str]

    profile_stats: Dict[str, Any]
    profile_summary: str
    draft_ids: List[int]
    diversity_report: Dict[str, Any]
    critic_approved: bool
    critic_feedback: str
    final_ids: List[int]

    used_fallback: bool
    fallback_reason: Optional[str]
    llm_calls: int
    llm_latency_ms: float
    tool_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    used_model: str
    trace: List[Dict[str, Any]]


class LangGraphCriticAgent:
    """
    LangGraph StateGraph agent with conditional reflection/critique (2 to 4 LLM calls):
      START -> profile_analyst -> draft_ranker -> critic_verifier
                                                      |-- approved --> END
                                                      |-- needs work -> refine -> END
    """

    def __init__(
        self,
        catalog_index: CatalogIndex,
        client: OpenAICompatibleClient,
        min_diversity_ratio: float = 0.7,
    ) -> None:
        self.catalog_index = catalog_index
        self.client = client
        self.min_diversity_ratio = min_diversity_ratio
        self.graph = self._build_graph()

    def _compute_profile_stats(self, recent_tracks: Sequence[int]) -> Dict[str, Any]:
        genres, tags, artists, countries = Counter(), Counter(), Counter(), Counter()
        for tid in recent_tracks:
            item = self.catalog_index.by_id.get(int(tid))
            if not item:
                continue
            artists[item["artist_name"]] += 1
            if item["artist_country"]:
                countries[item["artist_country"]] += 1
            for g in item["genres"]:
                genres[g] += 1
            for t in item["tags"]:
                tags[t] += 1
        return {
            "history_size": len(recent_tracks),
            "top_artists": artists.most_common(6),
            "top_genres": genres.most_common(8),
            "top_tags": tags.most_common(8),
            "top_countries": countries.most_common(4),
        }

    def _compute_diversity(self, track_ids: Sequence[int], pool_set: set) -> Dict[str, Any]:
        artist_counts = Counter()
        valid_cnt = 0
        for tid in track_ids:
            if tid in pool_set and tid in self.catalog_index.by_id:
                artist_counts[self.catalog_index.by_id[tid]["artist_name"]] += 1
                valid_cnt += 1
        unique_artists = len(artist_counts)
        ratio = round(unique_artists / max(valid_cnt, 1), 3)
        repeated = {a: c for a, c in artist_counts.items() if c > 1}
        return {
            "checked": valid_cnt,
            "unique_artists": unique_artists,
            "diversity_ratio": ratio,
            "repeated_artists": repeated,
        }

    def _node_profile_analyst(self, state: CriticAgentState) -> CriticAgentState:
        with mlflow_span("profile_analyst", span_type="CHAIN", inputs={"history_len": len(state["recent_tracks"])}) as span:
            t_tool = time.perf_counter()
            stats = self._compute_profile_stats(state["recent_tracks"])
            tool_ms = (time.perf_counter() - t_tool) * 1000.0

            hist_lines = [self.catalog_index.compact_card(tid) for tid in state["recent_tracks"]]
            res = self.client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a music taste analyst. Summarize the user's taste into 2 to 3 concise "
                            "musical clusters and note any recent shift in the last 5 tracks. "
                            'Return strictly JSON: {"profile_summary": "concise 2-sentence summary"}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Aggregated stats: {json.dumps(stats, ensure_ascii=False)}\n"
                            "Recent tracks (oldest -> newest):\n" + "\n".join(hist_lines)
                        ),
                    },
                ],
                model=state.get("model"),
                max_tokens=1500,
                json_mode=True,
            )

            trace = list(state.get("trace", []))
            if res.status != "ok":
                trace.append({"step": 1, "action": "profile_analyst", "status": res.status, "error": res.error})
                return {
                    "profile_stats": stats,
                    "used_fallback": True,
                    "fallback_reason": res.status,
                    "final_ids": list(state["fallback_order"][: state["top_k"]]),
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                    "tool_latency_ms": state.get("tool_latency_ms", 0.0) + tool_ms,
                    "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                    "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                    "used_model": res.model,
                    "trace": trace,
                }

            parsed = extract_json_object(res.content) or {}
            summary = str(parsed.get("profile_summary") or res.content[:240])
            trace.append({
                "step": 1,
                "action": "profile_analyst",
                "tool": "get_profile_stats",
                "tool_latency_ms": round(tool_ms, 2),
                "thought": summary[:180],
            })
            if span is not None:
                span.set_outputs({"profile_summary": summary, "tokens": res.prompt_tokens + res.completion_tokens})

            return {
                "profile_stats": stats,
                "profile_summary": summary,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                "tool_latency_ms": state.get("tool_latency_ms", 0.0) + tool_ms,
                "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                "used_model": res.model,
                "trace": trace,
            }

    def _node_draft_ranker(self, state: CriticAgentState) -> CriticAgentState:
        if state.get("used_fallback"):
            return {}

        with mlflow_span("draft_ranker", span_type="LLM", inputs={"pool_size": len(state["candidate_pool"])}) as span:
            cand_lines = [self.catalog_index.compact_card(tid) for tid in state["candidate_pool"]]
            top_k = state["top_k"]
            res = self.client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a music recommendation ranker. Based on the user taste summary and candidate pool, "
                            f"select and rank the top {top_k} unique track_idx values from the pool. "
                            'Return strictly JSON: {"ranked_track_ids": [int, ...], "reason": "short summary"}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Taste summary: {state.get('profile_summary', '')}\n\n"
                            f"Candidate pool ({len(cand_lines)} tracks):\n" + "\n".join(cand_lines)
                        ),
                    },
                ],
                model=state.get("model"),
                max_tokens=2500,
                json_mode=True,
            )

            trace = list(state.get("trace", []))
            if res.status != "ok":
                trace.append({"step": 2, "action": "draft_ranker", "status": res.status, "error": res.error})
                return {
                    "used_fallback": True,
                    "fallback_reason": res.status,
                    "final_ids": list(state["fallback_order"][:top_k]),
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                    "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                    "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                    "used_model": res.model,
                    "trace": trace,
                }

            parsed = extract_json_object(res.content) or {}
            draft, err = _validate_ranked_list(
                parsed.get("ranked_track_ids"), state["candidate_pool"], state["fallback_order"], top_k=top_k
            )
            if err is not None:
                trace.append({"step": 2, "action": "draft_ranker", "status": "fallback", "error": err})
                return {
                    "used_fallback": True,
                    "fallback_reason": err,
                    "final_ids": draft,
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                    "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                    "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                    "used_model": res.model,
                    "trace": trace,
                }

            trace.append({"step": 2, "action": "draft_ranker", "status": "ok", "thought": str(parsed.get("reason", ""))[:180]})
            if span is not None:
                span.set_outputs({"draft_ids": draft})
            return {
                "draft_ids": draft,
                "final_ids": draft,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                "used_model": res.model,
                "trace": trace,
            }

    def _node_critic_verifier(self, state: CriticAgentState) -> CriticAgentState:
        if state.get("used_fallback"):
            return {"critic_approved": True}

        with mlflow_span("critic_verifier", span_type="CHAIN", inputs={"draft_ids": state.get("draft_ids", [])}) as span:
            t_tool = time.perf_counter()
            pool_set = {int(x) for x in state["candidate_pool"]}
            div_report = self._compute_diversity(state["draft_ids"], pool_set)
            draft_details = [self.catalog_index.full_details(tid) for tid in state["draft_ids"]]
            tool_ms = (time.perf_counter() - t_tool) * 1000.0

            res = self.client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict music recommendation critic. Review the draft top-K list against the user's "
                            "taste summary and artist diversity report. Approve if the list fits the taste well and does "
                            "not over-repeat artists (target diversity_ratio >= 0.7). "
                            'Return strictly JSON: {"approved": bool, "feedback": "short actionable critique"}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Taste summary: {state.get('profile_summary', '')}\n"
                            f"Diversity report: {json.dumps(div_report, ensure_ascii=False)}\n"
                            f"Draft tracks: {json.dumps(draft_details, ensure_ascii=False)}"
                        ),
                    },
                ],
                model=state.get("model"),
                max_tokens=1500,
                json_mode=True,
            )

            trace = list(state.get("trace", []))
            if res.status != "ok":
                # Keep valid draft if critic fails
                trace.append({"step": 3, "action": "critic_verifier", "status": "skipped_on_error", "error": res.error})
                return {
                    "diversity_report": div_report,
                    "critic_approved": True,
                    "critic_feedback": "",
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                    "tool_latency_ms": state.get("tool_latency_ms", 0.0) + tool_ms,
                    "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                    "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                    "trace": trace,
                }

            parsed = extract_json_object(res.content) or {}
            approved = bool(parsed.get("approved", True)) and div_report["diversity_ratio"] >= self.min_diversity_ratio
            feedback = str(parsed.get("feedback", ""))
            trace.append({
                "step": 3,
                "action": "critic_verifier",
                "tool": "check_artist_diversity",
                "tool_latency_ms": round(tool_ms, 2),
                "thought": f"approved={approved}, div={div_report['diversity_ratio']}: {feedback[:150]}",
            })
            if span is not None:
                span.set_outputs({"approved": approved, "diversity_ratio": div_report["diversity_ratio"], "feedback": feedback})

            return {
                "diversity_report": div_report,
                "critic_approved": approved,
                "critic_feedback": feedback,
                "llm_calls": state.get("llm_calls", 0) + 1,
                "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                "tool_latency_ms": state.get("tool_latency_ms", 0.0) + tool_ms,
                "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                "trace": trace,
            }

    def _node_refine(self, state: CriticAgentState) -> CriticAgentState:
        with mlflow_span("refine_ranker", span_type="LLM", inputs={"feedback": state.get("critic_feedback", "")}) as span:
            top_k = state["top_k"]
            cand_lines = [self.catalog_index.compact_card(tid) for tid in state["candidate_pool"]]
            res = self.client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You are refining a top-{top_k} music recommendation list based on critic feedback. "
                            "Improve artist diversity and taste alignment using ONLY track_idx values from the candidate pool. "
                            'Return strictly JSON: {"ranked_track_ids": [int, ...], "reason": "short summary"}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Taste summary: {state.get('profile_summary', '')}\n"
                            f"Previous draft: {state.get('draft_ids', [])}\n"
                            f"Critic feedback: {state.get('critic_feedback', '')}\n\n"
                            "Full candidate pool:\n" + "\n".join(cand_lines)
                        ),
                    },
                ],
                model=state.get("model"),
                max_tokens=2500,
                json_mode=True,
            )

            trace = list(state.get("trace", []))
            if res.status == "ok":
                parsed = extract_json_object(res.content) or {}
                refined, err = _validate_ranked_list(
                    parsed.get("ranked_track_ids"), state["candidate_pool"], state["draft_ids"], top_k=top_k
                )
                if err is None:
                    trace.append({"step": 4, "action": "refine", "status": "ok", "thought": str(parsed.get("reason", ""))[:180]})
                    if span is not None:
                        span.set_outputs({"refined_ids": refined})
                    return {
                        "final_ids": refined,
                        "llm_calls": state.get("llm_calls", 0) + 1,
                        "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                        "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                        "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                        "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                        "trace": trace,
                    }

            trace.append({"step": 4, "action": "refine", "status": "kept_draft"})
            return {
                "final_ids": state.get("draft_ids", state["fallback_order"][:top_k]),
                "llm_calls": state.get("llm_calls", 0) + 1,
                "llm_latency_ms": state.get("llm_latency_ms", 0.0) + res.latency_ms,
                "prompt_tokens": state.get("prompt_tokens", 0) + res.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + res.completion_tokens,
                "cost_usd": state.get("cost_usd", 0.0) + res.cost_usd,
                "trace": trace,
            }

    @staticmethod
    def _should_refine(state: CriticAgentState) -> str:
        if state.get("used_fallback") or state.get("critic_approved", True):
            return "end"
        return "refine"

    def _build_graph(self):
        builder = StateGraph(CriticAgentState)
        builder.add_node("profile_analyst", self._node_profile_analyst)
        builder.add_node("draft_ranker", self._node_draft_ranker)
        builder.add_node("critic_verifier", self._node_critic_verifier)
        builder.add_node("refine", self._node_refine)

        builder.add_edge(START, "profile_analyst")
        builder.add_edge("profile_analyst", "draft_ranker")
        builder.add_edge("draft_ranker", "critic_verifier")
        builder.add_conditional_edges(
            "critic_verifier",
            self._should_refine,
            {"refine": "refine", "end": END},
        )
        builder.add_edge("refine", END)
        return builder.compile()

    def rerank(
        self,
        recent_tracks: Sequence[int],
        candidate_pool: Sequence[int],
        fallback_order: Sequence[int],
        top_k: int = 10,
        model: Optional[str] = None,
    ) -> RerankResult:
        t0 = time.perf_counter()
        init_state: CriticAgentState = {
            "recent_tracks": [int(x) for x in recent_tracks],
            "candidate_pool": [int(x) for x in candidate_pool],
            "fallback_order": [int(x) for x in fallback_order],
            "top_k": top_k,
            "model": model,
            "used_fallback": False,
            "fallback_reason": None,
            "llm_calls": 0,
            "llm_latency_ms": 0.0,
            "tool_latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "used_model": model or self.client.config.model,
            "trace": [],
        }

        with mlflow_span(
            "langgraph_critic_agent",
            span_type="AGENT",
            inputs={"n_recent": len(recent_tracks), "pool_size": len(candidate_pool), "top_k": top_k},
            attributes={"model": init_state["used_model"]},
        ) as root_span:
            out = self.graph.invoke(init_state)
            total_ms = (time.perf_counter() - t0) * 1000.0
            final_ids = out.get("final_ids") or list(fallback_order[:top_k])
            if root_span is not None:
                root_span.set_outputs({
                    "ranked_tracks": final_ids[:top_k],
                    "used_fallback": bool(out.get("used_fallback", False)),
                    "llm_calls": int(out.get("llm_calls", 0)),
                    "cost_usd": float(out.get("cost_usd", 0.0)),
                })

        return RerankResult(
            ranked_tracks=final_ids[:top_k],
            used_fallback=bool(out.get("used_fallback", False)),
            fallback_reason=out.get("fallback_reason"),
            latency_ms=total_ms,
            llm_latency_ms=float(out.get("llm_latency_ms", 0.0)),
            tool_latency_ms=float(out.get("tool_latency_ms", 0.0)),
            llm_calls=int(out.get("llm_calls", 0)),
            prompt_tokens=int(out.get("prompt_tokens", 0)),
            completion_tokens=int(out.get("completion_tokens", 0)),
            cost_usd=float(out.get("cost_usd", 0.0)),
            model=str(out.get("used_model", model or self.client.config.model)),
            trace=list(out.get("trace", [])),
            budget_exhausted=False,
        )
