import json
import pandas as pd

from src.langgraph_agent import LangGraphCriticAgent
from src.llm_client import LLMCallResult, LLMConfig, extract_json_object
from src.llm_pipeline import AgentLLMReranker, CatalogIndex, DirectLLMReranker


def _mini_catalog():
    df = pd.DataFrame([
        {"track_idx": 1, "artist_name": "Radiohead", "track_name": "Karma Police", "genres": ["alternative rock"], "tags": ["indie"], "artist_country": "GB", "length_ms": 264000, "train_listeners": 120},
        {"track_idx": 2, "artist_name": "Muse", "track_name": "Hysteria", "genres": ["alternative rock"], "tags": ["rock"], "artist_country": "GB", "length_ms": 227000, "train_listeners": 95},
        {"track_idx": 3, "artist_name": "Portishead", "track_name": "Roads", "genres": ["trip-hop"], "tags": ["electronic"], "artist_country": "GB", "length_ms": 302000, "train_listeners": 80},
        {"track_idx": 4, "artist_name": "Massive Attack", "track_name": "Teardrop", "genres": ["trip-hop"], "tags": ["electronic"], "artist_country": "GB", "length_ms": 330000, "train_listeners": 110},
        {"track_idx": 5, "artist_name": "Coldplay", "track_name": "Clocks", "genres": ["pop rock"], "tags": ["britpop"], "artist_country": "GB", "length_ms": 307000, "train_listeners": 130},
        {"track_idx": 6, "artist_name": "Bjork", "track_name": "Joga", "genres": ["electronic"], "tags": ["art pop"], "artist_country": "IS", "length_ms": 305000, "train_listeners": 70},
    ])
    return CatalogIndex(df)


class _StubClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.idx = 0
        self.config = LLMConfig(api_key="test", model="stub-model")

    def chat(self, messages, model=None, temperature=None, max_tokens=512, json_mode=True):
        text = self.outputs[min(self.idx, len(self.outputs) - 1)]
        self.idx += 1
        return LLMCallResult(
            content=text,
            prompt_tokens=100,
            completion_tokens=40,
            latency_ms=10.0,
            cost_usd=0.00004,
            model=model or "stub-model",
            status="ok",
        )


def test_extract_json_object_with_fence():
    raw = '```json\n{"ranked_track_ids": [2, 3], "ok": true}\n```'
    parsed = extract_json_object(raw)
    assert parsed == {"ranked_track_ids": [2, 3], "ok": True}


def test_direct_reranker_valid_and_fallback():
    cidx = _mini_catalog()
    pool = [2, 3, 4, 5, 6]

    ok_client = _StubClient([json.dumps({"ranked_track_ids": [6, 4, 3, 2, 5], "reason": "fit"})])
    res = DirectLLMReranker(cidx, ok_client).rerank([1], pool, fallback_order=pool, top_k=5)
    assert not res.used_fallback
    assert res.ranked_tracks == [6, 4, 3, 2, 5]

    bad_client = _StubClient(["not valid json"])
    res_fb = DirectLLMReranker(cidx, bad_client).rerank([1], pool, fallback_order=pool, top_k=5)
    assert res_fb.used_fallback
    assert res_fb.ranked_tracks == pool


def test_agent_reranker_tool_calls():
    cidx = _mini_catalog()
    pool = [2, 3, 4, 5, 6]
    client = _StubClient([
        json.dumps({"action": "tool", "tool": "get_profile_stats", "args": {}, "thought": "stats"}),
        json.dumps({"action": "tool", "tool": "check_artist_diversity", "args": {"track_ids": [3, 4, 6, 2, 5]}, "thought": "div"}),
        json.dumps({"action": "final", "ranked_track_ids": [3, 4, 6, 2, 5], "thought": "done"}),
    ])
    res = AgentLLMReranker(cidx, client, max_steps=3).rerank([1], pool, fallback_order=pool, top_k=5)
    assert not res.used_fallback
    assert res.llm_calls == 3
    assert [s.get("tool") for s in res.trace if s["action"] == "tool"] == ["get_profile_stats", "check_artist_diversity"]


def test_langgraph_critic_agent_with_refine():
    cidx = _mini_catalog()
    pool = [2, 3, 4, 5, 6]
    client = _StubClient([
        json.dumps({"profile_summary": "Likes alternative rock and trip-hop."}),
        json.dumps({"ranked_track_ids": [2, 3, 4, 5, 6], "reason": "initial draft"}),
        json.dumps({"approved": False, "feedback": "Move trip-hop tracks higher."}),
        json.dumps({"ranked_track_ids": [3, 4, 6, 2, 5], "reason": "refined order"}),
    ])
    res = LangGraphCriticAgent(cidx, client, min_diversity_ratio=0.7).rerank([1], pool, fallback_order=pool, top_k=5)
    assert not res.used_fallback
    assert res.llm_calls == 4
    assert res.ranked_tracks == [3, 4, 6, 2, 5]
    assert [s["action"] for s in res.trace] == ["profile_analyst", "draft_ranker", "critic_verifier", "refine"]
