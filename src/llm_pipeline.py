import concurrent.futures
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.baselines import MetadataReranker
from src.llm_client import OpenAICompatibleClient, extract_json_object
from src.mlflow_tracking import mlflow_span


@dataclass
class RerankResult:
    ranked_tracks: List[int]
    used_fallback: bool
    fallback_reason: Optional[str]
    latency_ms: float
    llm_latency_ms: float
    tool_latency_ms: float
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str
    trace: List[Dict[str, Any]] = field(default_factory=list)
    budget_exhausted: bool = False


class CatalogIndex:
    """Fast in-memory lookup of pre-split catalog metadata for prompts and agent tools."""

    def __init__(self, catalog_df: pd.DataFrame) -> None:
        self.df = catalog_df.copy()
        self.by_id: Dict[int, Dict[str, Any]] = {}
        for row in self.df.itertuples(index=False):
            genres = [str(g) for g in (row.genres if row.genres is not None else [])]
            tags = [str(t) for t in (row.tags if row.tags is not None else [])]
            self.by_id[int(row.track_idx)] = {
                "track_idx": int(row.track_idx),
                "artist_name": str(row.artist_name),
                "track_name": str(row.track_name),
                "genres": genres,
                "tags": tags,
                "artist_country": str(row.artist_country) if pd.notna(row.artist_country) else None,
                "length_ms": int(row.length_ms) if pd.notna(row.length_ms) else None,
                "train_listeners": int(row.train_listeners),
            }

    def compact_card(self, track_idx: int) -> str:
        item = self.by_id.get(int(track_idx))
        if not item:
            return f"[{track_idx}] Unknown"
        g_part = f" | genres: {', '.join(item['genres'][:4])}" if item["genres"] else ""
        t_part = f" | tags: {', '.join(item['tags'][:4])}" if item["tags"] else ""
        return f"[{track_idx}] {item['artist_name']} - {item['track_name']}{g_part}{t_part}"

    def full_details(self, track_idx: int) -> Dict[str, Any]:
        item = self.by_id.get(int(track_idx))
        if not item:
            return {"track_idx": int(track_idx), "found": False}
        length_min = round(item["length_ms"] / 60000.0, 2) if item["length_ms"] else None
        return {
            "track_idx": item["track_idx"],
            "artist": item["artist_name"],
            "track": item["track_name"],
            "genres": item["genres"][:8],
            "tags": item["tags"][:10],
            "country": item["artist_country"],
            "length_min": length_min,
            "train_listeners": item["train_listeners"],
        }


def _validate_ranked_list(
    raw_list: Any,
    pool: Sequence[int],
    fallback_order: Sequence[int],
    top_k: int,
) -> Tuple[List[int], Optional[str]]:
    """Validate that LLM returned unique track_idx values belonging to pool; pad remaining from fallback."""
    if not isinstance(raw_list, list) or len(raw_list) == 0:
        return list(fallback_order[:top_k]), "invalid_json_list"

    pool_set = {int(x) for x in pool}
    valid: List[int] = []
    seen = set()
    invalid_count = 0

    for x in raw_list:
        try:
            tid = int(x)
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if tid in pool_set and tid not in seen:
            valid.append(tid)
            seen.add(tid)
        else:
            invalid_count += 1

    if len(valid) < min(5, len(pool)):
        return list(fallback_order[:top_k]), f"too_few_valid_ids({len(valid)})"

    # Pad up to top_k using fallback order (never duplicates)
    for tid in fallback_order:
        if len(valid) >= top_k:
            break
        if int(tid) not in seen:
            valid.append(int(tid))
            seen.add(int(tid))
    return valid[:top_k], None


# ------------------------------------------------------------------
# 1. LLM Feature Extraction for Catalog + MetadataWithLLMFeaturesReranker
# ------------------------------------------------------------------

def extract_catalog_llm_features(
    track_ids: Sequence[int],
    catalog_index: CatalogIndex,
    client: OpenAICompatibleClient,
    output_path: Optional[Path] = None,
    batch_size: int = 15,
    model: Optional[str] = None,
    max_workers: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extract structured musical tags (genres, mood, vocal, instruments, era) in parallel resumable batches."""
    existing_df = pd.DataFrame()
    done_ids = set()
    if output_path is not None and output_path.exists():
        existing_df = pd.read_parquet(output_path)
        done_ids = set(existing_df["track_idx"].astype(int).tolist())

    todo_ids = [int(t) for t in dict.fromkeys(track_ids) if int(t) not in done_ids]
    batches = [todo_ids[i : i + batch_size] for i in range(0, len(todo_ids), batch_size)]
    new_rows: List[Dict[str, Any]] = []
    stats = {
        "total_requested": len(set(track_ids)),
        "already_cached": len(done_ids & set(int(t) for t in track_ids)),
        "batches_run": 0,
        "llm_calls": 0,
        "errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "total_latency_ms": 0.0,
    }

    system_msg = (
        "You are a music metadata annotator. For each given track, extract concise lowercase English tags "
        "covering genre, mood, vocal style, instruments, and era based on the artist, track title, and existing tags. "
        "Keep reasoning minimal and respond strictly as a JSON object with key 'items': a list of objects "
        "{'track_idx': int, 'llm_tags': [str, ...]} with 5 to 8 short tags per track."
    )

    def _process_batch(batch: List[int]) -> Tuple[Any, List[Dict[str, Any]]]:
        lines = [catalog_index.compact_card(tid) for tid in batch]
        user_msg = "Annotate these tracks:\n" + "\n".join(lines)
        res = client.chat(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            model=model,
            max_tokens=2800,
            json_mode=True,
        )
        rows: List[Dict[str, Any]] = []
        if res.status == "ok":
            parsed = extract_json_object(res.content)
            items = (parsed or {}).get("items")
            if isinstance(items, list):
                batch_set = set(batch)
                for obj in items:
                    if not isinstance(obj, dict) or "track_idx" not in obj:
                        continue
                    try:
                        tid = int(obj["track_idx"])
                    except (TypeError, ValueError):
                        continue
                    if tid not in batch_set:
                        continue
                    raw_tags = obj.get("llm_tags") or []
                    clean_tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()][:10]
                    rows.append({"track_idx": tid, "llm_tags": clean_tags})
        return res, rows

    if batches:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_process_batch, b) for b in batches]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                res, rows = fut.result()
                stats["batches_run"] += 1
                stats["llm_calls"] += 1
                stats["prompt_tokens"] += res.prompt_tokens
                stats["completion_tokens"] += res.completion_tokens
                stats["cost_usd"] += res.cost_usd
                stats["total_latency_ms"] += res.latency_ms
                if res.status != "ok" or not rows:
                    stats["errors"] += 1
                else:
                    new_rows.extend(rows)

                if output_path is not None and new_rows and (idx % 5 == 0 or idx == len(batches)):
                    combined = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
                    combined = combined.drop_duplicates(subset=["track_idx"], keep="last")
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    combined.to_parquet(output_path, index=False, compression="zstd")

    if new_rows:
        result_df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
        result_df = result_df.drop_duplicates(subset=["track_idx"], keep="last")
    else:
        result_df = existing_df if not existing_df.empty else pd.DataFrame(columns=["track_idx", "llm_tags"])

    if output_path is not None and not result_df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_parquet(output_path, index=False, compression="zstd")

    return result_df, stats


class MetadataWithLLMFeaturesReranker(MetadataReranker):
    """Same TF-IDF cosine reranker as MetadataReranker, enriched with precomputed LLM tags."""

    def fit_with_llm_features(
        self,
        catalog_df: pd.DataFrame,
        llm_features_df: Optional[pd.DataFrame],
    ) -> "MetadataWithLLMFeaturesReranker":
        enriched = catalog_df.copy()
        if llm_features_df is not None and not llm_features_df.empty:
            llm_map = dict(zip(llm_features_df["track_idx"].astype(int), llm_features_df["llm_tags"]))
            merged_tags = []
            for row in enriched.itertuples(index=False):
                base_tags = [str(t) for t in (row.tags if row.tags is not None else [])]
                raw_extra = llm_map.get(int(row.track_idx))
                extra = [str(t) for t in raw_extra] if raw_extra is not None else []
                merged_tags.append(base_tags + extra)
            enriched["tags"] = merged_tags
        return super().fit(enriched)


# ------------------------------------------------------------------
# 2. Direct LLM Reranker
# ------------------------------------------------------------------

class DirectLLMReranker:
    """Single-call LLM reranker over a shared candidate pool with strict validation and CF fallback."""

    SYSTEM_PROMPT = (
        "You are a music recommendation reranker. Given a user's recent listening history (ordered oldest to newest) "
        "and a list of candidate tracks (each identified by [track_idx]), rank the top candidates most likely to be "
        "played next by this user. Keep reasoning brief and return strictly a JSON object: "
        '{"ranked_track_ids": [int, ...], "reason": "short summary"}. '
        "Only use track_idx values present in the candidate list, with no duplicates."
    )

    def __init__(self, catalog_index: CatalogIndex, client: OpenAICompatibleClient) -> None:
        self.catalog_index = catalog_index
        self.client = client

    def rerank(
        self,
        recent_tracks: Sequence[int],
        candidate_pool: Sequence[int],
        fallback_order: Sequence[int],
        top_k: int = 10,
        model: Optional[str] = None,
    ) -> RerankResult:
        t0 = time.perf_counter()
        hist_lines = [self.catalog_index.compact_card(tid) for tid in recent_tracks]
        cand_lines = [self.catalog_index.compact_card(tid) for tid in candidate_pool]

        user_prompt = (
            f"User recent history ({len(hist_lines)} tracks, oldest -> newest):\n"
            + "\n".join(hist_lines)
            + f"\n\nCandidate pool ({len(cand_lines)} tracks, rank top {top_k}):\n"
            + "\n".join(cand_lines)
            + f"\n\nReturn JSON with top {top_k} track_idx values in ranked_track_ids."
        )

        with mlflow_span(
            "direct_llm_rerank",
            span_type="LLM",
            inputs={"n_recent": len(recent_tracks), "pool_size": len(candidate_pool), "top_k": top_k},
            attributes={"model": model or self.client.config.model},
        ) as span:
            res = self.client.chat(
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                max_tokens=3000,
                json_mode=True,
            )
            if span is not None:
                span.set_outputs({"status": res.status, "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens})

        total_ms = (time.perf_counter() - t0) * 1000.0
        if res.status != "ok":
            return RerankResult(
                ranked_tracks=list(fallback_order[:top_k]),
                used_fallback=True,
                fallback_reason=res.status,
                latency_ms=total_ms,
                llm_latency_ms=res.latency_ms,
                tool_latency_ms=0.0,
                llm_calls=1,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cost_usd=res.cost_usd,
                model=res.model,
                trace=[{"step": 1, "action": "direct_rerank", "status": res.status, "error": res.error}],
            )

        parsed = extract_json_object(res.content)
        raw_ids = (parsed or {}).get("ranked_track_ids")
        ranked, err = _validate_ranked_list(raw_ids, candidate_pool, fallback_order, top_k=top_k)

        return RerankResult(
            ranked_tracks=ranked,
            used_fallback=err is not None,
            fallback_reason=err,
            latency_ms=total_ms,
            llm_latency_ms=res.latency_ms,
            tool_latency_ms=0.0,
            llm_calls=1,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_usd=res.cost_usd,
            model=res.model,
            trace=[{
                "step": 1,
                "action": "direct_rerank",
                "status": "fallback" if err else "ok",
                "reason": (parsed or {}).get("reason", ""),
            }],
        )


# ------------------------------------------------------------------
# 3. Tool-Using Agent LLM Reranker (up to 3 LLM calls)
# ------------------------------------------------------------------

class AgentLLMReranker:
    """Multi-step agent over the shared candidate pool using deterministic pre-split catalog tools."""

    SYSTEM_PROMPT = (
        "You are a music recommendation agent with access to tools over the user's history and candidate pool. "
        "You have a strict budget of at most 3 total steps (including your final answer). "
        "Available tools:\n"
        "1) get_profile_stats: {} -> returns top genres, tags, artists, and countries in the user's history.\n"
        "2) filter_pool: {\"keyword\": str} -> filters candidate pool tracks matching a genre/tag/artist keyword.\n"
        "3) get_track_details: {\"track_ids\": [int, ...]} -> returns full metadata (all genres, tags, country, length, popularity) for up to 10 candidate tracks.\n"
        "4) check_artist_diversity: {\"track_ids\": [int, ...]} -> checks unique artist ratio and repeated artists in a draft top-10 list.\n\n"
        "At each step respond strictly as JSON in one of two formats:\n"
        "- Call a tool: {\"action\": \"tool\", \"tool\": \"<name>\", \"args\": {...}, \"thought\": \"short reason\"}\n"
        "- Finish: {\"action\": \"final\", \"ranked_track_ids\": [int, ...], \"thought\": \"short summary\"}\n"
        "Only output track_idx values from the candidate pool, without duplicates."
    )

    def __init__(
        self,
        catalog_index: CatalogIndex,
        client: OpenAICompatibleClient,
        max_steps: int = 3,
    ) -> None:
        self.catalog_index = catalog_index
        self.client = client
        self.max_steps = max_steps

    def _run_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        recent_tracks: Sequence[int],
        candidate_pool: Sequence[int],
    ) -> Dict[str, Any]:
        pool_set = {int(x) for x in candidate_pool}

        if tool_name == "get_profile_stats":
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
                "top_artists": artists.most_common(8),
                "top_genres": genres.most_common(10),
                "top_tags": tags.most_common(10),
                "top_countries": countries.most_common(5),
            }

        if tool_name == "filter_pool":
            kw = str(args.get("keyword", "")).strip().lower()
            matches = []
            for tid in candidate_pool:
                item = self.catalog_index.by_id.get(int(tid))
                if not item:
                    continue
                haystack = " ".join(
                    [item["artist_name"], item["track_name"]] + item["genres"] + item["tags"]
                ).lower()
                if not kw or kw in haystack:
                    matches.append(self.catalog_index.compact_card(tid))
            return {"keyword": kw, "match_count": len(matches), "matches": matches[:15]}

        if tool_name == "get_track_details":
            req_ids = args.get("track_ids") or []
            details = []
            for x in req_ids[:10]:
                try:
                    tid = int(x)
                except (TypeError, ValueError):
                    continue
                if tid in pool_set:
                    details.append(self.catalog_index.full_details(tid))
            return {"details": details}

        if tool_name == "check_artist_diversity":
            req_ids = args.get("track_ids") or []
            artist_counts = Counter()
            valid_cnt = 0
            for x in req_ids[:10]:
                try:
                    tid = int(x)
                except (TypeError, ValueError):
                    continue
                if tid in pool_set and tid in self.catalog_index.by_id:
                    artist_counts[self.catalog_index.by_id[tid]["artist_name"]] += 1
                    valid_cnt += 1
            unique_artists = len(artist_counts)
            repeated = {a: c for a, c in artist_counts.items() if c > 1}
            return {
                "checked": valid_cnt,
                "unique_artists": unique_artists,
                "diversity_ratio": round(unique_artists / max(valid_cnt, 1), 3),
                "repeated_artists": repeated,
            }

        return {"error": f"Unknown tool: {tool_name}"}

    def rerank(
        self,
        recent_tracks: Sequence[int],
        candidate_pool: Sequence[int],
        fallback_order: Sequence[int],
        top_k: int = 10,
        model: Optional[str] = None,
    ) -> RerankResult:
        t0 = time.perf_counter()
        hist_lines = [f"[{tid}] {self.catalog_index.by_id[tid]['artist_name']} - {self.catalog_index.by_id[tid]['track_name']}" for tid in recent_tracks if tid in self.catalog_index.by_id]
        cand_lines = [f"[{tid}] {self.catalog_index.by_id[tid]['artist_name']} - {self.catalog_index.by_id[tid]['track_name']}" for tid in candidate_pool if tid in self.catalog_index.by_id]

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User recent tracks ({len(hist_lines)}, oldest -> newest):\n"
                    + "\n".join(hist_lines)
                    + f"\n\nCandidate pool ({len(cand_lines)} tracks, select and rank top {top_k}):\n"
                    + "\n".join(cand_lines)
                    + "\n\nUse tools if helpful, then output your final JSON ranking."
                ),
            },
        ]

        llm_calls = 0
        llm_latency_ms = 0.0
        tool_latency_ms = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0
        used_model = model or self.client.config.model
        trace: List[Dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            # On final step remind the model it must return final JSON
            if step == self.max_steps:
                messages.append({
                    "role": "user",
                    "content": f"This is your final step ({step}/{self.max_steps}). Return action='final' with top {top_k} ranked_track_ids now.",
                })

            res = self.client.chat(messages=messages, model=model, max_tokens=2500, json_mode=True)
            llm_calls += 1
            llm_latency_ms += res.latency_ms
            prompt_tokens += res.prompt_tokens
            completion_tokens += res.completion_tokens
            cost_usd += res.cost_usd
            used_model = res.model

            if res.status != "ok":
                trace.append({"step": step, "action": "error", "status": res.status, "error": res.error})
                return RerankResult(
                    ranked_tracks=list(fallback_order[:top_k]),
                    used_fallback=True,
                    fallback_reason=res.status,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    llm_latency_ms=llm_latency_ms,
                    tool_latency_ms=tool_latency_ms,
                    llm_calls=llm_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    model=used_model,
                    trace=trace,
                )

            parsed = extract_json_object(res.content)
            if not parsed:
                trace.append({"step": step, "action": "invalid_json"})
                return RerankResult(
                    ranked_tracks=list(fallback_order[:top_k]),
                    used_fallback=True,
                    fallback_reason="invalid_json",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    llm_latency_ms=llm_latency_ms,
                    tool_latency_ms=tool_latency_ms,
                    llm_calls=llm_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    model=used_model,
                    trace=trace,
                )

            action = parsed.get("action")
            thought = str(parsed.get("thought", ""))

            if action == "final" or "ranked_track_ids" in parsed:
                ranked, err = _validate_ranked_list(
                    parsed.get("ranked_track_ids"), candidate_pool, fallback_order, top_k=top_k
                )
                trace.append({
                    "step": step,
                    "action": "final",
                    "status": "fallback" if err else "ok",
                    "thought": thought,
                })
                return RerankResult(
                    ranked_tracks=ranked,
                    used_fallback=err is not None,
                    fallback_reason=err,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    llm_latency_ms=llm_latency_ms,
                    tool_latency_ms=tool_latency_ms,
                    llm_calls=llm_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                    model=used_model,
                    trace=trace,
                )

            if action == "tool" and step < self.max_steps:
                tool_name = str(parsed.get("tool", ""))
                tool_args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
                t_tool = time.perf_counter()
                tool_output = self._run_tool(tool_name, tool_args, recent_tracks, candidate_pool)
                t_tool_ms = (time.perf_counter() - t_tool) * 1000.0
                tool_latency_ms += t_tool_ms

                trace.append({
                    "step": step,
                    "action": "tool",
                    "tool": tool_name,
                    "thought": thought,
                    "tool_latency_ms": round(t_tool_ms, 2),
                })
                messages.append({"role": "assistant", "content": res.content})
                messages.append({
                    "role": "user",
                    "content": f"Tool '{tool_name}' result:\n{json.dumps(tool_output, ensure_ascii=False)}",
                })
                continue

        # Budget exhausted without valid final answer -> fallback to CF order
        trace.append({"step": self.max_steps, "action": "budget_exhausted"})
        return RerankResult(
            ranked_tracks=list(fallback_order[:top_k]),
            used_fallback=True,
            fallback_reason="budget_exhausted",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            llm_latency_ms=llm_latency_ms,
            tool_latency_ms=tool_latency_ms,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            model=used_model,
            trace=trace,
            budget_exhausted=True,
        )


def run_parallel_with_checkpoints(
    rows_df: pd.DataFrame,
    worker_fn: Callable[[Any], Dict[str, Any]],
    checkpoint_path: Path,
    max_workers: int = 5,
    checkpoint_every: int = 10,
) -> pd.DataFrame:
    """Execute worker_fn over rows_df in parallel threads with resumable parquet checkpoints."""
    checkpoint_path = Path(checkpoint_path)
    existing_df = pd.DataFrame()
    done_uids = set()
    if checkpoint_path.exists():
        existing_df = pd.read_parquet(checkpoint_path)
        if not existing_df.empty and "user_id" in existing_df.columns:
            done_uids = set(existing_df["user_id"].tolist())

    todo_rows = [r for r in rows_df.itertuples(index=False) if r.user_id not in done_uids]
    new_records: List[Dict[str, Any]] = []

    if todo_rows:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(worker_fn, row) for row in todo_rows]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                new_records.append(fut.result())
                if idx % checkpoint_every == 0 or idx == len(todo_rows):
                    combined = pd.concat([existing_df, pd.DataFrame(new_records)], ignore_index=True)
                    combined = combined.drop_duplicates(subset=["user_id"], keep="last")
                    combined.to_parquet(checkpoint_path, index=False, compression="zstd")

    if new_records:
        combined = pd.concat([existing_df, pd.DataFrame(new_records)], ignore_index=True)
        combined = combined.drop_duplicates(subset=["user_id"], keep="last")
        combined.to_parquet(checkpoint_path, index=False, compression="zstd")
    else:
        combined = existing_df

    target_uids = set(rows_df["user_id"].tolist())
    if not combined.empty and "user_id" in combined.columns:
        return combined[combined["user_id"].isin(target_uids)].reset_index(drop=True)
    return combined
