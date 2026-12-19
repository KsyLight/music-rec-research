import argparse
import concurrent.futures
import json
import time
from typing import Dict, List

import httpx
import numpy as np


def run_single(base_url: str, user_id: str, method: str, top_k: int) -> Dict:
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                f"{base_url.rstrip('/')}/api/recommend",
                json={"method": method, "user_id": user_id, "top_k": top_k},
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return {"ok": False, "status_code": resp.status_code, "wall_ms": wall_ms}
            data = resp.json()
            return {
                "ok": True,
                "used_fallback": data.get("used_fallback", False),
                "wall_ms": wall_ms,
                "server_ms": data.get("latency_ms", wall_ms),
                "llm_calls": data.get("llm_calls", 0),
                "prompt_tokens": data.get("prompt_tokens", 0),
                "completion_tokens": data.get("completion_tokens", 0),
                "cost_usd": data.get("cost_usd", 0.0),
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "wall_ms": (time.perf_counter() - t0) * 1000.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled load test against FastAPI recommendation service")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--methods", nargs="+", default=["popularity", "cf_ease", "metadata_tfidf"])
    parser.add_argument("--n-profiles", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    profiles_resp = httpx.get(f"{args.base_url.rstrip('/')}/api/profiles?limit={args.n_profiles}", timeout=15.0)
    profiles_resp.raise_for_status()
    user_ids = [p["user_id"] for p in profiles_resp.json()["profiles"]][: args.n_profiles]

    summary: List[Dict] = []
    for method in args.methods:
        t_start = time.perf_counter()
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(run_single, args.base_url, uid, method, args.top_k) for uid in user_ids]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())
        elapsed = time.perf_counter() - t_start

        ok_res = [r for r in results if r.get("ok")]
        walls = [r["wall_ms"] for r in ok_res]
        row = {
            "method": method,
            "requests": len(results),
            "ok": len(ok_res),
            "fallbacks": sum(1 for r in ok_res if r.get("used_fallback")),
            "rps": round(len(results) / max(elapsed, 1e-6), 2),
            "p50_ms": round(float(np.percentile(walls, 50)), 2) if walls else None,
            "p95_ms": round(float(np.percentile(walls, 95)), 2) if walls else None,
            "total_tokens": sum(r.get("prompt_tokens", 0) + r.get("completion_tokens", 0) for r in ok_res),
            "total_cost_usd": round(sum(r.get("cost_usd", 0.0) for r in ok_res), 6),
        }
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
