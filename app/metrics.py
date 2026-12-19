from prometheus_client import Counter, Histogram

# Bounded label vocabularies only (no user_id, track names, or prompt texts)

REC_REQUESTS_TOTAL = Counter(
    "rec_requests_total",
    "Total recommendation requests by method, model, and status",
    ["method", "model", "status"],
)

REC_FALLBACKS_TOTAL = Counter(
    "rec_fallbacks_total",
    "Total fallbacks to CF baseline by method, model, and reason",
    ["method", "model", "reason"],
)

REC_REQUEST_DURATION_SECONDS = Histogram(
    "rec_request_duration_seconds",
    "End-to-end recommendation latency in seconds",
    ["method", "model"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 35.0),
)

REC_STAGE_DURATION_SECONDS = Histogram(
    "rec_stage_duration_seconds",
    "Latency per processing stage (candidate_generation, rerank, llm_call, agent_tool)",
    ["method", "model", "stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 35.0),
)

REC_LLM_CALLS_TOTAL = Counter(
    "rec_llm_calls_total",
    "Total LLM API calls by method, model, and status",
    ["method", "model", "status"],
)

REC_LLM_TOKENS_TOTAL = Counter(
    "rec_llm_tokens_total",
    "Total LLM tokens consumed by method, model, and direction (input/output)",
    ["method", "model", "direction"],
)

REC_LLM_COST_USD_TOTAL = Counter(
    "rec_llm_cost_usd_total",
    "Estimated cumulative LLM API cost in USD",
    ["method", "model"],
)

REC_AGENT_STEPS = Histogram(
    "rec_agent_steps_per_request",
    "Number of LLM steps executed per agent request",
    ["model"],
    buckets=(1, 2, 3, 4, 5),
)

REC_AGENT_TOOL_CALLS_TOTAL = Counter(
    "rec_agent_tool_calls_total",
    "Frequency of agent tool invocations by model and tool name",
    ["model", "tool"],
)

REC_AGENT_BUDGET_EXHAUSTED_TOTAL = Counter(
    "rec_agent_budget_exhausted_total",
    "Agent requests terminated because the step budget was exhausted",
    ["model"],
)

ALLOWED_REASONS = {
    "timeout",
    "rate_limit",
    "budget_exceeded",
    "http_error",
    "unconfigured",
    "invalid_json",
    "invalid_json_list",
    "budget_exhausted",
    "other",
}

ALLOWED_TOOLS = {
    "get_profile_stats",
    "filter_pool",
    "get_track_details",
    "check_artist_diversity",
    "unknown",
}


def sanitize_reason(reason: str) -> str:
    if reason in ALLOWED_REASONS:
        return reason
    if reason.startswith("too_few_valid_ids"):
        return "invalid_json_list"
    return "other"


def sanitize_tool(tool: str) -> str:
    return tool if tool in ALLOWED_TOOLS else "unknown"
