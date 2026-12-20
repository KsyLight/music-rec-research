import hmac
import json
import os
import re
import ssl
import threading
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv


load_dotenv()


@dataclass
class LLMConfig:
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://foundation-models.api.cloud.ru/v1").rstrip("/"))
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen2.5-72B-Instruct"))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))
    timeout_sec: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SEC", "30.0")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1")))
    max_rpm: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RPM", "60")))
    max_budget_usd: float = field(default_factory=lambda: float(os.getenv("LLM_MAX_BUDGET_USD", "5.0")))
    price_in_per_1m: float = field(default_factory=lambda: float(os.getenv("LLM_PRICE_IN_PER_1M", "0.15")))
    price_out_per_1m: float = field(default_factory=lambda: float(os.getenv("LLM_PRICE_OUT_PER_1M", "0.60")))
    extra_folder_id: str = field(default_factory=lambda: os.getenv("LLM_EXTRA_FOLDER_ID", ""))
    extra_headers: Dict[str, str] = field(default_factory=dict)
    tls_verify: bool = field(default_factory=lambda: os.getenv("LLM_TLS_VERIFY", "true").lower() != "false")
    proxy: Optional[str] = field(default=None, repr=False)

    @cached_property
    def http_verify(self):
        # Corporate proxy certificates are trusted via the OS certificate store.
        return ssl.create_default_context() if self.proxy and self.tls_verify else self.tls_verify

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


@dataclass
class LLMCallResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    model: str
    error: Optional[str] = None
    status: str = "ok"  # ok | timeout | rate_limit | budget_exceeded | http_error | unconfigured


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract a JSON object from LLM response text (handles markdown code fences)."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


class OpenAICompatibleClient:
    """Lightweight OpenAI-compatible Chat Completions client (Yandex AI Studio, Cloud.ru, OpenAI, Ollama)."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self._lock = threading.Lock()
        self._call_timestamps: List[float] = []
        self.spent_usd: float = 0.0

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.config.price_in_per_1m
            + completion_tokens * self.config.price_out_per_1m
        ) / 1_000_000.0

    def _check_limits(self) -> Optional[str]:
        if not self.config.is_configured:
            return "unconfigured"
        with self._lock:
            if self.config.max_budget_usd > 0 and self.spent_usd >= self.config.max_budget_usd:
                return "budget_exceeded"
            now = time.monotonic()
            self._call_timestamps = [t for t in self._call_timestamps if now - t < 60.0]
            if self.config.max_rpm > 0 and len(self._call_timestamps) >= self.config.max_rpm:
                return "rate_limit"
            self._call_timestamps.append(now)
        return None

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        json_mode: bool = True,
    ) -> LLMCallResult:
        used_model = model or self.config.model
        used_temp = self.config.temperature if temperature is None else temperature

        limit_err = self._check_limits()
        if limit_err is not None:
            return LLMCallResult(
                content="",
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=0.0,
                cost_usd=0.0,
                model=used_model,
                error=f"LLM blocked: {limit_err}",
                status=limit_err,
            )

        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if self.config.extra_folder_id:
            headers["x-folder-id"] = self.config.extra_folder_id
            headers["OpenAI-Project"] = self.config.extra_folder_id
        if self.config.extra_headers:
            headers.update(self.config.extra_headers)

        payload: Dict[str, Any] = {
            "model": used_model,
            "messages": messages,
            "temperature": used_temp,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error = None
        last_status = "http_error"
        t0 = time.perf_counter()

        for attempt in range(self.config.max_retries + 1):
            try:
                with httpx.Client(
                    timeout=self.config.timeout_sec, verify=self.config.http_verify, proxy=self.config.proxy
                ) as client:
                    resp = client.post(url, headers=headers, json=payload)

                # Some OpenAI-compatible providers reject response_format=json_object: retry once without it
                if resp.status_code == 400 and json_mode and "response_format" in payload:
                    payload.pop("response_format", None)
                    continue

                if resp.status_code == 429:
                    last_status = "rate_limit"
                    last_error = f"HTTP 429: {resp.text[:200]}"
                    if attempt < self.config.max_retries:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break

                resp.raise_for_status()
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0

                choices = data.get("choices") or []
                content = ""
                if choices:
                    content = (choices[0].get("message") or {}).get("content") or ""

                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                cost = self._estimate_cost(prompt_tokens, completion_tokens)
                with self._lock:
                    self.spent_usd += cost

                return LLMCallResult(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    cost_usd=cost,
                    model=used_model,
                    error=None,
                    status="ok",
                )
            except httpx.TimeoutException as exc:
                last_status = "timeout"
                last_error = f"Timeout: {exc}"
            except Exception as exc:
                last_status = "http_error"
                last_error = str(exc)[:300]
                if attempt < self.config.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMCallResult(
            content="",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            cost_usd=0.0,
            model=used_model,
            error=last_error,
            status=last_status,
        )


def verify_admin_password(password: Optional[str]) -> bool:
    """Constant-time check of the admin password against ADMIN_PASSWORD from .env."""
    expected = os.getenv("ADMIN_PASSWORD", "").strip()
    if not expected or not password:
        return False
    return hmac.compare_digest(password.strip(), expected)


def load_admin_providers(base_cfg: Optional[LLMConfig] = None) -> Dict[str, Dict[str, Any]]:
    """Load named server-side LLM provider profiles from environment (never exposed to unauthenticated clients)."""
    ref = base_cfg or LLMConfig()
    providers: Dict[str, Dict[str, Any]] = {}

    def _register(
        pid: str,
        label: str,
        base_url: str,
        api_key: str,
        model: str,
        extra_folder_id: str = "",
        extra_headers: Optional[Dict[str, str]] = None,
        tls_verify: bool = True,
        proxy: Optional[str] = None,
    ) -> None:
        if not (base_url and api_key and model):
            return
        cfg = LLMConfig(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model=model,
            temperature=ref.temperature,
            timeout_sec=ref.timeout_sec,
            max_retries=ref.max_retries,
            max_rpm=ref.max_rpm,
            max_budget_usd=ref.max_budget_usd,
            price_in_per_1m=ref.price_in_per_1m,
            price_out_per_1m=ref.price_out_per_1m,
            extra_folder_id=extra_folder_id,
            extra_headers=dict(extra_headers or {}),
            tls_verify=tls_verify,
            proxy=proxy,
        )
        providers[pid] = {
            "id": pid,
            "label": label,
            "model": model,
            "base_url": cfg.base_url,
            "config": cfg,
        }

    # 1. Polza AI (DeepSeek)
    _register(
        pid="polza_deepseek",
        label="Polza AI",
        base_url=os.getenv("POLZA_BASE_URL", "https://polza.ai/api/v1"),
        api_key=os.getenv("POLZA_API_KEY", ""),
        model=os.getenv("POLZA_MODEL", "deepseek/deepseek-v4.1-flash-1214"),
    )

    # 2. Custom OpenAI-compatible gateway
    custom_source = os.getenv("CUSTOM_LLM_SOURCE_HEADER", "").strip()
    custom_headers = {"X-Source": custom_source} if custom_source else {}
    _register(
        pid="custom_openai",
        label="Внешний OpenAI-шлюз",
        base_url=os.getenv("CUSTOM_LLM_BASE_URL", ""),
        api_key=os.getenv("CUSTOM_LLM_API_KEY", ""),
        model=os.getenv("CUSTOM_LLM_MODEL", "qwen3.8"),
        proxy=os.getenv("CUSTOM_LLM_PROXY", "").strip() or None,
        extra_headers=custom_headers,
        tls_verify=os.getenv("CUSTOM_LLM_TLS_VERIFY", "true").lower() != "false",
    )

    # 3. Yandex Cloud AI Studio
    _register(
        pid="yandex_deepseek",
        label="Yandex Cloud AI Studio",
        base_url=os.getenv("YANDEX_BASE_URL", "https://ai.api.cloud.yandex.net/v1"),
        api_key=os.getenv("YANDEX_API_KEY", ""),
        model=os.getenv("YANDEX_MODEL", ""),
        extra_folder_id=os.getenv("YANDEX_FOLDER_ID", ""),
    )

    # 4. Optional extra providers via JSON list in ADMIN_EXTRA_PROVIDERS_JSON
    raw_extra = os.getenv("ADMIN_EXTRA_PROVIDERS_JSON", "").strip()
    if raw_extra:
        try:
            items = json.loads(raw_extra)
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict) or not item.get("id"):
                        continue
                    _register(
                        pid=str(item["id"]),
                        label=str(item.get("label") or item["id"]),
                        base_url=str(item.get("base_url", "")),
                        api_key=str(item.get("api_key", "")),
                        model=str(item.get("model", "")),
                        extra_folder_id=str(item.get("extra_folder_id", "")),
                        extra_headers=item.get("extra_headers") if isinstance(item.get("extra_headers"), dict) else None,
                        tls_verify=bool(item.get("tls_verify", True)),
                    )
        except json.JSONDecodeError:
            pass

    return providers
