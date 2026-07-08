#!/usr/bin/env python3
"""
AgroPILOT — LLM Client.
Вызов LLM через OpenRouter API из BFF.
Поддерживает:
- Автовыбор модели по тарифу (платные/бесплатные)
- Fallback на другую модель при ошибке
- Логирование вызовов
- Rate limiting awareness

По ТЗ §4.5: простые задачи (классификация, извлечение) → owl-alpha (бесплатная)
              сложные (КП, контент) → платная если нужна высокая качество
              grif-данные → НЕ ДОЛЖНЫ уходить сюда (блокируется до вызова)
"""

import os
import json
import logging
import time
import uuid
import asyncio
from typing import Optional
from dataclasses import dataclass, field

import httpx

log = logging.getLogger("agropilot-llm-client")

OPENROUTER_API_KEY = os.environ.get(
    "OPENROUTER_API_KEY",
    open("/root/.openclaw/secrets/openrouter_api_key").read().strip()
    if os.path.exists("/root/.openclaw/secrets/openrouter_api_key") else None,
)
OPENROUTER_BASE = "https://openrouter.ai/api/v1"

# Модели по тарифам (бесплатные в приоритете)
FREE_MODELS = [
    "openrouter/owl-alpha",           # 1M ctx, бесплатная
    "nvidia/nemotron-3-super-120b-a12b:free",  # 1M ctx
    "qwen/qwen3-coder:free",           # 1M ctx
]

PAID_MODELS = [
    "openrouter/owl-alpha",           # fallback — всё равно бесплатная
]


@dataclass
class LLMResponse:
    content: str
    model: str
    tokens_prompt: int
    tokens_completion: int
    latency_ms: float
    request_id: str


class LLMClient:
    """HTTP client for OpenRouter LLM calls."""

    def __init__(self, api_key: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or OPENROUTER_API_KEY
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._call_count = 0
        self._error_count = 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=OPENROUTER_BASE,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://mdked.hlab.kz",
                    "X-Title": "AgroPILOT",
                },
                timeout=self.timeout,
            )
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        task_type: str = "simple",
    ) -> LLMResponse:
        """
        Call LLM chat completion.
        Auto-selects model based on task_type if not specified.
        """
        if not model:
            model = self._select_model(task_type)

        request_id = str(uuid.uuid4())[:8]
        start = time.monotonic()

        client = await self._get_client()
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        log.info("[%s] LLM call: model=%s tokens=%d task=%s",
                 request_id, model, max_tokens, task_type)

        try:
            resp = await client.post("/chat/completions", json=payload)
            latency = (time.monotonic() - start) * 1000

            if resp.status_code == 429:
                # Rate limited — try fallback
                log.warning("[%s] Rate limited on %s, trying fallback", request_id, model)
                fallback = self._fallback_model(model)
                if fallback != model:
                    return await self.chat(messages, fallback, max_tokens, temperature, task_type)
                raise Exception("Rate limited, no fallback available")

            if resp.status_code != 200:
                body = resp.text[:500]
                log.error("[%s] LLM error %d: %s", request_id, resp.status_code, body)
                # Try fallback on 5xx
                if resp.status_code >= 500:
                    fallback = self._fallback_model(model)
                    if fallback != model:
                        return await self.chat(messages, fallback, max_tokens, temperature, task_type)
                raise Exception(f"LLM error {resp.status_code}: {body}")

            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            usage = data.get("usage", {})

            self._call_count += 1

            result = LLMResponse(
                content=content,
                model=model,
                tokens_prompt=usage.get("prompt_tokens", 0),
                tokens_completion=usage.get("completion_tokens", 0),
                latency_ms=latency,
                request_id=request_id,
            )

            log.info("[%s] LLM ok: model=%s prompt=%d comp=%d %.0fms",
                     request_id, model, result.tokens_prompt,
                     result.tokens_completion, latency)

            return result

        except httpx.TimeoutException:
            latency = (time.monotonic() - start) * 1000
            self._error_count += 1
            log.error("[%s] LLM timeout after %.0fms", request_id, latency)
            raise

        except Exception as e:
            self._error_count += 1
            log.error("[%s] LLM exception: %s", request_id, e)
            raise

    def _select_model(self, task_type: str) -> str:
        """Select model based on task type."""
        if task_type in ("classify", "extract", "ingest", "enrich", "score"):
            return FREE_MODELS[0]  # owl-alpha
        elif task_type in ("generate", "draft", "content", "kp", "contract"):
            return FREE_MODELS[0]  # owl-alpha (free, good enough)
        return FREE_MODELS[0]

    def _fallback_model(self, current: str) -> str:
        """Get next model in rotation."""
        all_models = FREE_MODELS + PAID_MODELS
        for i, m in enumerate(all_models):
            if m == current and i + 1 < len(all_models):
                return all_models[i + 1]
        return current  # no fallback

    def stats(self) -> dict:
        return {
            "calls": self._call_count,
            "errors": self._error_count,
            "error_rate": self._error_count / max(self._call_count, 1),
        }


# ─── Singleton ────────────────────────────────────────────────────

llm = LLMClient()
