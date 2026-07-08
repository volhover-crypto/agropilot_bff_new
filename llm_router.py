#!/usr/bin/env python3
"""
AgroPILOT LLM Router — privacy-aware model routing.
ТЗ §4.5: гибридная LLM-маршрутизация с грифом приватности.

Правило: grif-поля (finance, договоры) НИКОГДА не уходят во внешние API.
При попытке — возвращается 422 PRIVACY_VIOLATION.
"""

import os
import json
import logging
import time
import uuid
from enum import Enum
from typing import Optional
from dataclasses import dataclass, field

log = logging.getLogger("agropilot-llm-router")


# ─── Privacy classification ───────────────────────────────────────

class PrivacyLevel(Enum):
    PUBLIC = "public"       # открытые данные
    INTERNAL = "internal"   # внутренние, но не чувствительные
    GRIF = "grif"           # приватные: финположение, договоры, персональные


# Grif fields — эти поля НИКОГДА не покидают локальный контур
GRIF_FIELDS = {
    "finance",           # deals.finance
    "contract",          # artifacts с kind=contract
    "contract_text",     # текст договора
    "personal_data",     # персональные данные
    "bank_details",      # банковские реквизиты
}

# Fields that indicate grif content in an artifact
GRIF_ARTIFACT_KINDS = {"contract"}


class TaskType(str, Enum):
    SIMPLE = "simple"           # классификация, извлечение, ingest, мониторинг
    COMPLEX = "complex"         # КП, контент, ресёрч, упаковка
    PRIVATE = "private"         # любая задача с grif-данными


# ─── Router config ────────────────────────────────────────────────

@dataclass
class LLMModel:
    name: str
    provider: str           # "local" | "external"
    endpoint: str           # URL или "local"
    api_key_env: str | None = None
    max_tokens: int = 4096
    cost_per_1k: float = 0.0


# Available models (configured via env)
LOCAL_MODELS = {
    "owl-alpha": LLMModel(
        name="openrouter/owl-alpha",
        provider="local",
        endpoint="http://localhost:18789/api/chat",  # OpenClaw local proxy
        cost_per_1k=0.0,
    ),
    "qwen-vl": LLMModel(
        name="Qwen2-VL-7B",
        provider="local",
        endpoint="local",  # would be local inference endpoint
        cost_per_1k=0.0,
    ),
}

EXTERNAL_MODELS = {
    "gpt-4o": LLMModel(
        name="gpt-4o",
        provider="external",
        endpoint="https://api.openai.com/v1/chat/completions",
        api_key_env="OPENAI_API_KEY",
        cost_per_1k=0.005,
    ),
    "claude-sonnet": LLMModel(
        name="claude-sonnet-4-20250514",
        provider="external",
        endpoint="https://api.anthropic.com/v1/messages",
        api_key_env="ANTHROPIC_API_KEY",
        cost_per_1k=0.003,
    ),
}


# ─── Router ───────────────────────────────────────────────────────


@dataclass
class RouteDecision:
    model: LLMModel
    task_type: TaskType
    privacy_level: PrivacyLevel
    reason: str
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)


class PrivacyViolationError(Exception):
    """Raised when grif data would be sent to external API."""
    def __init__(self, field: str, reason: str):
        self.field = field
        self.reason = reason
        super().__init__(f"PRIVACY_VIOLATION: {field} — {reason}")


class LLMRouter:
    """
    Privacy-aware LLM router.
    Routes tasks to local or external models based on data sensitivity.
    """

    def __init__(self):
        self._call_log: list[dict] = []

    def classify_privacy(self, data: dict, artifact_kind: str | None = None) -> PrivacyLevel:
        """Determine privacy level of input data."""
        # Check for grif fields
        for field in GRIF_FIELDS:
            if field in data and data[field] is not None:
                return PrivacyLevel.GRIF

        # Check artifact kind
        if artifact_kind in GRIF_ARTIFACT_KINDS:
            return PrivacyLevel.GRIF

        # Check for finance-related content indicators
        data_str = json.dumps(data, default=str).lower()
        grif_indicators = ["финположение", "договор", "банковские реквизиты", "инн", "бик"]
        for indicator in grif_indicators:
            if indicator in data_str:
                return PrivacyLevel.GRIF

        return PrivacyLevel.PUBLIC

    def classify_task(self, task_type: str, data: dict) -> tuple[TaskType, PrivacyLevel]:
        """Classify task and determine privacy level."""
        privacy = self.classify_privacy(data)

        if privacy == PrivacyLevel.GRIF:
            return TaskType.PRIVATE, privacy

        if task_type in ("enrich", "ingest", "monitor", "classify", "extract"):
            return TaskType.SIMPLE, privacy

        return TaskType.COMPLEX, privacy

    def route(self, task_type: str, data: dict, artifact_kind: str | None = None,
              preferred_model: str | None = None) -> RouteDecision:
        """
        Route to appropriate LLM model.
        Raises PrivacyViolationError if grif data would go external.
        """
        privacy = self.classify_privacy(data, artifact_kind)
        task_enum, _ = self.classify_task(task_type, data)

        # GRIF data → ALWAYS local
        if privacy == PrivacyLevel.GRIF:
            model = LOCAL_MODELS.get("owl-alpha")
            decision = RouteDecision(
                model=model,
                task_type=TaskType.PRIVATE,
                privacy_level=privacy,
                reason=f"GRIF data detected (field or content). Routed to local model only.",
            )
            self._log_call(decision, task_type, data)
            return decision

        # Simple tasks → local (cheap + private)
        if task_enum == TaskType.SIMPLE:
            model = LOCAL_MODELS.get("owl-alpha")
            decision = RouteDecision(
                model=model,
                task_type=task_enum,
                privacy_level=privacy,
                reason="Simple task → local model (cost-effective, private).",
            )
            self._log_call(decision, task_type, data)
            return decision

        # Complex tasks → external (if available), else local
        if preferred_model and preferred_model in EXTERNAL_MODELS:
            model = EXTERNAL_MODELS[preferred_model]
        elif EXTERNAL_MODELS:
            model = list(EXTERNAL_MODELS.values())[0]
        else:
            model = LOCAL_MODELS["owl-alpha"]

        decision = RouteDecision(
            model=model,
            task_type=task_enum,
            privacy_level=privacy,
            reason=f"Complex task → {model.provider} model ({model.name}).",
        )
        self._log_call(decision, task_type, data)
        return decision

    def validate_no_grif_leak(self, data: dict, target_provider: str) -> None:
        """
        Validate that grif data won't leak to external provider.
        Raises PrivacyViolationError if violation detected.
        """
        if target_provider == "external":
            for field in GRIF_FIELDS:
                if field in data and data[field] is not None:
                    raise PrivacyViolationError(
                        field,
                        f"Cannot send grif field '{field}' to external API"
                    )

    def get_call_log(self) -> list[dict]:
        """Return call log for audit."""
        return self._call_log.copy()

    def get_external_calls_with_grif(self) -> list[dict]:
        """Return any calls where grif data went external (should be empty)."""
        return [
            c for c in self._call_log
            if c["privacy_level"] == "grif" and c["model_provider"] == "external"
        ]

    def _log_call(self, decision: RouteDecision, task_type: str, data: dict):
        entry = {
            "request_id": decision.request_id,
            "timestamp": decision.timestamp,
            "task_type": task_type,
            "model_name": decision.model.name,
            "model_provider": decision.model.provider,
            "privacy_level": decision.privacy_level.value,
            "reason": decision.reason,
            "data_keys": list(data.keys()),
        }
        self._call_log.append(entry)
        log.info(
            "LLM route: task=%s model=%s provider=%s privacy=%s reason=%s",
            task_type, decision.model.name, decision.model.provider,
            decision.privacy_level.value, decision.reason,
        )


# ─── Singleton ────────────────────────────────────────────────────

router = LLMRouter()
