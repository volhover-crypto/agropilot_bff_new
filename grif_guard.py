#!/usr/bin/env python3
"""
AgroPILOT — GRIF Guardian (Защита приватных данных).
ТЗ §6.6: Grif-поля в audit_log и эмбеддингах.

Правила:
1. audit_log: grif-действия пишутся с privacy='grif', payload = redacted
2. эмбеддинги: grif-контент НЕ индексируется для поиска
3. При детекции grif — запись в audit_log факта доступа
"""

import logging
import hashlib
import json
from datetime import datetime, timezone
from enum import Enum

log = logging.getLogger("agropilot-grif")


class PrivacyLevel(Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    GRIF = "grif"


# Чувствительные поля, которые нельзя писать в audit_log / эмбеддинги
GRIF_FIELDS = {
    "finance", "contract", "bank_details", "inn", "bik",
    "account_number", "salary", "price", "cost", "budget",
    "passport", "snils", "inn_number", "phone_personal",
    "email_personal", "address", "ip",
}

# Ключевые слова для детекции grif в тексте
GRIF_KEYWORDS = {
    "финположение", "финансовое положение", "договор", "контракт",
    "банковские реквизиты", "инн", "бик", "расчётный счёт",
    "зарплата", "оклад", "стоимость", "цена", "бюджет",
    "паспорт", "снилс", "персональные данные",
}

# Поля которые маскируются в audit_log
SENSITIVE_REPORT_FIELDS = {"author", "created_by"}


class GrifGuard:
    """Guard for GRIF data protection in audit_log and embeddings."""

    def __init__(self, pool):
        self.pool = pool

    def classify(self, data: dict, artifact_kind: str | None = None) -> PrivacyLevel:
        """Classify data privacy level."""
        # Check field names
        for field in data:
            if field.lower() in GRIF_FIELDS:
                return PrivacyLevel.GRIF

        # Check text content
        text_repr = _extract_text(data).lower()
        for keyword in GRIF_KEYWORDS:
            if keyword in text_repr:
                return PrivacyLevel.GRIF

        # Check artifact kind
        if isinstance(artifact_kind, str) and artifact_kind in {"contract", "invoice", "financial_report"}:
            return PrivacyLevel.GRIF

        return PrivacyLevel.PUBLIC

    def redact(self, data: dict) -> dict:
        """Redact sensitive fields from data for audit_log."""
        redacted = {}
        for k, v in data.items():
            if k.lower() in GRIF_FIELDS:
                redacted[k] = _mask_value(v)
            elif k.lower() in SENSITIVE_REPORT_FIELDS and isinstance(v, str):
                # Маскируем персональные данные в авторах
                redacted[k] = _mask_personal(v)
            else:
                redacted[k] = v
        return redacted

    async def write_audit(self, entity: str, entity_id: str, action: str,
                          user_id: str, data: dict, privacy: PrivacyLevel) -> None:
        """Write audit entry with grif protection."""
        now = datetime.now(timezone.utc)

        if privacy == PrivacyLevel.GRIF:
            safe_data = self.redact(data)
            summary = f"GRIF {action} on {entity}:{entity_id[:8]}"
        else:
            safe_data = data
            summary = f"{action} on {entity}:{entity_id[:8]}"

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.audit_log
                       (table_name, record_id, action, actor,
                        after_val, privacy, summary, ts)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (entity, entity_id, action, user_id,
                     json.dumps(safe_data, ensure_ascii=False, default=str),
                     privacy.value, summary, now),
                )

    async def log_grif_access(self, entity: str, entity_id: str,
                              user_id: str, reason: str) -> None:
        """Explicit log when someone accesses grif data."""
        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.audit_log
                       (entity, entity_id, action, user_id, summary,
                        payload, privacy, created_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (entity, entity_id, "GRIF_ACCESS", user_id,
                     f"GRIF access: {reason}",
                     json.dumps({"entity": entity, "id": entity_id, "reason": reason}),
                     PrivacyLevel.GRIF.value, now),
                )

    def is_grif_embedding_allowed(self, data: dict) -> bool:
        """Check if this data should be indexed for embeddings."""
        return self.classify(data) != PrivacyLevel.GRIF

    def filter_for_embedding(self, data: dict) -> dict | None:
        """Filter data for embedding. Return None if grif."""
        if self.classify(data) == PrivacyLevel.GRIF:
            return None
        return data


def _extract_text(data: dict) -> str:
    """Extract all text values from a dict."""
    parts = []
    for v in data.values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, (dict, list)):
            parts.append(json.dumps(v, ensure_ascii=False))
    return " ".join(parts)


def _mask_value(value) -> str:
    """Mask a sensitive value."""
    if value is None:
        return "***"
    s = str(value)
    if len(s) <= 4:
        return "***"
    return s[:2] + "*" * (len(s) - 4) + s[-2:]


def _mask_personal(value: str) -> str:
    """Mask personal data (names, emails, phones)."""
    if "@" in value:
        parts = value.split("@")
        return parts[0][:2] + "***@" + parts[-1] if len(parts) == 2 else "***"
    # Phone or name: mask middle
    if len(value) <= 3:
        return "***"
    return value[0] + "*" * (len(value) - 2) + value[-1]
