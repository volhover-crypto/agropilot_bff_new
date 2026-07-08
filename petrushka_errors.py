#!/usr/bin/env python3
"""
AgroPILOT — Регламент ошибок ПЕТРУШКИ (оркестратор).
ТЗ §6.7 п.3: таймаут/fallback/авто-понижение до HINT.

Правила:
1. Таймаут LLM-вызова → ретрай (до 2 раз) → fallback на эвристику
2. При ошибке гриф действия понижается до HINT (не выполняем автономно)
3. Пользователь видит понятное сообщение, не пустой ответ
4. Инциденты логируются в feedback-loop
"""

import time
import asyncio
import logging
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Callable, Any

log = logging.getLogger("agropilot-petrushka")


class ErrorSeverity(Enum):
    TRANSIENT = "transient"     # временная ошибка (сеть, таймаут)
    MODEL = "model"             # ошибка модели (невалидный ответ)
    SYSTEM = "system"           # системная ошибка (память, БД)
    PRIVACY = "privacy"         # нарушение приватности


class FallbackLevel(Enum):
    NONE = "none"               # нет fallback
    RETRY = "retry"             # повторная попытка
    HEURISTIC = "heuristic"     # встроенная эвристика
    DEGRADED = "degraded"       # деградированный ответ
    REFUSE = "refuse"           # отказ с объяснением


@dataclass
class OrchestratorError:
    """Structured error from orchestrator."""
    error_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    severity: ErrorSeverity = ErrorSeverity.SYSTEM
    code: str = "UNKNOWN"
    message: str = ""
    original_grade: str = "AUTO"       # гриф до ошибки
    downgraded_grade: str = "HINT"     # гриф после ошибки
    fallback_used: FallbackLevel = FallbackLevel.NONE
    retry_count: int = 0
    timestamp: float = field(default_factory=time.time)
    context: dict = field(default_factory=dict)
    user_message: str = ""


@dataclass
class OrchestratorResponse:
    """Response from orchestrator with error handling metadata."""
    success: bool
    data: Any = None
    error: Optional[OrchestratorError] = None
    fallback_level: FallbackLevel = FallbackLevel.NONE
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    duration_ms: float = 0.0


# ─── Error Handler ─────────────────────────────────────────────────


class PetrushkaErrorHandler:
    """
    Handles LLM/orchestrator errors per §6.7 п.3:
    - Timeout → retry (up to 2 times) → heuristic fallback
    - On error: downgrade grade to HINT, don't execute autonomously
    - User-friendly error messages
    - Log incidents for feedback-loop
    """

    MAX_RETRIES = 2
    RETRY_DELAY_SEC = 1.0
    LLM_TIMEOUT_SEC = 30.0

    # User-friendly messages by error type
    USER_MESSAGES = {
        ErrorSeverity.TRANSIENT:
            "⏱ Сервис временно недоступен. Попробую ещё раз…",
        ErrorSeverity.MODEL:
            "🤖 Модель вернула невалидный ответ. Переключаюсь на запасной вариант.",
        ErrorSeverity.SYSTEM:
            "⚠️ Внутренняя ошибка. Действие приостановлено — требуется проверка.",
        ErrorSeverity.PRIVACY:
            "🔒 Обнаружена попытка отправить приватные данные во внешний API. Заблокировано.",
    }

    HEURISTIC_MESSAGES = {
        "digest": "📊 Дайджест недоступен. Последние данные: {summary}",
        "context": "🧠 Контекст временно недоступен. Попробуйте позже.",
        "suggestion": "💡 Рекомендации временно недоступны. Проверьте задачи вручную.",
        "enrich": "📋 Обогащение недоступно. Данные без изменений.",
        "score": "📊 Скоринг недоступен. Используйте предыдущую оценку.",
        "generate_kp": "📄 Генерация КП недоступна. Используйте шаблон из библиотеки.",
        "default": "🤖 ПЕТРУШКА временно недоступна. Действия приостановлены.",
    }

    def __init__(self):
        self._incident_log: list[OrchestratorError] = []

    async def execute_with_fallback(
        self,
        func: Callable,
        task_name: str,
        original_grade: str = "AUTO",
        context: dict | None = None,
        **kwargs,
    ) -> OrchestratorResponse:
        # NOTE: func must be async. For sync functions, wrap with asyncio.to_thread.
        """
        Execute an LLM function with retry + fallback logic.
        
        Flow:
        1. Try original call
        2. On transient error → retry (up to MAX_RETRIES)
        3. On persistent error → heuristic fallback
        4. On system error → refuse with explanation
        5. Always downgrade grade to HINT on error
        """
        start = time.time()
        ctx = context or {}
        last_error = None

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                result = await func(**kwargs)
                duration = (time.time() - start) * 1000
                return OrchestratorResponse(
                    success=True,
                    data=result,
                    fallback_level=FallbackLevel.RETRY if attempt > 0 else FallbackLevel.NONE,
                    duration_ms=duration,
                )
            except TimeoutError as e:
                last_error = self._make_error(
                    ErrorSeverity.TRANSIENT, "TIMEOUT",
                    str(e), original_grade, ctx, attempt
                )
                log.warning("Petrushka timeout (attempt %d/%d): %s", attempt + 1, self.MAX_RETRIES + 1, task_name)
                if attempt < self.MAX_RETRIES:
                    await asyncio.sleep(0.1)

            except ConnectionError as e:
                last_error = self._make_error(
                    ErrorSeverity.TRANSIENT, "CONNECTION_ERROR",
                    str(e), original_grade, ctx, attempt
                )
                log.warning("Petrushka connection error (attempt %d/%d): %s", attempt + 1, self.MAX_RETRIES + 1, task_name)
                if attempt < self.MAX_RETRIES:
                    await asyncio.sleep(0.1)

            except ValueError as e:
                last_error = self._make_error(
                    ErrorSeverity.MODEL, "INVALID_RESPONSE",
                    str(e), original_grade, ctx, attempt
                )
                log.error("Petrushka model error: %s — %s", task_name, e)
                break  # no retry for model errors

            except PermissionError as e:
                last_error = self._make_error(
                    ErrorSeverity.PRIVACY, "PRIVACY_VIOLATION",
                    str(e), original_grade, ctx, attempt
                )
                log.error("Petrushka privacy violation: %s — %s", task_name, e)
                break  # no retry for privacy

            except Exception as e:
                last_error = self._make_error(
                    ErrorSeverity.SYSTEM, "INTERNAL_ERROR",
                    str(e), original_grade, ctx, attempt
                )
                log.error("Petrushka system error: %s — %s", task_name, e, exc_info=True)
                break  # no retry for system errors

        # All retries exhausted → fallback
        self._incident_log.append(last_error)
        fallback_result = self._get_fallback(task_name, ctx)
        duration = (time.time() - start) * 1000

        return OrchestratorResponse(
            success=False,
            data=fallback_result,
            error=last_error,
            fallback_level=fallback_result.get("_fallback_level", FallbackLevel.HEURISTIC),
            duration_ms=duration,
        )

    def _make_error(self, severity: ErrorSeverity, code: str, message: str,
                    original_grade: str, context: dict, retry_count: int) -> OrchestratorError:
        return OrchestratorError(
            severity=severity,
            code=code,
            message=message,
            original_grade=original_grade,
            downgraded_grade="HINT",  # always downgrade on error
            fallback_used=FallbackLevel.RETRY if retry_count > 0 else FallbackLevel.NONE,
            retry_count=retry_count,
            context=context,
            user_message=self.USER_MESSAGES.get(severity, "Произошла ошибка."),
        )

    def _get_fallback(self, task_name: str, context: dict) -> dict:
        """Generate fallback response based on task type."""
        # Determine fallback type from task name
        for key, template in self.HEURISTIC_MESSAGES.items():
            if key in task_name.lower():
                summary = context.get("summary", "нет данных")
                return {
                    "_fallback": True,
                    "_fallback_level": FallbackLevel.HEURISTIC,
                    "_message": template.format(summary=summary),
                    "recommendations": [],
                    "red_flags": [],
                    "signals": {},
                }

        return {
            "_fallback": True,
            "_fallback_level": FallbackLevel.DEGRADED,
            "_message": self.HEURISTIC_MESSAGES["default"],
            "recommendations": [],
            "red_flags": [],
            "signals": {},
        }

    def get_incidents(self, severity: ErrorSeverity | None = None) -> list[OrchestratorError]:
        """Get incident log, optionally filtered by severity."""
        if severity is None:
            return self._incident_log.copy()
        return [e for e in self._incident_log if e.severity == severity]

    def get_stats(self) -> dict:
        """Get error statistics for monitoring."""
        total = len(self._incident_log)
        by_severity = {}
        for e in self._incident_log:
            sev = e.severity.value
            by_severity[sev] = by_severity.get(sev, 0) + 1

        downgraded = len([e for e in self._incident_log if e.downgraded_grade == "HINT"])

        return {
            "total_incidents": total,
            "by_severity": by_severity,
            "grades_downgraded_to_hint": downgraded,
            "recent": [
                {
                    "error_id": e.error_id,
                    "severity": e.severity.value,
                    "code": e.code,
                    "message": e.message[:100],
                    "timestamp": e.timestamp,
                }
                for e in self._incident_log[-10:]
            ],
        }


# ─── Singleton ────────────────────────────────────────────────────

error_handler = PetrushkaErrorHandler()
