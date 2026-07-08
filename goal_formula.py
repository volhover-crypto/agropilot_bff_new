#!/usr/bin/env python3
"""
AgroPILOT — Формула «цель отстаёт от плана» v1.
ТЗ §3.1, §6.6 п.1: настраиваемая формула отставания цели.

Модель:
- Каждая цель имеет metric: { name, unit, target, current, formula }
- Цель имеет period_start, period_end, period (quarter/year)
- Прогресс = current / target * 100%
- Время прошло = (now - period_start) / (period_end - period_start) * 100%
- Отставание = time_elapsed - progress (в процентных пунктах)

Пороги (настраиваемые):
- behind_threshold: отставание > N пп → status = "behind"
- at_risk_threshold: отставание > M пп → signal = "stalling"
- По умолчанию: behind=20пп, at_risk=10пп
"""

import logging
import uuid
from datetime import datetime, timezone, date
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("agropilot-goals")


class GoalStatus(Enum):
    ACTIVE = "active"
    ACHIEVED = "achieved"
    BEHIND = "behind"
    PAUSED = "paused"


class SignalType(Enum):
    GOOD = "good"
    STALLING = "stalling"
    PLANNED = "planned"


@dataclass
class GoalThresholds:
    """Настраиваемые пороги отставания (ТЗ §6.6 п.1)."""
    behind_pp: float = 20.0       # отставание > 20пп → behind
    at_risk_pp: float = 10.0      # отставание > 10пп → stalling
    ahead_pp: float = 10.0        # опережение > 10пп → good (ускорение)


@dataclass
class GoalMetric:
    """Метрика цели из JSONB."""
    name: str
    unit: str = ""
    target: float = 0.0
    current: float = 0.0
    formula: str = "linear"       # linear, deals_count, revenue, etc.


@dataclass
class GoalAnalysis:
    """Результат анализа цели."""
    goal_id: str
    title: str
    status: GoalStatus
    signal: SignalType
    progress_pct: float           # текущий прогресс (0-100+)
    time_elapsed_pct: float       # прошедшее время (0-100)
    gap_pp: float                 # разница progress - time (пп)
    is_behind: bool
    is_at_risk: bool
    is_ahead: bool
    recommendation: str
    thresholds: GoalThresholds
    analyzed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ─── Formula Engine ───────────────────────────────────────────────


class GoalFormulaEngine:
    """
    Вычисляет отставание целей по настраиваемой формуле.
    """

    def __init__(self, thresholds: GoalThresholds | None = None):
        self.thresholds = thresholds or GoalThresholds()

    def analyze(
        self,
        goal_id: str,
        title: str,
        metric: dict,
        period_start: date,
        period_end: date,
        current_status: str = "active",
    ) -> GoalAnalysis:
        """Analyze a single goal for behind-plan status."""

        gm = GoalMetric(
            name=metric.get("name", "unknown"),
            unit=metric.get("unit", ""),
            target=float(metric.get("target", 0)),
            current=float(metric.get("current", 0)),
            formula=metric.get("formula", "linear"),
        )

        # 1. Progress
        progress = self._calc_progress(gm)

        # 2. Time elapsed
        time_pct = self._calc_time_elapsed(period_start, period_end)

        # 3. Gap
        gap = progress - time_pct

        # 4. Determine status & signal
        status, signal, recommendation = self._classify(
            gap, progress, time_pct, current_status, gm
        )

        return GoalAnalysis(
            goal_id=goal_id,
            title=title,
            status=status,
            signal=signal,
            progress_pct=round(progress, 1),
            time_elapsed_pct=round(time_pct, 1),
            gap_pp=round(gap, 1),
            is_behind=gap < -self.thresholds.behind_pp,
            is_at_risk=(-self.thresholds.behind_pp <= gap < -self.thresholds.at_risk_pp),
            is_ahead=gap > self.thresholds.ahead_pp,
            recommendation=recommendation,
            thresholds=self.thresholds,
        )

    def _calc_progress(self, metric: GoalMetric) -> float:
        """Calculate progress percentage based on metric formula."""
        if metric.target <= 0:
            return 0.0

        if metric.formula == "linear":
            return (metric.current / metric.target) * 100.0

        # Default: linear
        return (metric.current / metric.target) * 100.0

    def _calc_time_elapsed(self, start: date, end: date) -> float:
        """Calculate what percentage of the period has passed."""
        today = date.today()
        total_days = (end - start).days
        if total_days <= 0:
            return 100.0
        elapsed = (today - start).days
        return max(0.0, min(100.0, (elapsed / total_days) * 100.0))

    def _classify(
        self, gap: float, progress: float, time_pct: float,
        current_status: str, metric: GoalMetric,
    ) -> tuple[GoalStatus, SignalType, str]:
        """Classify goal status based on gap."""

        # Already achieved
        if progress >= 100.0:
            return GoalStatus.ACHIEVED, SignalType.GOOD, "Цель достигнута 🎉"

        # Paused
        if current_status == "paused":
            return GoalStatus.PAUSED, SignalType.PLANNED, "Цель на паузе"

        # Behind plan
        if gap < -self.thresholds.behind_pp:
            behind_by = abs(gap)
            needed_daily = self._calc_needed_daily(metric, time_pct)
            rec = (
                f"⚠️ Отстаём на {behind_by:.0f}пп. "
                f"Прогресс {progress:.0f}% при времени {time_pct:.0f}%. "
                f"Нужно {needed_daily:.1f} {metric.unit}/день чтобы успеть."
            )
            return GoalStatus.BEHIND, SignalType.STALLING, rec

        # At risk
        if gap < -self.thresholds.at_risk_pp:
            rec = (
                f"⚡ На грани: отставание {abs(gap):.0f}пп. "
                f"Прогресс {progress:.0f}% при времени {time_pct:.0f}%. "
                f"Рекомендуем ускорить выполнение."
            )
            return GoalStatus.ACTIVE, SignalType.STALLING, rec

        # Ahead of plan
        if gap > self.thresholds.ahead_pp:
            rec = (
                f"🚀 Опережаем план на {gap:.0f}пп! "
                f"Прогресс {progress:.0f}% при времени {time_pct:.0f}%."
            )
            return GoalStatus.ACTIVE, SignalType.GOOD, rec

        # On track
        rec = (
            f"✅ В графике: прогресс {progress:.0f}% "
            f"при времени {time_pct:.0f}%."
        )
        return GoalStatus.ACTIVE, SignalType.GOOD, rec

    def _calc_needed_daily(self, metric: GoalMetric, time_pct: float) -> float:
        """Calculate required daily rate to hit target on time."""
        remaining = metric.target - metric.current
        if remaining <= 0:
            return 0.0
        # Estimate remaining days based on time elapsed
        if time_pct <= 0:
            return remaining  # all remaining needed today
        total_estimated_days = 100.0 / time_pct * (100.0 - time_pct)
        if total_estimated_days <= 0:
            return remaining
        return remaining / total_estimated_days

    def analyze_batch(self, goals: list[dict]) -> list[GoalAnalysis]:
        """Analyze multiple goals."""
        results = []
        for g in goals:
            try:
                analysis = self.analyze(
                    goal_id=str(g["id"]),
                    title=g.get("title", ""),
                    metric=g.get("metric", {}),
                    period_start=g.get("period_start", date(2026, 1, 1)),
                    period_end=g.get("period_end", date(2026, 12, 31)),
                    current_status=g.get("status", "active"),
                )
                results.append(analysis)
            except Exception as e:
                log.error("Failed to analyze goal %s: %s", g.get("id"), e)
        return results


# ─── Singleton ────────────────────────────────────────────────────

engine = GoalFormulaEngine()
