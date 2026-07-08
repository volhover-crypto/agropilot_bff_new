#!/usr/bin/env python3
"""
AgroPILOT — Pre-calculated digest cache.
ТЗ §6.2: дайджест вычисляется заранее (cron), хранится в digest_cache.

Запуск: python3 precalc_digest.py [day|week|month|quarter]
Хранится: agropilot.digest_cache (JSONB)
"""

import sys
import json
import logging
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("agropilot-precalc")

DSN = "host=localhost dbname=agropilot port=5432 user=gbrain password=secure_password_123"


def ensure_table(conn):
    """Создать таблицу digest_cache если нет."""
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS agropilot.digest_cache (
                scope VARCHAR(20) PRIMARY KEY,
                data JSONB NOT NULL,
                computed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                valid_until TIMESTAMPTZ NOT NULL DEFAULT now() + interval '25 hours'
            );
        """)
        conn.commit()


def compute_digest(conn, scope: str) -> dict:
    """Вычислить дайджест для scope."""
    cur = conn.cursor(row_factory=dict_row)

    # Stale deals
    cur.execute("""
        SELECT id, name, stage, last_activity_at, signal
        FROM agropilot.deals
        WHERE archived_at IS NULL
          AND last_activity_at < now() - interval '7 days'
        ORDER BY last_activity_at ASC LIMIT 10
    """)
    stale_deals = [dict(r) for r in cur.fetchall()]

    # Overdue tasks
    cur.execute("""
        SELECT id, title, assignee, due_at, status
        FROM agropilot.tasks
        WHERE archived_at IS NULL
          AND status NOT IN ('done')
          AND due_at < now()
        ORDER BY due_at ASC LIMIT 10
    """)
    overdue_tasks = [dict(r) for r in cur.fetchall()]

    # Active goals with formula
    cur.execute("""
        SELECT id, title, status, signal, metric, period_start, period_end
        FROM agropilot.goals
        WHERE archived_at IS NULL
        ORDER BY created_at DESC LIMIT 10
    """)
    goals_raw = [dict(r) for r in cur.fetchall()]

    # Simple goal analysis (inline, no dependency on goal_formula)
    goals = []
    behind_goals = []
    today = datetime.now(timezone.utc).date()

    for g in goals_raw:
        metric = g.get("metric", {}) or {}
        target = float(metric.get("target", 0) or 0)
        current = float(metric.get("current", 0) or 0)
        progress = (current / target * 100) if target > 0 else 0

        ps = g.get("period_start")
        pe = g.get("period_end")
        if ps and pe:
            total_days = (pe - ps).days
            elapsed_days = (today - ps).days if hasattr(ps, "days") else 0
            time_pct = max(0, min(100, (elapsed_days / total_days) * 100)) if total_days > 0 else 100
        else:
            time_pct = 0

        gap = progress - time_pct
        is_behind = gap < -20

        goal_entry = {
            "id": g["id"],
            "title": g["title"],
            "status": g["status"],
            "progress_pct": round(progress, 1),
            "time_elapsed_pct": round(time_pct, 1),
            "gap_pp": round(gap, 1),
        }
        goals.append(goal_entry)
        if is_behind:
            behind_goals.append(goal_entry)

    # Build red_flags
    red_flags = [
        *[{"type": "stale_deal", "deal_id": d["id"], "name": d["name"]} for d in stale_deals],
        *[{"type": "overdue_task", "task_id": t["id"], "title": t["title"]} for t in overdue_tasks],
        *[{"type": "goal_behind", "goal_id": g["id"], "title": g["title"], "gap_pp": g["gap_pp"]} for g in behind_goals],
    ]

    # Team stats
    cur.execute("SELECT count(*) as n FROM agropilot.team")
    team_count = cur.fetchone()["n"]

    cur.execute("SELECT count(*) as n FROM agropilot.deals WHERE archived_at IS NULL")
    active_deals = cur.fetchone()["n"]

    cur.execute("SELECT count(*) as n FROM agropilot.tasks WHERE archived_at IS NULL AND status != 'done'")
    active_tasks = cur.fetchone()["n"]

    return {
        "scope": scope,
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "signals": {
            "stale_deals": len(stale_deals),
            "overdue_tasks": len(overdue_tasks),
            "active_goals": len(goals),
            "behind_goals": len(behind_goals),
            "active_deals": active_deals,
            "active_tasks": active_tasks,
            "team_count": team_count,
        },
        "red_flags": red_flags,
        "goals": goals[:3],
        "summary": _generate_summary(len(stale_deals), len(overdue_tasks), len(behind_goals), active_deals, active_tasks),
    }


def _generate_summary(stale: int, overdue: int, behind: int, deals: int, tasks: int) -> str:
    """Краткая текстовая сводка."""
    parts = []
    if behind:
        parts.append(f"⚠️ {behind} целей отстают от плана")
    if overdue:
        parts.append(f"⏰ {overdue} задач просрочены")
    if stale:
        parts.append(f"💤 {stale} сделок без активности >7д")
    if not parts:
        parts.append("✅ Всё в графике")

    parts.append(f"📊 Активно: {deals} сделок, {tasks} задач")
    return " | ".join(parts)


def store_digest(conn, scope: str, data: dict):
    """Сохранить дайджест в кэш."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO agropilot.digest_cache (scope, data, computed_at, valid_until)
               VALUES (%s, %s, now(), now() + interval '25 hours')
               ON CONFLICT (scope)
               DO UPDATE SET data = EXCLUDED.data,
                             computed_at = now(),
                             valid_until = now() + interval '25 hours'""",
            (scope, json.dumps(data, ensure_ascii=False, default=str)),
        )
        conn.commit()


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "day"

    log.info("Pre-computing digest: scope=%s", scope)

    with psycopg.connect(DSN) as conn:
        ensure_table(conn)
        data = compute_digest(conn, scope)
        store_digest(conn, scope, data)

    log.info("Done: %s", data["summary"])
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
