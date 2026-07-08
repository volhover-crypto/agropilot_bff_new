#!/usr/bin/env python3
"""
AgroPILOT — Bulk operations engine with full transaction support.
ТЗ §6.5: массовые операции с rollback и построчными причинами.

Режимы:
- all_or_nothing: всё в одной транзакции, одна ошибка = полный rollback
- partial: skip invalid items, commit valid ones (каждая группа в своей tx)

По умолчанию: partial (для UI — понятнее какие строки не прошли).
Для критичных операций можно вызвать _bulk_create_strict().
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

log = logging.getLogger("agropilot-bulk")


@dataclass
class BulkResult:
    """Result of a bulk operation."""
    total: int
    succeeded: int = 0
    failed: int = 0
    errors: list[dict] = field(default_factory=list)
    created_ids: list[str] = field(default_factory=list)
    updated_ids: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "created_ids": self.created_ids,
            "updated_ids": self.updated_ids,
            "deleted_ids": self.deleted_ids,
            "errors": self.errors[:20],
        }


class BulkEngine:
    """Transactional bulk operations."""

    TABLE_COLUMNS = {
        "deals": {"name", "stage", "industry", "need_type", "region", "culture",
                  "area_ha", "finance", "owner_id", "owner_sales", "owner_eng",
                  "signal", "funnel_substage", "lang"},
        "goals": {"title", "description", "status", "signal", "metric",
                  "period_start", "period_end", "industry"},
        "tasks": {"title", "status", "assignee", "goal_id", "due_at", "priority"},
        "packages": {"title", "status", "description"},
        "sources": {"name", "url", "type"},
        "team": {"name", "role", "avatar", "cap", "can_confirm"},
                "clients": {"name", "phone", "email", "company", "region", "industry", "notes"},
        "content": {"title", "body", "status"},
        "artifacts": {"blob_uri", "type", "linked_type", "linked_id"},
    }

    VALID_STAGES = {"lead", "assess", "proposal", "negotiate", "won", "lost",
                      "contract", "design", "build"}
    VALID_SIGNALS = {"good", "stalling", "planned"}
    VALID_STATUSES = {"active", "paused", "done", "archived"}
    # Стадии требующие подтверждения ТЕХДИРЕКТОРА (TASK-001)
    STATUSES_REQUIRE_APPROVAL = {"contract", "design", "build"}

    def __init__(self, pool):
        self.pool = pool

    # ─── PARTIAL mode (skip invalid, commit valid) ─────────────────────

    async def bulk_create(self, table: str, items: list[dict], user_id: str) -> BulkResult:
        """Create multiple rows. Invalid items are skipped, valid ones committed."""
        result = BulkResult(total=len(items))
        if not items:
            return result

        async with self.pool.connection() as conn:
            async with conn.transaction():
                for i, item in enumerate(items):
                    try:
                        errors = self._validate_item(table, item, "create")
                        if errors:
                            result.failed += 1
                            result.errors.append({"index": i, "op": "create", "errors": errors})
                            continue

                        item_id = await self._insert_row(conn, table, item, user_id)
                        result.succeeded += 1
                        result.created_ids.append(item_id)
                    except Exception as e:
                        result.failed += 1
                        result.errors.append({"index": i, "op": "create", "errors": [str(e)[:200]]})

        return result

    async def bulk_update(self, table: str, items: list[dict], user_id: str) -> BulkResult:
        """Update multiple rows. Items without 'id' are skipped."""
        result = BulkResult(total=len(items))
        if not items:
            return result

        async with self.pool.connection() as conn:
            async with conn.transaction():
                for i, item in enumerate(items):
                    try:
                        item_id = item.get("id")
                        if not item_id:
                            result.failed += 1
                            result.errors.append({"index": i, "op": "update", "errors": ["Missing 'id'"]})
                            continue

                        update_data = {k: v for k, v in item.items()
                                       if k not in ("id", "created_by", "created_at")}
                        if not update_data:
                            result.failed += 1
                            result.errors.append({"index": i, "op": "update", "errors": ["No fields"]})
                            continue

                        errors = self._validate_item(table, update_data, "update")
                        if errors:
                            result.failed += 1
                            result.errors.append({"index": i, "op": "update", "errors": errors})
                            continue

                        await self._update_row(conn, table, item_id, update_data)
                        result.succeeded += 1
                        result.updated_ids.append(item_id)
                    except Exception as e:
                        result.failed += 1
                        result.errors.append({"index": i, "op": "update", "errors": [str(e)[:200]]})

        return result

    async def bulk_delete(self, table: str, ids: list[str], user_id: str) -> BulkResult:
        """Soft-delete by setting archived_at."""
        result = BulkResult(total=len(ids))
        if not ids:
            return result

        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                for i, item_id in enumerate(ids):
                    try:
                        async with conn.cursor() as cur:
                            await cur.execute(
                                f"UPDATE agropilot.{table} SET archived_at = %s WHERE id = %s AND archived_at IS NULL",
                                (now, item_id),
                            )
                        result.succeeded += 1
                        result.deleted_ids.append(item_id)
                    except Exception as e:
                        result.failed += 1
                        result.errors.append({"index": i, "op": "delete", "id": item_id, "errors": [str(e)[:200]]})

        return result

    async def bulk_stage(self, deal_ids: list[str], new_stage: str, user_id: str, can_confirm: bool = False) -> BulkResult:
        """Bulk change deal stage."""
        result = BulkResult(total=len(deal_ids))
        if not deal_ids:
            return result

        if new_stage not in self.VALID_STAGES:
            result.failed = len(deal_ids)
            result.errors.append({"index": -1, "op": "bulk_stage",
                                  "errors": [f"Invalid stage: {new_stage}"]})
            return result

        # TASK-001: стадии требующие подтверждения ТЕХДИРЕКТОРА
        requires_approval = new_stage in self.STATUSES_REQUIRE_APPROVAL

        now = datetime.now(timezone.utc)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                for i, deal_id in enumerate(deal_ids):
                    try:
                        async with conn.cursor() as cur:
                            if requires_approval:
                                # Мягкий режим: ставим pending_approval, сохраняем целевую стадию в pending_stage
                                await cur.execute(
                                    "UPDATE agropilot.deals SET pending_stage = %s, "
                                    "approval_requested_at = %s, approval_requested_by = %s, "
                                    "updated_at = %s, last_activity_at = %s "
                                    "WHERE id = %s AND archived_at IS NULL",
                                    (new_stage, now, user_id, now, now, deal_id),
                                )
                            else:
                                # Обычное обновление стадии
                                await cur.execute(
                                    "UPDATE agropilot.deals SET stage = %s, updated_at = %s, "
                                    "last_activity_at = %s WHERE id = %s AND archived_at IS NULL",
                                    (new_stage, now, now, deal_id),
                                )
                        result.succeeded += 1
                        result.updated_ids.append(deal_id)
                    except Exception as e:
                        result.failed += 1
                        result.errors.append({"index": i, "op": "bulk_stage", "id": deal_id,
                                              "errors": [str(e)[:200]]})

        return result

    # ─── ALL-OR-NOTHING mode (full rollback) ───────────────────────────

    async def bulk_create_strict(self, table: str, items: list[dict], user_id: str) -> BulkResult:
        """All-or-nothing: validate ALL first, then insert ALL in one tx. Any fail = full rollback."""
        result = BulkResult(total=len(items))
        if not items:
            return result

        # Phase 1: validate ALL outside transaction
        parsed_items = []
        for i, item in enumerate(items):
            errors = self._validate_item(table, item, "create")
            if errors:
                result.failed += 1
                result.errors.append({"index": i, "op": "create", "errors": errors})
                continue

            item_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            cols = ["id", "created_by", "created_at", "updated_at"] + list(item.keys())
            vals = [item_id, user_id, now, now]
            for v in item.values():
                if isinstance(v, (dict, list)):
                    vals.append(json.dumps(v, ensure_ascii=False))
                else:
                    vals.append(v)

            parsed_items.append({
                "index": i,
                "id": item_id,
                "cols": cols,
                "vals": vals,
                "name": item.get("title", item.get("name", f"row-{i}")),
            })

        if result.failed > 0:
            # All-or-nothing: if ANY validation failed, abort everything
            result.failed = len(items)
            result.succeeded = 0
            result.errors = [{"index": e["index"], "op": "create",
                              "errors": ["Aborted: another item in batch has validation errors"],
                             } for e in result.errors]
            # Fix: only report actual errors, plus mark all successful-valids as aborted
            abort_errors = []
            valid_indices = {p["index"] for p in parsed_items}
            for e in result.errors:
                abort_errors.append(e)
            for p in parsed_items:
                abort_errors.append({"index": p["index"], "op": "create",
                                     "errors": ["Aborted due to other invalid items in batch"]})
            result.errors = abort_errors
            result.created_ids = []
            return result

        # Phase 2: insert ALL in one transaction
        async with self.pool.connection() as conn:
            async with conn.transaction():
                for p in parsed_items:
                    placeholders = ", ".join(["%s"] * len(p["cols"]))
                    col_names = ", ".join(p["cols"])
                    async with conn.cursor() as cur:
                        await cur.execute(
                            f"INSERT INTO agropilot.{table} ({col_names}) VALUES ({placeholders})",
                            p["vals"],
                        )
                    result.succeeded += 1
                    result.created_ids.append(p["id"])

        return result

    # ─── Internal helpers ──────────────────────────────────────────────

    async def _insert_row(self, conn, table: str, item: dict, user_id: str) -> str:
        """Insert a single row, return its ID."""
        item_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        cols = ["id", "created_by", "created_at", "updated_at"] + list(item.keys())
        vals = [item_id, user_id, now, now]
        for v in item.values():
            if isinstance(v, (dict, list)):
                vals.append(json.dumps(v, ensure_ascii=False))
            else:
                vals.append(v)

        placeholders = ", ".join(["%s"] * len(cols))
        col_names = ", ".join(cols)
        async with conn.cursor() as cur:
            await cur.execute(
                f"INSERT INTO agropilot.{table} ({col_names}) VALUES ({placeholders})",
                vals,
            )
        return item_id

    async def _update_row(self, conn, table: str, item_id: str, data: dict) -> None:
        """Update a single row."""
        set_clauses = []
        vals = []
        for c, v in data.items():
            if isinstance(v, (dict, list)):
                vals.append(json.dumps(v, ensure_ascii=False))
            else:
                vals.append(v)
            set_clauses.append(f"{c} = %s")
        vals.append(item_id)

        async with conn.cursor() as cur:
            await cur.execute(
                f"UPDATE agropilot.{table} SET {', '.join(set_clauses)} WHERE id = %s",
                vals,
            )

    def _validate_item(self, table: str, data: dict, operation: str) -> list[str]:
        """Validate item data. Returns list of error strings (empty = valid)."""
        errors = []
        valid_cols = self.TABLE_COLUMNS.get(table, set())

        for key in data:
            if key not in valid_cols and key not in ("id", "created_by", "created_at", "updated_at"):
                errors.append(f"Unknown column: {key}")

        if operation == "create":
            if table == "deals" and not data.get("name"):
                errors.append("deals.name is required")
            if table == "goals" and not data.get("title"):
                errors.append("goals.title is required")
            if table == "tasks" and not data.get("title"):
                errors.append("tasks.title is required")

        if "stage" in data and data["stage"] not in self.VALID_STAGES:
            errors.append(f"Invalid stage: {data['stage']}")
        if "signal" in data and data["signal"] not in self.VALID_SIGNALS:
            errors.append(f"Invalid signal: {data['signal']}")

        return errors
