#!/usr/bin/env python3
"""
AgroPILOT — AI Engine (§4.1 Уровень 1: встроенные AI-функции).
Реализует конкретные AI-функции для объектов:
- Сделка: обогащение, скоринг, follow-up, генерация КП/договора, ingest отчётов
- Упаковка: кейс → лендинг
- Контент: тренды, черновики, репёрпосинг
- Любой объект: ресёрч, контекстный чат

Каждая функция:
1. Загружает данные объекта из PostgreSQL
2. Классифицирует privacy level (GrifGuard)
3. Маршрутизирует через LLM Router
4. Вызывает LLM (llm_client)
5. Сохраняет результат в БД (audit_log + целевое поле)
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from llm_client import llm, LLMClient
from grif_guard import GrifGuard, PrivacyLevel, GRIF_FIELDS

log = logging.getLogger("agropilot-ai-engine")


class AIEngine:
    """AI functions for AgroPILOT objects."""

    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool
        self.grif = GrifGuard(pool)

    # ────────────────────────────────────────────────────────────
    # Сделка: обогащение (enrich)
    # ────────────────────────────────────────────────────────────

    async def deal_enrich(self, deal_id: str, user_id: str = "system") -> dict:
        """
        Обогащение карточки сделки.
        Берёт текущие данные → генерирует через LLM:
        - Описание сделки (description)
        - Контекст отрасли (industry_context)
        - Потенциал (potential)
        - Рекомендации по развитию (next_steps)

        Сохраняет в deals.score как enrichment.
        """
        # 1. Загружаем сделку
        deal = await self._get_deal(deal_id)
        if not deal:
            return {"error": "deal_not_found", "deal_id": deal_id}

        # 2. Проверяем гриф (finance поле)
        privacy = self.grif.classify(deal)
        if privacy == PrivacyLevel.GRIF:
            # Обогащение без finance — убираем чувствительные поля
            deal_safe = {k: v for k, v in deal.items()
                        if k not in GRIF_FIELDS}
        else:
            deal_safe = deal

        # 3. Формируем промпт
        messages = [
            {"role": "system", "content": ENRICH_SYSTEM_PROMPT},
            {"role": "user", "content": f"Данные сделки:\n{json.dumps(deal_safe, ensure_ascii=False, default=str)}"}
        ]

        # 4. Вызываем LLM
        resp = await llm.chat(
            messages=messages,
            task_type="enrich",
            max_tokens=1024,
            temperature=0.4,
        )

        # 5. Парсим ответ
        enrichment = self._parse_structured_response(resp.content, [
            "description", "industry_context", "potential", "next_steps"
        ])

        meta = {
            "model": resp.model,
            "tokens": resp.tokens_completion,
            "latency_ms": round(resp.latency_ms, 1),
            "request_id": resp.request_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # 6. Сохраняем в deals.score (enrichment без _meta, meta отдельно)
        await self._save_enrichment(deal_id, enrichment, user_id, meta)

        # 7. Аудит
        await self.grif.write_audit(
            "deals", deal_id, "ai_enrich", user_id,
            {"enrichment_keys": list(enrichment.keys())},
            PrivacyLevel.INTERNAL if privacy != PrivacyLevel.GRIF else PrivacyLevel.GRIF,
        )

        return {"ok": True, "enrichment": enrichment}

    # ────────────────────────────────────────────────────────────
    # Сделка: скоринг (score)
    # ────────────────────────────────────────────────────────────

    async def deal_score(self, deal_id: str, user_id: str = "system") -> dict:
        """
        Скоринг сделки: LLM оценивает по критериям.
        Возвращает скор-карту: budget_fit, need_clarity, decision_speed, competition, total.
        """
        deal = await self._get_deal(deal_id)
        if not deal:
            return {"error": "deal_not_found", "deal_id": deal_id}

        # Безопасные данные (без finance)
        deal_safe = {k: v for k, v in deal.items()
                    if k not in GRIF_FIELDS}

        messages = [
            {"role": "system", "content": SCORE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Данные сделки:\n{json.dumps(deal_safe, ensure_ascii=False, default=str)}"}
        ]

        resp = await llm.chat(
            messages=messages,
            task_type="score",
            max_tokens=512,
            temperature=0.2,
        )

        score_data = self._parse_structured_response(resp.content, [
            "budget_fit", "need_clarity", "decision_speed", "competition", "total"
        ])

        score_data["_meta"] = {
            "model": resp.model,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # Сохраняем в deals.score
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """UPDATE agropilot.deals
                       SET score = COALESCE(score, '{}'::jsonb) || %s::jsonb,
                           updated_at = now()
                       WHERE id = %s""",
                    (json.dumps(score_data, ensure_ascii=False), deal_id),
                )

        await self.grif.write_audit(
            "deals", deal_id, "ai_score", user_id,
            {"score": score_data.get("total", "n/a")},
            PrivacyLevel.INTERNAL,
        )

        return {"ok": True, "score": score_data}

    # ────────────────────────────────────────────────────────────
    # Сделка: follow-up
    # ────────────────────────────────────────────────────────────

    async def deal_followup(self, deal_id: str, user_id: str = "system") -> dict:
        """
        Рекомендация следующего шага по сделке.
        Учитывает стадию, последнюю активность, историю.
        """
        deal = await self._get_deal(deal_id)
        if not deal:
            return {"error": "deal_not_found", "deal_id": deal_id}

        # Загружаем последние задачи и отчёты
        recent_tasks = await self._get_recent_tasks(deal_id, limit=5)
        recent_reports = await self._get_recent_reports(deal_id, limit=3)

        deal_safe = {k: v for k, v in deal.items()
                    if k not in GRIF_FIELDS}

        context = {
            "deal": deal_safe,
            "recent_tasks": recent_tasks,
            "recent_reports": recent_reports,
        }

        messages = [
            {"role": "system", "content": FOLLOWUP_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)}
        ]

        resp = await llm.chat(
            messages=messages,
            task_type="enrich",
            max_tokens=512,
            temperature=0.5,
        )

        result = {
            "recommendation": resp.content.strip(),
            "_meta": {
                "model": resp.model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        }

        await self.grif.write_audit(
            "deals", deal_id, "ai_followup", user_id,
            {"recommendation_preview": resp.content[:100]},
            PrivacyLevel.INTERNAL,
        )

        return {"ok": True, "followup": result}

    # ────────────────────────────────────────────────────────────
    # Сделка: генерация КП (generate-kp)
    # ────────────────────────────────────────────────────────────

    async def deal_generate_kp(self, deal_id: str, user_id: str = "system",
                                package_id: str | None = None) -> dict:
        """
        Генерацию КП по данным сделки.
        1. Загружает сделку (без grif-полей).
        2. Если есть привязанная package — использует её данные.
        3. LLM формирует структурированное КП.
        4. Сохраняет КП как Artifact(kinds=kp) + PRODUCED к сделке.
        """
        deal = await self._get_deal(deal_id)
        if not deal:
            return {"error": "deal_not_found", "deal_id": deal_id}

        deal_safe = {k: v for k, v in deal.items() if k not in GRIF_FIELDS}

        # Грузим привязанный пакет (если указан или ищем по сделке)
        package_data = None
        if package_id:
            package_data = await self._get_package(package_id)
        else:
            package_data = await self._find_package_for_deal(deal_id)

        # Грузим задачи и отчёты по сделке
        recent_tasks = await self._get_recent_tasks(deal_id, limit=5)
        recent_reports = await self._get_recent_reports(deal_id, limit=3)

        context = {
            "deal": deal_safe,
            "package": package_data,
            "recent_tasks": recent_tasks,
            "recent_reports": recent_reports,
        }

        messages = [
            {"role": "system", "content": KP_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)}
        ]

        resp = await llm.chat(
            messages=messages,
            task_type="generate",
            max_tokens=3072, temperature=0.5,
        )

        kp_text = resp.content.strip()

        # Создаём Artifact(kind=kp) + линкуем к сделке
        artifact_id = await self._save_kp_artifact(deal_id, kp_text, user_id)

        result = {
            "artifact_id": artifact_id,
            "kp_text": kp_text,
            "_meta": {
                "model": resp.model,
                "tokens": resp.tokens_completion,
                "latency_ms": round(resp.latency_ms, 1),
                "request_id": resp.request_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        await self.grif.write_audit(
            "deals", deal_id, "ai_generate_kp", user_id,
            {"artifact_id": artifact_id, "kp_len": len(kp_text)},
            PrivacyLevel.INTERNAL,
        )

        return {"ok": True, "kp": result}

    # ────────────────────────────────────────────────────────────
    # Сделка: генерация договора (generate-contract)
    # ────────────────────────────────────────────────────────────

    async def deal_generate_contract(self, deal_id: str, user_id: str = "system") -> dict:
        """
        Генерация шаблонного договора по данным сделки.
        Договор = grif-данные: НЕ отправляет finance в LLM.
        Сохраняет как Artifact(kind=contract, status=draft).
        """
        deal = await self._get_deal(deal_id)
        if not deal:
            return {"error": "deal_not_found", "deal_id": deal_id}

        # Только не-гриф данные
        deal_safe = {k: v for k, v in deal.items() if k not in GRIF_FIELDS}

        # Загружаем последнее КП по сделке если есть
        kp_artifact = await self._get_latest_kp(deal_id)

        context = {
            "deal": deal_safe,
            "kp_reference": kp_artifact.get("blob_uri") if kp_artifact else None,
        }

        messages = [
            {"role": "system", "content": CONTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)}
        ]

        resp = await llm.chat(
            messages=messages,
            task_type="generate",
            max_tokens=4096,
            temperature=0.3,
        )

        contract_text = resp.content.strip()

        # Сохраняем как Artifact(kind=contract)
        artifact_id = await self._save_contract_artifact(deal_id, contract_text, user_id)

        result = {
            "artifact_id": artifact_id,
            "contract_text": contract_text,
            "_meta": {
                "model": resp.model,
                "tokens": resp.tokens_completion,
                "latency_ms": round(resp.latency_ms, 1),
                "request_id": resp.request_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        await self.grif.write_audit(
            "deals", deal_id, "ai_generate_contract", user_id,
            {"artifact_id": artifact_id, "contract_len": len(contract_text)},
            PrivacyLevel.GRIF,
        )

        return {"ok": True, "contract": result}

    # ────────────────────────────────────────────────────────────
    # INGEST: голос/текст/фото → структурированный отчёт
    # ────────────────────────────────────────────────────────────

    async def report_ingest(self, source_type: str, content: str,
                            linked_type: str, linked_id: str,
                            user_id: str = "system") -> dict:
        """
        INGEST-принцип (§2.3): любой входящий контент → структурированный отчёт.
        source_type: text | voice | photo
        content:    сырой текст (после STT для voice, описание для photo)
        linked_type: deal | task | goal
        linked_id:   id объекта-носителя

        Результат: запись в agropilot.reports + summary + extracted_fields.
        """
        # Гриф-проверка
        raw_data = {"content": content, "linked_type": linked_type}
        privacy = self.grif.classify(raw_data)

        messages = [
            {"role": "system", "content": INGEST_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({
                "source_type": source_type,
                "linked_type": linked_type,
                "linked_id": linked_id,
                "content": content,
            }, ensure_ascii=False, default=str)}
        ]

        resp = await llm.chat(
            messages=messages,
            task_type="ingest",
            max_tokens=1500,
            temperature=0.3,
        )

        # Парсим ответ
        report = self._parse_structured_response(resp.content, [
            "summary", "extracted_fields"
        ])

        # extracted_fields должен быть dict
        if "extracted_fields" in report and isinstance(report["extracted_fields"], str):
            try:
                report["extracted_fields"] = json.loads(report["extracted_fields"])
            except json.JSONDecodeError:
                report["extracted_fields"] = {"raw": report["extracted_fields"]}

        summary = report.pop("summary", resp.content[:300])
        extracted = report.pop("extracted_fields", {})

        # Сохраняем в agropilot.reports
        author = f"agent:ai_engine-{resp.request_id}"
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.reports
                       (source_type, linked_type, linked_id, summary,
                        extracted_fields, author, lang, created_by)
                       VALUES (%s, %s, %s, %s, %s, %s, 'ru', %s)
                       RETURNING id""",
                    (source_type, linked_type, linked_id, summary,
                     json.dumps(extracted, ensure_ascii=False, default=str),
                     author, user_id),
                )
                row = await cur.fetchone()
                report_id = str(row["id"]) if row else None

        # Создаём артефакт-kind=report (текст отчёта)
        report_text = resp.content.strip()
        artifact_id = await self._save_report_artifact(
            linked_type, linked_id, report_text, user_id
        )

        result = {
            "report_id": report_id,
            "artifact_id": artifact_id,
            "summary": summary,
            "extracted_fields": extracted,
            "_meta": {
                "model": resp.model,
                "tokens": resp.tokens_completion,
                "latency_ms": round(resp.latency_ms, 1),
                "request_id": resp.request_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        await self.grif.write_audit(
            "reports", report_id or "unknown", "ai_ingest", user_id,
            {"source_type": source_type, "summary_len": len(summary)},
            PrivacyLevel.GRIF if privacy == PrivacyLevel.GRIF else PrivacyLevel.INTERNAL,
        )

        return {"ok": True, "report": result}

    async def _save_report_artifact(self, linked_type: str, linked_id: str,
                                    report_text: str, user_id: str) -> str:
        """Сохраняет отчёт как Artifact(kind=report)."""
        artifact_id = str(uuid.uuid4())
        blob_uri = f"/var/www/agropilot/artifacts/{linked_type}/{linked_id}/{artifact_id}.md"

        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(report_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri,
                        status, lang)
                       VALUES (%s, %s, 'report', %s, %s, %s, 'draft', 'ru')""",
                    (artifact_id, user_id, linked_type, linked_id, blob_uri),
                )

        return artifact_id

    # ────────────────────────────────────────────────────────────
    # Контекстный чат по любому объекту (object_chat, RAG)
    # ────────────────────────────────────────────────────────────

    async def object_chat(self, entity: str, item_id: str,
                          messages: list[dict], lang: str = "ru") -> dict:
        """
        RAG-чат по объекту: загружает данные объекта + связанные
        артефакты/задачи/отчёты → формирует контекст → LLM отвечает.
        """
        # 1. Загружаем объект по типу
        obj_data = await self._load_entity(entity, item_id)
        if not obj_data:
            return {"reply": f"Объект {entity}:{item_id[:8]}... не найден.", "error": True}

        # 2. Загружаем связанные данные
        linked_data = await self._load_linked_data(entity, item_id)

        # 3. Проверяем гриф
        privacy = self.grif.classify(obj_data)
        if privacy == PrivacyLevel.GRIF:
            obj_data = {k: v for k, v in obj_data.items()
                        if k not in GRIF_FIELDS}

        # 4. Формируем системный промпт с контекстом
        context_str = json.dumps(
            {"entity": entity, "object": obj_data, "linked": linked_data},
            ensure_ascii=False, default=str,
        )
        system_prompt = CHAT_SYSTEM_PROMPT.format(object_context=context_str)

        # 5. Собираем сообщения (первое - system, остальные - из чата)
        full_messages = [{"role": "system", "content": system_prompt}]
        full_messages.extend(messages[-6:])  # последние 6 сообщений

        # 6. Вызываем LLM
        resp = await llm.chat(
            messages=full_messages,
            task_type="simple",
            max_tokens=1024,
            temperature=0.4,
        )

        return {
            "reply": resp.content.strip(),
            "_meta": {
                "model": resp.model,
                "entity": entity,
                "tokens": resp.tokens_completion,
                "latency_ms": round(resp.latency_ms, 1),
                "request_id": resp.request_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

    async def _load_entity(self, entity: str, item_id: str) -> dict | None:
        """Загружает объект по его типу."""
        table_map = {
            "deals": ("agropilot.deals", "id, name, stage, industry, need_type, region, culture, area_ha, signal, score"),
            "goals": ("agropilot.goals", "id, title, status, industry, period"),
            "tasks": ("agropilot.tasks", "id, title, status, priority, due_at, assignee"),
            "packages": ("agropilot.packages", "id, title, type, industry, status"),
            "content": ("agropilot.content", "id, title, status, channel"),
            "reports": ("agropilot.reports", "id, source_type, summary, author, created_at"),
        }
        if entity not in table_map:
            return None
        table_name, columns = table_map[entity]
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"SELECT {columns} FROM {table_name} "
                    "WHERE id = %s AND archived_at IS NULL",
                    (item_id,),
                )
                row = await cur.fetchone()
                return dict(row) if row else None

    async def _load_linked_data(self, entity: str, item_id: str) -> dict:
        """Загружает данные связанные с объектом."""
        # entity приходит во множественном числе (deals), а enum — в единственном (deal)
        entity_singular = entity.rstrip("s")
        linked = {}
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                # Tasks
                await cur.execute(
                    "SELECT id, title, status, priority "
                    "FROM agropilot.tasks "
                    "WHERE parent_type = %s AND parent_id = %s "
                    "AND archived_at IS NULL ORDER BY created_at DESC LIMIT 5",
                    (entity_singular, item_id),
                )
                rows = await cur.fetchall()
                linked["tasks"] = [dict(r) for r in rows]

                # Artifacts
                await cur.execute(
                    "SELECT id, kind, version, status "
                    "FROM agropilot.artifacts "
                    "WHERE linked_type = %s AND linked_id = %s "
                    "AND archived_at IS NULL ORDER BY created_at DESC LIMIT 5",
                    (entity_singular, item_id),
                )
                rows = await cur.fetchall()
                linked["artifacts"] = [dict(r) for r in rows]

                # Reports
                await cur.execute(
                    "SELECT id, source_type, summary, author "
                    "FROM agropilot.reports "
                    "WHERE linked_type = %s AND linked_id = %s "
                    "AND archived_at IS NULL ORDER BY created_at DESC LIMIT 3",
                    (entity_singular, item_id),
                )
                rows = await cur.fetchall()
                linked["reports"] = [dict(r) for r in rows]
        return linked

    async def _get_latest_kp(self, deal_id: str) -> dict | None:
        """Последнее КП по сделке."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT a.id, a.blob_uri
                       FROM agropilot.artifacts a
                       WHERE a.linked_type = 'deal' AND a.linked_id = %s
                         AND a.kind = 'kp' AND a.archived_at IS NULL
                       ORDER BY a.created_at DESC LIMIT 1""",
                    (deal_id,),
                )
                row = await cur.fetchone()
                return dict(row) if row else None

    async def _save_contract_artifact(self, deal_id: str, contract_text: str, user_id: str) -> str:
        """Сохраняет договор как Artifact(kind=contract)."""
        artifact_id = str(uuid.uuid4())
        blob_uri = f"/var/www/agropilot/artifacts/{deal_id}/{artifact_id}.md"

        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(contract_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, 'contract', 'deal', %s, %s, 'draft', 'ru')""",
                    (artifact_id, user_id, deal_id, blob_uri),
                )

        return artifact_id

    async def _get_package(self, package_id: str) -> dict | None:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, title, type, industry, status, current_version
                       FROM agropilot.packages WHERE id = %s AND archived_at IS NULL""",
                    (package_id,),
                )
                row = await cur.fetchone()
                if not row:
                    return None
                pkg = dict(row)
                # Загружаем варианты пакета
                await cur.execute(
                    """SELECT a.id, a.blob_uri, a.version
                       FROM agropilot.package_variants pv
                       JOIN agropilot.artifacts a ON a.id = pv.artifact_id
                       WHERE pv.package_id = %s AND a.archived_at IS NULL
                       ORDER BY a.version DESC LIMIT 10""",
                    (package_id,),
                )
                variants = await cur.fetchall()
                pkg["variants"] = [dict(v) for v in variants]
                return pkg

    async def _find_package_for_deal(self, deal_id: str) -> dict | None:
        """Ищет пакет привязанный к сделке через package_deal."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT p.id, p.title, p.type, p.industry, p.status
                       FROM agropilot.package_deal pd
                       JOIN agropilot.packages p ON p.id = pd.package_id
                       WHERE pd.deal_id = %s AND p.archived_at IS NULL
                       LIMIT 1""",
                    (deal_id,),
                )
                row = await cur.fetchone()
                if row:
                    pkg = dict(row)
                    pkg_id = pkg["id"]
                    await cur.execute(
                        """SELECT a.id, a.blob_uri, a.version
                           FROM agropilot.package_variants pv
                           JOIN agropilot.artifacts a ON a.id = pv.artifact_id
                           WHERE pv.package_id = %s AND a.archived_at IS NULL
                           ORDER BY a.version DESC LIMIT 10""",
                        (pkg_id,),
                    )
                    variants = await cur.fetchall()
                    pkg["variants"] = [dict(v) for v in variants]
                    return pkg
        return None

    async def _save_kp_artifact(self, deal_id: str, kp_text: str, user_id: str) -> str:
        """Сохраняет КП как Artifact(kind=kp)."""
        artifact_id = str(uuid.uuid4())
        blob_uri = f"/var/www/agropilot/artifacts/{deal_id}/{artifact_id}.md"

        # Создаём директорию для файла
        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)

        # Сохраняем файл
        with open(blob_uri, "w") as f:
            f.write(kp_text)

        # Записываем артефакт в БД
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, 'kp', 'deal', %s, %s, 'draft', 'ru')""",
                    (artifact_id, user_id, deal_id, blob_uri),
                )

        return artifact_id

    # ────────────────────────────────────────────────────────────
    # Утилиты
    # ────────────────────────────────────────────────────────────

    async def _get_deal(self, deal_id: str) -> dict | None:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, name, stage, industry, need_type, region,
                              culture, area_ha, signal, owner_sales, owner_eng,
                              finance, score, last_activity_at, created_at
                       FROM agropilot.deals WHERE id = %s AND archived_at IS NULL""",
                    (deal_id,),
                )
                row = await cur.fetchone()
                return dict(row) if row else None

    async def _get_recent_tasks(self, deal_id: str, limit: int = 5) -> list[dict]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, title, status, priority, due_at
                       FROM agropilot.tasks
                       WHERE parent_type = 'deal' AND parent_id = %s
                         AND archived_at IS NULL
                       ORDER BY created_at DESC LIMIT %s""",
                    (deal_id, limit),
                )
                rows = await cur.fetchall()
                return [dict(r) for r in rows]

    async def _get_recent_reports(self, deal_id: str, limit: int = 3) -> list[dict]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, source_type, summary, author, created_at
                       FROM agropilot.reports
                       WHERE linked_type = 'deal' AND linked_id = %s
                         AND archived_at IS NULL
                       ORDER BY created_at DESC LIMIT %s""",
                    (deal_id, limit),
                )
                rows = await cur.fetchall()
                return [dict(r) for r in rows]

    async def _save_enrichment(self, deal_id: str, enrichment: dict, user_id: str, meta: dict | None = None):
        """Save enrichment data to deals.score JSONB."""
        data = {"enrichment": enrichment}
        if meta:
            data["_ai_meta"] = meta
        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """UPDATE agropilot.deals
                       SET score = COALESCE(score, '{}'::jsonb) || %s::jsonb,
                           updated_at = now()
                       WHERE id = %s""",
                    (json.dumps(data, ensure_ascii=False), deal_id),
                )

    # ─── Helpers ───────────────────────────────────────────────────

    def _read_blob(self, blob_uri: str) -> str:
        """Читает содержимое blob-файла по URI."""
        if not blob_uri or not os.path.exists(blob_uri):
            return ""
        with open(blob_uri, "r", encoding="utf-8") as f:
            return f.read()

    async def _log_ai_action(self, action: str, entity_type: str, entity_id: str,
                              meta: dict | None = None, user_id: str = "system") -> None:
        """Записывает AI-действие в audit_log."""
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """INSERT INTO agropilot.audit_log
                           (action, table_name, record_id, actor, after_val)
                           VALUES (%s, %s, %s, %s, %s)""",
                        (action, entity_type, entity_id, user_id,
                         json.dumps(meta or {}, ensure_ascii=False)))
        except Exception as e:
            log.warning(f"_log_ai_action failed: {e}")

    # ─── §4.2+§4.3: Packages, Content, Artifacts ───────────────────

    async def case_to_landing(self, pkg_id: str, user_id: str = "system") -> dict:
        """Кейс (package) → черновик лендинга."""
        pkg = await self._get_package(pkg_id)
        if not pkg:
            raise ValueError(f"Package {pkg_id} not found")
        if not pkg.get("current_version"):
            raise ValueError(f"Package {pkg_id} has no current_version artifact")

        # Загружаем case-артефакт
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT blob_uri FROM agropilot.artifacts WHERE id = %s",
                    (pkg["current_version"],))
                art = await cur.fetchone()
        if not art:
            raise ValueError(f"Artifact {pkg['current_version']} not found")

        case_text = self._read_blob(art["blob_uri"])
        user_prompt = f"Кейс:\n{case_text}"

        resp = await llm.chat(
            [{"role": "system", "content": LANDING_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["headline", "subheadline", "benefits", "cta"])

        # Сохраняем landing-артефакт
        landing_text = json.dumps(result, ensure_ascii=False, indent=2)
        landing_id = str(uuid.uuid4())
        blob_uri = f"/tmp/agropilot/landing_{landing_id}.json"
        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(landing_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, 'landing', 'package', %s, %s, 'draft', 'ru')""",
                    (landing_id, user_id, pkg_id, blob_uri))
                # Добавляем в variants
                await cur.execute(
                    """INSERT INTO agropilot.package_variants (package_id, artifact_id)
                       VALUES (%s, %s)
                       ON CONFLICT DO NOTHING""",
                    (pkg_id, landing_id))

        await self._log_ai_action("case_to_landing", "package", pkg_id,
                                  {"landing_id": landing_id}, user_id)
        return {"ok": True, "landing": landing_id, "draft": result}

    async def content_draft(self, content_id: str, user_id: str = "system") -> dict:
        """Генерация черновика материала для контент-карточки."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT id, title, channel, status FROM agropilot.content WHERE id = %s",
                    (content_id,))
                content = await cur.fetchone()
        if not content:
            raise ValueError(f"Content {content_id} not found")

        user_prompt = f"Тема: {content['title']}\nКанал: {content['channel']}\nСтатус: {content['status']}"
        resp = await llm.chat(
            [{"role": "system", "content": CONTENT_DRAFT_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["title", "lead", "body", "conclusion"])

        # Сохраняем draft-артефакт
        draft_text = json.dumps(result, ensure_ascii=False, indent=2)
        draft_id = str(uuid.uuid4())
        blob_uri = f"/tmp/agropilot/content_draft_{draft_id}.json"
        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(draft_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, 'report', 'content', %s, %s, 'draft', 'ru')""",
                    (draft_id, user_id, content_id, blob_uri))
                await cur.execute(
                    "UPDATE agropilot.content SET status = 'draft', updated_at = now() WHERE id = %s",
                    (content_id,))

        await self._log_ai_action("content_draft", "content", content_id,
                                  {"draft_id": draft_id}, user_id)
        return {"ok": True, "draft_id": draft_id, "draft": result}

    async def content_trends(self, content_id: str, user_id: str = "system") -> dict:
        """Анализ трендов для контент-карточки (без создания артефакта)."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT id, title, channel FROM agropilot.content WHERE id = %s",
                    (content_id,))
                content = await cur.fetchone()
        if not content:
            raise ValueError(f"Content {content_id} not found")

        user_prompt = f"Проанализируй тренды агротехники для темы: {content['title']}"
        resp = await llm.chat(
            [{"role": "system", "content": CONTENT_TRENDS_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["trends", "industry_insight"])

        await self._log_ai_action("content_trends", "content", content_id,
                                  {"trends_count": len(result.get("trends", []))}, user_id)
        return {"ok": True, "trends": result.get("trends", []), "industry_insight": result.get("industry_insight", ""), "content_id": content_id}

    async def content_repurpose(self, content_id: str, user_id: str = "system") -> dict:
        """Перепаковка контента под разные каналы."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT id, title, channel FROM agropilot.content WHERE id = %s",
                    (content_id,))
                content = await cur.fetchone()
                # Ищем последний draft-артефакт
                await cur.execute(
                    """SELECT blob_uri FROM agropilot.artifacts
                       WHERE linked_type = 'content' AND linked_id = %s AND kind = 'report'
                       ORDER BY created_at DESC LIMIT 1""",
                    (content_id,))
                draft_art = await cur.fetchone()
        if not content:
            raise ValueError(f"Content {content_id} not found")

        source_text = self._read_blob(draft_art["blob_uri"]) if draft_art else content["title"]
        user_prompt = f"Исходный материал:\n{source_text}\n\nАдаптируй для каналов: telegram, social, mailing"

        resp = await llm.chat(
            [{"role": "system", "content": CONTENT_REPURPOSE_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["telegram", "social", "mailing"])

        # Сохраняем repurpose-артефакт
        rp_text = json.dumps(result, ensure_ascii=False, indent=2)
        rp_id = str(uuid.uuid4())
        blob_uri = f"/tmp/agropilot/repurpose_{rp_id}.json"
        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(rp_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, 'report', 'content', %s, %s, 'draft', 'ru')""",
                    (rp_id, user_id, content_id, blob_uri))

        await self._log_ai_action("content_repurpose", "content", content_id,
                                  {"repurpose_id": rp_id}, user_id)
        return {"ok": True, "repurpose_id": rp_id, "variants": result}

    async def artifact_new_version(self, art_id: str, user_id: str = "system") -> dict:
        """Создание новой версии артефакта с улучшениями."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, kind, linked_type, linked_id, blob_uri, version
                       FROM agropilot.artifacts WHERE id = %s""",
                    (art_id,))
                art = await cur.fetchone()
        if not art:
            raise ValueError(f"Artifact {art_id} not found")

        source_text = self._read_blob(art["blob_uri"])
        user_prompt = f"Текущая версия ({art['kind']}):\n{source_text}\n\nУлучши этот текст."

        resp = await llm.chat(
            [{"role": "system", "content": ARTIFACT_NEW_VERSION_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["improved_text", "changes_summary"])

        # Сохраняем новую версию как новый артефакт
        new_text = result.get("improved_text", source_text)
        new_id = str(uuid.uuid4())
        new_version = (art.get("version") or 1) + 1
        blob_uri = f"/tmp/agropilot/{art['kind']}_{new_id}.json"
        import os
        os.makedirs(os.path.dirname(blob_uri), exist_ok=True)
        with open(blob_uri, "w") as f:
            f.write(new_text)

        async with self.pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """INSERT INTO agropilot.artifacts
                       (id, created_by, kind, version, parent_artifact, linked_type, linked_id, blob_uri, status, lang)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'draft', 'ru')""",
                    (new_id, user_id, art["kind"], new_version, art_id,
                     art["linked_type"], art["linked_id"], blob_uri))

        await self._log_ai_action("artifact_new_version", "artifact", art_id,
                                  {"new_artifact_id": new_id, "version": new_version}, user_id)
        return {"ok": True, "new_artifact_id": new_id, "new_version": new_text, "version_number": new_version}

    def _parse_structured_response(self, content: str, expected_keys: list[str]) -> dict:
        """
        Parse LLM response. Try JSON first, fallback to key:value parsing.
        """
        # Try JSON
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code block
        if "```" in content:
            try:
                block = content.split("```")[1].strip()
                if block.startswith("json"):
                    block = block[4:].strip()
                data = json.loads(block)
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, IndexError):
                pass

        # Fallback: parse key: value lines
        result = {}
        current_key = None
        current_val = []

        for line in content.strip().split("\n"):
            line = line.strip()
            if not line:
                continue

            # Check for key: value pattern
            for key in expected_keys:
                if line.lower().startswith(key.lower()) or line.lower().startswith(f"**{key.lower()}"):
                    if current_key:
                        result[current_key] = "\n".join(current_val).strip()
                    current_key = key
                    # Extract value after : or -
                    parts = line.split(":", 1) if ":" in line else line.split("-", 1)
                    current_val = [parts[1].strip()] if len(parts) > 1 else []
                    break
            else:
                if current_key:
                    current_val.append(line)

        if current_key:
            result[current_key] = "\n".join(current_val).strip()

        # If nothing parsed, put whole content under first key
        if not result and expected_keys:
            result[expected_keys[0]] = content.strip()

        return result


    # ─── §4.2 Уровень 2: Оркестратор «ПЕТРУШКА» ─────────────────

    async def orchestrator_recommendations(self, digest_data: dict, user_id: str = "system") -> dict:
        """Генерация AI-рекомендаций на основе дайджеста."""
        user_prompt = f"Дайджест данных:\n{json.dumps(digest_data, ensure_ascii=False, default=str)}"

        resp = await llm.chat(
            [{"role": "system", "content": PETRUSHKA_RECOMMEND_PROMPT}, {"role": "user", "content": user_prompt}],
            task_type="complex",
            max_tokens=2048,
        )
        result = self._parse_structured_response(resp.content, ["recommendations"])

        await self._log_ai_action("petrushka_recommendations", "orchestrator", "digest",
                                  {"count": len(result.get("recommendations", []))}, user_id)
        return {"ok": True, "recommendations": result.get("recommendations", []), "insight": result.get("insight", "")}

    async def goal_review(self, scope: str = "week", user_id: str = "system") -> dict:
        """Обзор целей (недельный/месячный) с AI-анализом."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT id, title, status, signal, metric, period, period_start, period_end, industry, description
                       FROM agropilot.goals WHERE archived_at IS NULL ORDER BY created_at DESC""")
                goals = [dict(r) for r in await cur.fetchall()]

        # Формула отставания
        from goal_formula import engine as goal_engine
        goal_analyses = goal_engine.analyze_batch(goals)

        goals_summary = []
        for g in goal_analyses:
            goals_summary.append({
                "id": g.goal_id, "title": g.title,
                "status": g.status.value, "signal": g.signal.value,
                "progress_pct": g.progress_pct, "time_elapsed_pct": g.time_elapsed_pct,
                "gap_pp": g.gap_pp, "recommendation": g.recommendation,
            })

        # AI-анализ целей
        user_prompt = f"Обзор целей ({scope}):\n{json.dumps(goals_summary, ensure_ascii=False, default=str)}"
        resp = await llm.chat(
            [{"role": "system", "content": PETRUSHKA_GOAL_REVIEW_PROMPT}, {"role": "user", "content": user_prompt}],
            task_type="complex",
            max_tokens=2048,
        )
        ai_result = self._parse_structured_response(resp.content, ["analysis", "action_items"])

        await self._log_ai_action("petrushka_goal_review", "orchestrator", "goals",
                                  {"scope": scope, "goals_count": len(goals)}, user_id)
        return {"ok": True, "scope": scope, "goals": goals_summary, "ai_analysis": ai_result}

    async def orchestrator_chat(self, message: str, context: dict | None = None, user_id: str = "system") -> dict:
        """Диалог с оркестратором ПЕТРУШКА."""
        # Загружаем контекст если не передан
        if not context:
            context = await self._load_orchestrator_context()

        user_prompt = f"Контекст:\n{json.dumps(context, ensure_ascii=False, default=str)}\n\nВопрос: {message}"
        resp = await llm.chat(
            [{"role": "system", "content": PETRUSHKA_CHAT_PROMPT}, {"role": "user", "content": user_prompt}],
            task_type="complex",
            max_tokens=1024,
        )

        await self._log_ai_action("petrushka_chat", "orchestrator", "chat",
                                  {"message_len": len(message)}, user_id)
        return {"ok": True, "reply": resp.content}

    async def _load_orchestrator_context(self) -> dict:
        """Загружает сводный контекст для оркестратора."""
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT count(*) as cnt FROM agropilot.deals WHERE archived_at IS NULL")
                deals = await cur.fetchone()
                await cur.execute("SELECT count(*) as cnt FROM agropilot.tasks WHERE archived_at IS NULL AND status != 'done'")
                tasks = await cur.fetchone()
                await cur.execute("SELECT count(*) as cnt FROM agropilot.goals WHERE archived_at IS NULL")
                goals = await cur.fetchone()
                await cur.execute("SELECT id, title, status FROM agropilot.goals WHERE archived_at IS NULL AND signal = 'stalling'")
                stalling = [dict(r) for r in await cur.fetchall()]
        return {
            "active_deals": deals["cnt"] if deals else 0,
            "open_tasks": tasks["cnt"] if tasks else 0,
            "active_goals": goals["cnt"] if goals else 0,
            "stalling_goals": stalling,
        }

    async def analyze_feedback(self, feedback_data: dict, user_id: str = "system") -> dict:
        """§4.3: AI-анализ накопленного feedback для корректировки порогов."""
        user_prompt = f"Данные обратной связи:\n{json.dumps(feedback_data, ensure_ascii=False, default=str)}"
        resp = await llm.chat(
            [{"role": "system", "content": PETRUSHKA_FEEDBACK_ANALYSIS_PROMPT}, {"role": "user", "content": user_prompt}],
            task_type="simple",
            max_tokens=1024,
        )
        result = self._parse_structured_response(resp.content, ["analysis", "threshold_suggestions"])

        await self._log_ai_action("petrushka_feedback_analysis", "orchestrator", "feedback",
                                  {"suggestions": len(result.get("threshold_suggestions", []))}, user_id)
        return result


# ─── System Prompts ─────────────────────────────────────────────

ENRICH_SYSTEM_PROMPT = """Ты — AI-аналитик AgroPILOT. Анализируй карточки сделок по продаже агротехнических решений (мониторинг виноградников, садов, питомников, теплиц).

Задача: обогатить карточку сделки аналитикой.

Формат ответа — JSON:
{
  "description": "Краткое описание сделки (2-3 предложения)",
  "industry_context": "Контекст отрасли: какие решения типичны, какие боли клиента",
  "potential": "Оценка потенциала: низкий/средний/высокий + обоснование",
  "next_steps": ["шаг 1", "шаг 2", "шаг 3"]
}

Правила:
- Пиши на русском, технически точно
- Учитывай регион, культуру, площадь если указаны
- Если данных мало — укажи что нужно уточнить
- Без воды, конкретика"""

SCORE_SYSTEM_PROMPT = """Ты — AI-скоринг AgroPILOT. Оцени сделку по 4 критериям.

Формат ответа — JSON:
{
  "budget_fit": 0-10,      // насколько клиент готов платить
  "need_clarity": 0-10,    // насколько ясно потребность
  "decision_speed": 0-10,  // скорость принятия решения
  "competition": 0-10,     // уровень конкуренции (10 = нет конкурентов)
  "total": 0-10            // общий взвешенный скор (среднее)
}

Дополнительно добавь поле:
  "reasoning": "краткое обоснование (1-2 предложения)"

Правила:
- Оценивай объективно, не завышай
- Если данных недостаточно — ставь 5 и укажи что неизвестно
- Учитывай стадию: lead = низкая уверенность, contract = высокая"""

FOLLOWUP_SYSTEM_PROMPT = """Ты — AI-менеджер AgroPILOT. Рекомендуй следующий шаг по сделке.

Формат ответа:
- action: конкретное действие (1 предложение)
- reason: почему именно это (1 предложение)
- timing: когда сделать (сегодня/завтра/неделя)

Пример:
action: Отправить КП с решением мониторинга винogradника
reason: Клиент на стадии оценки, прошло 3 дня без контакта
timing: сегодня

Правила:
- Конкретные действия, не общие советы
- Учитывай стадию воронки
- Если сделка буксует — предложи активность"""

KP_SYSTEM_PROMPT = """Ты — AI-менеджер по продажам AgroPILOT. Генерируй коммерческое предложение (КП) для агротехнических решений.

Продукты компании:
- Мониторинг виноградников/садов: датчики влажности почвы, метеостанции, NDVI-аналитика
- Системы точного полива: автоматизация орошения, контроль водного стресса
- Фенологический мониторинг: прогноз фаз развития, сигналы о рисках болезней
- Инжиниринг: проектирование, монтаж, пусконаладка, сервис

Формат КП (markdown):

# Коммерческое предложение — [Название клиента]

## 1. Краткое описание объекта
[регион, культура, площадь — на основе данных сделки]

## 2. Актуальность решения
[Какие проблемы решаем, с привязкой к отрасли]

## 3. Предлагаемое решение
[Конкретные компоненты с кратким описанием]

## 4. Этапы реализации
| Этап | Срок | Результат |
[3-5 этапов]

## 5. Экономический эффект
[Количественная или качественная оценка — экономия воды, рост урожайности, снижение рисков]

## 6. Следующий шаг
[Конкретное действие: выезд, созвон, ТЗ]

Правила:
- Пиши на русском, деловой технический стиль
- Если данных мало — укажи "требует уточнения"
- Без конкретных цен (ценообразование отдельно)
- Если указана package (упаковка) — раскрой её содержание
- Длина: 1.5-2 страницы максимум"""

CONTRACT_SYSTEM_PROMPT = """Ты — AI-юрист AgroPILOT. Генерируй черновик договора на оказание агротехнических услуг.

Структура договора (markdown):

# ДОГОВОР №[номер] на оказание услуг

**г. Симферополь**                          **«___» _________ 2026 г.**

## 1. Стороны договора

**Исполнитель:** ООО «АгроЭлемент» (или указать)
ИНН: ________________  КПП: ________________
Адрес: ________________

**Заказчик:** [название клиента из сделки]
Адрес: [регион из сделки]

## 2. Предмет договора

Исполнитель обязуется оказать услуги по направлению: [мониторинг/проектирование/монтаж/сервис]
Объект: сельскохозяйственный участок, культура: [из сделки], площадь: [требует уточнения]

## 3. Сроки выполнения

| Этап | Срок | Результат |
|---|---|---|
| Обследование объекта | ___ дней | Акт обследования |
| Проектирование | ___ дней | Проект, спецификация |
| Монтаж и пусконаладка | ___ дней | Акт приёмки |

## 4. Обязанности сторон

**Исполнитель:**
- Выполнить работы в срок
- Обеспечить гарантийные обязательства

**Заказчик:**
- Обеспечить доступ на объект
- Произвести оплату в соответствии §5

## 5. Порядок оплаты

- Предоплата: ___% в течение ___ дней
- Окончательный расчёт: ___% после подписания акта приёмки
- Сумма договора: требует уточнения (на основании КП)

## 6. Ответственность и форс-мажор

Стандартные условия гражданского законодательства РФ.

## 7. Реквизиты и подписи

**Исполнитель:**
р/с: ________________
БИК: ________________
к/с: ________________

**Заказчик:**
р/с: ________________
БИК: ________________
к/с: ________________

Правила:
- На основе данных сделки заполни что возможно
- Там где неизвестно — оставь шаблон [требует уточнения]
- Без конкретных цен (ценообразование отдельно)
- Если есть КП по сделке — учитывай его направление"""

INGEST_SYSTEM_PROMPT = """Ты — AI-аналитик AgroPILOT. Структурируй сырые данные с объекта в читаемый отчёт.

Источники: голос (после STT), текст от инженера, описание фото.

Формат ответа — JSON:
{
  "summary": "Краткое изложение (2-5 предложений)",
  "extracted_fields": {
    "weather": "...",
    "crop_condition": "...",
    "issues": ["..."],
    "actions": ["..."],
    "measurements": {"temp": 28, "humidity": 65},
    "location": "...",
    "date": "..."
  }
}

Правила:
- Извлекай конкретные числа, параметры, названия культур
- Если данные неполные — указывай что не хватает
- Проблемы выделяй явно
- Если есть действия/рекомендации — выдели их в actions"""

CHAT_SYSTEM_PROMPT = """Ты — AI-ассистент AgroPILOT. Отвечай на вопросы пользователя на основе данных об объекте.

КОНТЕКСТ ОБЪЕКТА:
{object_context}

Правила:
- Отвечай на языке пользователя (русский/английский)
- Используй только предоставленные данные, не выдумывай
- Если данных недостаточно — скажи что нужно уточнить
- Будь конкретен, технически точен
- Короткие ответы (2-5 предложений), без воды
- Если есть проблемы/риски — упомяни их"""


# ─── §4.2 + §4.3: Пакеты, Контент, Артефакты ─────────────────────

LANDING_SYSTEM_PROMPT = """Ты — AI-маркетолог AgroPILOT. Создай черновик лендинга на основе кейса.

Формат ответа (JSON):
{
  "headline": "Заголовок лендинга (цепляющий, ≤100 символов)",
  "subheadline": "Подзаголовок (раскрывает суть, ≤200 символов)",
  "benefits": [
    {"title": "Заголовок выгоды", "description": "Описание выгоды (1-2 предложения)"},
    {"title": "Заголовок выгоды 2", "description": "Описание"},
    {"title": "Заголовок выгоды 3", "description": "Описание"}
  ],
  "cta": "Призыв к действию (короткий, ≤50 символов)",
  "seo_title": "SEO заголовок (≤60 символов)",
  "meta_description": "Meta description (≤160 символов)"
}

Правила:
- Язык: русский
- Без конкретных цен (ценообразование отдельно)
- Фокус на результате для клиента
- Если данных кейса мало — используй шаблон [требует уточнения]"""


CONTENT_DRAFT_SYSTEM_PROMPT = """Ты — AI-контент-менеджер AgroPILOT. Создай черновик материала для публикации.

Формат ответа (JSON):
{
  "title": "Заголовок материала",
  "lead": "Лид-абзац (2-3 предложения, суть)",
  "body": "Основной текст (3-5 абзацев, структурированный)",
  "conclusion": "Заключение с CTA",
  "hashtags": ["хештег1", "хештег2", "хештег3"],
  "estimated_read_time": 3
}

Правила:
- Язык: русский
- Адаптируй тон под канал (telegram = короткий, social = неформальный, mailing = деловой)
- Без воды, конкретика и примеры
- Если тема неясна — используй шаблон [требует уточнения]"""


CONTENT_TRENDS_SYSTEM_PROMPT = """Ты — AI-аналитик трендов AgroPILOT. Проанализируй актуальные тренды в агротехнике и предложи темы для контента.

Формат ответа (JSON):
{
  "trends": [
    {
      "topic": "Название тренда",
      "relevance": "Почему это актуально для нашей аудитории (1-2 предложения)",
      "suggested_title": "Предложение для заголовка поста",
      "urgency": "high|medium|low"
    }
  ],
  "industry_insight": "Краткий инсайт по отрасли (1 абзац)"
}

Правила:
- Язык: русский
- Фокус на агротехнику, виноградарство, садоводство, точное земледелие
- Тренды должны быть практичными, не абстрактными
- Максимум 5 трендов"""


CONTENT_REPURPOSE_SYSTEM_PROMPT = """Ты — AI-контент-менеджер AgroPILOT. Адаптируй материал под разные каналы.

Формат ответа (JSON):
{
  "telegram": {
    "text": "Короткий пост для Telegram (≤500 символов, эмодзи, хештеги)",
    "hashtags": ["хештег1", "хештег2"]
  },
  "social": {
    "text": "Пост для соцсетей (неформальный, вопрос к аудитории, ≤800 символов)",
    "visual_suggestion": "Описание визуала"
  },
  "mailing": {
    "subject": "Тема письма (≤60 символов)",
    "preview": "Превью текст (≤100 символов)",
    "body": "Текст рассылки (деловой стиль, структурированный)"
  }
}

Правила:
- Язык: русский
- Сохраняй суть оригинала, меняй формат и тон
- Каждый вариант — самодостаточный"""


ARTIFACT_NEW_VERSION_SYSTEM_PROMPT = """Ты — AI-редактор AgroPILOT. Улучши и обнови существующий текст.

Формат ответа (JSON):
{
  "improved_text": "Улучшенный текст (полный, без пометок)",
  "changes_summary": "Краткое описание изменений (3-5 пунктов)",
  "quality_score_before": 0.7,
  "quality_score_after": 0.9
}

Правила:
- Язык: русский (как в оригинале)
- Сохрани структуру и основную мысль
- Улучши: грамматика, стиль, конкретика, актуальность
- Не меняй формат (если это markdown — оставь markdown)"""


PETRUSHKA_RECOMMEND_PROMPT = """Ты — ПЕТРУШКА, AI-оркестратор команды AgroPILOT. Анализируй дайджест и давай конкретные рекомендации.

Формат ответа (JSON):
{
  "recommendations": [
    {"type": "action|warning|info", "target": "объект или группа", "text": "Что сделать (1 предложение)", "priority": "high|mid|low"}
  ],
  "insight": "Главный инсайт дайджеста (1-2 предложения)"
}

Правила:
- Язык: русский
- Максимум 5 рекомендаций
- Конкретные действия, не абстрактные
- Фокус на том что буксует или просрочено"""


PETRUSHKA_GOAL_REVIEW_PROMPT = """Ты — ПЕТРУШКА, AI-оркестратор команды AgroPILOT. Анализируй прогресс целей.

Формат ответа (JSON):
{
  "analysis": "Общий обзор прогресса по целям (2-3 абзаца)",
  "action_items": [
    {"goal_title": "Название цели", "action": "Что сделать", "urgency": "high|mid|low"}
  ]
}

Правила:
- Язык: русский
- Для отстающих целей — конкретные действия по наверстыванию
- Для идущих в графике — предложения по ускорению
- Если все цели выполнены — поздрави команду"""


PETRUSHKA_CHAT_PROMPT = """Ты — ПЕТРУШКА, AI-оркестратор команды AgroPILOT. Отвечай на вопросы о состоянии проектов, целей, задач.

Правила:
- Язык: русский
- Отвечай на основе предоставленных данных
- Если данных не хватает — скажи что нужно уточнить
- Формулируй рекомендации конкретно и по делу
- Будь дружелюбным но деловым коллегой"""


PETRUSHKA_FEEDBACK_ANALYSIS_PROMPT = """Ты — ПЕТРУШКА, AI-оркестратор. Анализируй накопленную обратную связь для корректировки порогов.

Формат ответа (JSON):
{
  "analysis": "Общий анализ обратной связи (2-3 предложения)",
  "threshold_suggestions": [
    {"category": "Категория", "current": "текущий порог", "suggested": "предлагаемый порог", "reason": "обоснование"}
  ]
}

Правила:
- Язык: русский
- Если преобладает негатив — предложи снизить пороги (меньше ложных тревог)
- Если преобладает позитив — предложи повысить пороги (больше сигналов)
- Если данных мало — укажи что нужно больше данных"""

