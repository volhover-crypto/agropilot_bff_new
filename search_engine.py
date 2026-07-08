#!/usr/bin/env python3
"""
AgroPILOT — Full-text search module (Ctrl+K).
ТЗ §6.4: глобальный поиск по всем объектам через PostgreSQL tsvector.

Поддерживает:
- Поиск по всем таблицам разом
- Поиск по конкретному типу
- Rank релевантности (ts_rank)
- Фильтрация по статусу/типу
"""

import logging
from dataclasses import dataclass

log = logging.getLogger("agropilot-search")

# ─── Search config ────────────────────────────────────────────────

SEARCH_TABLES = {
    # All selects MUST have same column count and types for UNION ALL
    # Columns: id, title, meta1, meta2, type — all text except id
    "deals": {
        "table": "agropilot.deals",
        "select": "id, name as title, stage::text as meta1, signal::text as meta2, 'deals' as type",
        "where": "archived_at IS NULL",
    },
    "goals": {
        "table": "agropilot.goals",
        "select": "id, title, status::text as meta1, signal::text as meta2, 'goals' as type",
        "where": "archived_at IS NULL",
    },
    "tasks": {
        "table": "agropilot.tasks",
        "select": "id, title, status::text as meta1, ''::text as meta2, 'tasks' as type",
        "where": "archived_at IS NULL",
    },
    "packages": {
        "table": "agropilot.packages",
        "select": "id, title, status::text as meta1, ''::text as meta2, 'packages' as type",
        "where": "archived_at IS NULL",
    },
    "sources": {
        "table": "agropilot.sources",
        "select": "id, name as title, url as meta1, ''::text as meta2, 'sources' as type",
        "where": "true",
    },
    "reports": {
        "table": "agropilot.reports",
        "select": "id, summary as title, author as meta1, ''::text as meta2, 'reports' as type",
        "where": "archived_at IS NULL",
    },
    "team": {
        "table": "agropilot.team",
        "select": "id, name as title, role as meta1, ''::text as meta2, 'team' as type",
        "where": "true",
    },
    "content": {
        "table": "agropilot.content",
        "select": "id, title, status::text as meta1, ''::text as meta2, 'content' as type",
        "where": "archived_at IS NULL",
    },
    "artifacts": {
        "table": "agropilot.artifacts",
        "select": "id, blob_uri as title, ''::text as meta1, ''::text as meta2, 'artifacts' as type",
        "where": "archived_at IS NULL",
    },
}


def build_search_query(query: str, table_filter: str | None = None, limit: int = 20) -> tuple[str, list]:
    """
    Build UNION ALL search query across all tables.
    Returns (sql, params).
    """
    tsquery = "plainto_tsquery('simple', %s)"

    configs = []
    if table_filter and table_filter in SEARCH_TABLES:
        configs = [SEARCH_TABLES[table_filter]]
    else:
        configs = list(SEARCH_TABLES.values())

    subqueries = []
    params = []

    for cfg in configs:
        subquery = f"""
            SELECT {cfg['select']},
                   ts_rank(search_vector, {tsquery}) as rank
            FROM {cfg['table']}
            WHERE ({cfg['where']})
              AND search_vector @@ {tsquery}
        """
        subqueries.append(subquery)
        params.append(query)  # for ts_rank
        params.append(query)  # for @@

    union_sql = " UNION ALL ".join(subqueries)
    final_sql = f"""
        SELECT * FROM ({union_sql}) AS combined
        ORDER BY rank DESC
        LIMIT %s
    """
    params.append(limit)

    return final_sql, params


def build_fallback_query(query: str, table_filter: str | None = None, limit: int = 20) -> tuple[str, list]:
    """
    Fallback: LIKE-based search when tsvector yields no results.
    """
    like_pattern = f"%{query}%"

    configs = []
    if table_filter and table_filter in SEARCH_TABLES:
        configs = [SEARCH_TABLES[table_filter]]
    else:
        configs = list(SEARCH_TABLES.values())

    subqueries = []
    params = []

    # Text columns to search per table
    text_cols = {
        "deals": ["name", "region", "culture"],
        "goals": ["title", "description"],
        "tasks": ["title"],
        "packages": ["title"],
        "sources": ["name", "url"],
        "reports": ["summary", "author"],
        "team": ["name", "role"],
        "content": ["title"],
        "artifacts": ["blob_uri"],
    }

    for cfg in configs:
        if table_filter:
            cols = text_cols.get(table_filter, ["name", "title"])
        else:
            tbl_name = cfg["table"].split(".")[-1]
            cols = text_cols.get(tbl_name, ["name", "title"])

        like_conditions = " OR ".join(f"COALESCE({c}, '') LIKE %s" for c in cols)
        subquery = f"""
            SELECT {cfg['select']},
                   0.1 as rank
            FROM {cfg['table']}
            WHERE ({cfg['where']})
              AND ({like_conditions})
        """
        subqueries.append(subquery)
        for _ in cols:
            params.append(like_pattern)

    union_sql = " UNION ALL ".join(subqueries)
    final_sql = f"""
        SELECT DISTINCT ON (id) * FROM ({union_sql}) AS combined
        ORDER BY id, rank DESC
        LIMIT %s
    """
    params.append(limit)

    return final_sql, params
