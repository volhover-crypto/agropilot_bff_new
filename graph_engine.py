#!/usr/bin/env python3
"""
AgroPILOT — Graph Sync Engine (PG → In-Memory Graph).
ТЗ §6.1: синхронизация данных из PostgreSQL для графо-аналитики.

Вместо тяжёлого Neo4j используем NetworkX + PostgreSQL (graph_edges).
Легче, быстрее, работает на 4.8GB RAM.

Модель:
- Nodes:  deal, goal, task, contact, artifact, content, package, company, source
- Edge types: CONTRIBUTES_TO, BELONGS_TO, HAS_CONTACT, FOR_DEAL, ABOUT_DEAL, CONTAINS, FROM_SOURCE
- Sync: после каждого CRUD операции обновляется граф
- Query: shortest_path, centrality, clustering, recommendations
"""

import logging
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from dataclasses import dataclass, field

import psycopg
from psycopg.rows import dict_row
from psycopg import sql as pgsql

import networkx as nx

log = logging.getLogger("agropilot-graph")

# ─── Graph Schema ────────────────────────────────────────────────

class NodeType(str, Enum):
    DEAL = "deal"
    GOAL = "goal"
    TASK = "task"
    CONTACT = "contact"
    ARTIFACT = "artifact"
    CONTENT = "content"
    PACKAGE = "package"
    COMPANY = "company"
    SOURCE = "source"
    TEAM = "team"


class EdgeType(str, Enum):
    CONTRIBUTES_TO = "CONTRIBUTES_TO"
    BELONGS_TO = "BELONGS_TO"
    HAS_CONTACT = "HAS_CONTACT"
    FOR_DEAL = "FOR_DEAL"
    ABOUT_DEAL = "ABOUT_DEAL"
    CONTAINS = "CONTAINS"
    FROM_SOURCE = "FROM_SOURCE"
    ASSIGNED_TO = "ASSIGNED_TO"
    DEPENDS_ON = "DEPENDS_ON"


EDGE_MAP = [
    # (source_table, edge_type, target_table, source_field, target_field)
    ("deals", EdgeType.CONTRIBUTES_TO, "goals", "id", "id"),
    ("tasks", EdgeType.BELONGS_TO, "goals", "goal_id", "id"),
    ("tasks", EdgeType.ASSIGNED_TO, "team", "assignee", "id"),
    ("tasks", EdgeType.DEPENDS_ON, "tasks", "id", "id"),
    ("deals", EdgeType.HAS_CONTACT, "contacts", "id", "id"),
    ("deals", EdgeType.FROM_SOURCE, "sources", "source_id", "id"),
]

# ─── Graph Engine ─────────────────────────────────────────────────


class GraphEngine:
    """
    In-memory граф на NetworkX.
    Singleton: один граф на процесс.
    """

    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or self._default_dsn()
        self.G = nx.DiGraph()
        self._inited = False

    @staticmethod
    def _default_dsn() -> str:
        return "host=localhost dbname=agropilot port=5432 user=gbrain password=secure_password_123"

    # ── Sync ───────────────────────────────────────────────────

    def ensure_table(self):
        """Создать таблицу graph_edges если нет."""
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS agropilot.graph_edges (
                    source_type VARCHAR(30),
                    source_id UUID,
                    edge_type VARCHAR(30),
                    target_type VARCHAR(30),
                    target_id UUID,
                    weight FLOAT DEFAULT 1.0,
                    meta JSONB DEFAULT '{}',
                    created_at TIMESTAMPTZ DEFAULT now(),
                    PRIMARY KEY (source_type, source_id, edge_type, target_type, target_id)
                    );
                """)
                conn.commit()
            log.info("graph_edges table ensured")

    def init_schema(self):
        """Инициализировать таблицу graph_edges."""
        if self._inited:
            return
        self.ensure_table()
        self._inited = True

    def full_sync(self):
        """
        Полная синхронизация: PG → Graph.
        Загружает все объекты из agropilot.* таблиц и строит DirectedGraph.
        """
        t0 = datetime.now(timezone.utc)
        self.G.clear()

        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            cursor = conn.cursor()

            # 1. Загрузить все ноды из каждой таблиы
            node_tables = [
                ("deals", NodeType.DEAL, "pipeline"),
                ("goals", NodeType.GOAL, None),
                ("tasks", NodeType.TASK, None),
                ("artifacts", NodeType.ARTIFACT, None),
                ("content", NodeType.CONTENT, None),
                ("packages", NodeType.PACKAGE, None),
                ("sources", NodeType.SOURCE, None),
                ("team", NodeType.TEAM, None),
            ]

            for table, node_type, extra_field in node_tables:
                try:
                    cursor.execute(
                        pgsql.SQL("SELECT * FROM agropilot.{table} WHERE archived_at IS NULL").format(
                            table=pgsql.Identifier(table)
                        )
                    )
                    rows = cursor.fetchall()
                    for row in rows:
                        self._add_node(node_type, row, extra_field)
                except Exception as e:
                    log.warning("Could not sync %s: %s", table, e)

            # 2. Авто-рёбра из FK-полей
            fk_edges = [
                ("deals", "goal_id", NodeType.DEAL, EdgeType.CONTRIBUTES_TO, NodeType.GOAL),
                ("tasks", "goal_id", NodeType.TASK, EdgeType.BELONGS_TO, NodeType.GOAL),
                ("tasks", "assignee", NodeType.TASK, EdgeType.ASSIGNED_TO, NodeType.TEAM),
                ("deals", "source_id", NodeType.DEAL, EdgeType.FROM_SOURCE, NodeType.SOURCE),
            ]
            for table, fk_field, src_type, edge_type, tgt_type in fk_edges:
                try:
                    cursor.execute(
                        pgsql.SQL("SELECT id, {fk} FROM agropilot.{t} WHERE archived_at IS NULL AND {fk} IS NOT NULL").format(
                            fk=pgsql.Identifier(fk_field),
                            t=pgsql.Identifier(table),
                        )
                    )
                    for row in cursor.fetchall():
                        if row[fk_field]:
                            self.upsert_edge(
                                src_type.value, str(row["id"]), edge_type,
                                tgt_type.value, str(row[fk_field]),
                            )
                except Exception as e:
                    log.warning("FK edge sync %s.%s: %s", table, fk_field, e)

            # 3. Загрузить рёбра из связующих таблиц
            edge_queries = [
                # task_deps: task → task (DEPENDS_ON)
                ("task_deps", """
                    SELECT task_id, depends_on_id
                    FROM agropilot.task_deps
                """, NodeType.TASK, EdgeType.DEPENDS_ON, NodeType.TASK),
                # package_deal: package → deal (CONTAINS)
                ("package_deal", """
                    SELECT package_id, deal_id
                    FROM agropilot.package_deal
                """, NodeType.PACKAGE, EdgeType.CONTAINS, NodeType.DEAL),
                # artifact_combo: artifact → artifact (related)
                ("artifact_combo", """
                    SELECT artifact_id, related_artifact_id
                    FROM agropilot.artifact_combo
                """, NodeType.ARTIFACT, EdgeType.ABOUT_DEAL, NodeType.ARTIFACT),
            ]

            for table, query, src_type, edge_type, tgt_type in edge_queries:
                try:
                    cursor.execute(query)
                    rows = cursor.fetchall()
                    for row in rows:
                        src_id = list(row.values())[0]
                        tgt_id = list(row.values())[1]
                        if src_id and tgt_id:
                            self.upsert_edge(
                                src_type.value, str(src_id),
                                edge_type,
                                tgt_type.value, str(tgt_id),
                            )
                except Exception as e:
                    log.warning("Could not sync edges from %s: %s", table, e)

        elapsed = (datetime.now(timezone.utc) - t0).total_seconds()
        log.info("Full sync done: %d nodes, %d edges in %.2fs",
                 self.G.number_of_nodes(), self.G.number_of_edges(), elapsed)

    def _add_node(self, node_type: NodeType, row: dict, extra_field: str | None):
        """Добавить ноду в граф."""
        node_id = f"{node_type.value}:{row['id']}"

        attrs = {
            "type": node_type.value,
            "id": row["id"],
            "title": row.get("title", row.get("name", "")),
            "status": row.get("status", ""),
            "created_at": row.get("created_at", ""),
        }

        # Extra field
        if extra_field and extra_field in row:
            attrs[extra_field] = row[extra_field]

        self.G.add_node(node_id, **attrs)

    def upsert_edge(
        self,
        source_type: str, source_id: str,
        edge_type: EdgeType,
        target_type: str, target_id: str,
        weight: float = 1.0,
        meta: dict | None = None,
    ):
        """Добавить/обновить одно ребро в графе и PG."""
        src = f"{source_type}:{source_id}"
        dst = f"{target_type}:{target_id}"

        # In-memory
        self.G.add_edge(src, dst, edge_type=edge_type.value, weight=weight, **(meta or {}))

        # PG persistence
        dsn = self.dsn
        if not dsn:
            return
        try:
            with psycopg.connect(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """INSERT INTO agropilot.graph_edges
                            (source_type, source_id, edge_type, target_type, target_id, weight, meta)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (source_type, source_id, edge_type, target_type, target_id)
                        DO UPDATE SET weight = EXCLUDED.weight,
                                      meta = EXCLUDED.meta,
                                      created_at = now()""",
                        (source_type, source_id, edge_type.value,
                         target_type, target_id, weight, json.dumps(meta or {})),
                    )
                    conn.commit()
        except Exception as e:
            log.warning("PG edge upsert failed: %s", e)

    # ── Queries ────────────────────────────────────────────────

    def get_node(self, node_type: str, node_id: str) -> dict | None:
        node_key = f"{node_type}:{node_id}"
        if node_key not in self.G:
            return None
        data = dict(self.G.nodes[node_key])
        data["edges"] = [
            {"target": t, "type": d.get("edge_type", ""), "weight": d.get("weight", 1.0)}
            for _, t, d in self.G.out_edges(node_key, data=True)
        ]
        return data

    def get_neighbors(self, node_type: str, node_id: str) -> list[dict]:
        """Прямые соседи ноды."""
        node_key = f"{node_type}:{node_id}"
        if node_key not in self.G:
            return []
        results = []
        for _, target, data in self.G.out_edges(node_key, data=True):
            results.append({
                "node_type": target.split(":")[0],
                "node_id": ":".join(target.split(":")[1:]),
                "edge_type": data.get("edge_type", ""),
                "weight": data.get("weight", 1.0),
            })
        return results

    def connections(self, source_type: str, source_id: str,
                    max_depth: int = 2) -> dict:
        """Все связи объекта до max_depth."""
        node_key = f"{source_type}:{source_id}"
        if node_key not in self.G:
            return {"node": node_key, "connections": []}

        connections = []
        visited = set()
        queue = [(node_key, 0)]

        while queue:
            current, depth = queue.pop(0)
            if depth >= max_depth or current in visited:
                continue
            visited.add(current)

            for _, target, data in self.G.out_edges(current, data=True):
                if target not in visited:
                    connections.append({
                        "source": current.split(":")[0],
                        "target": target.split(":")[0],
                        "target_id": ":".join(target.split(":")[1:]),
                        "edge_type": data.get("edge_type", ""),
                        "depth": depth + 1,
                    })
                    queue.append((target, depth + 1))

        return {"node": node_key, "connections": connections}

    def stats(self) -> dict:
        """Статистика графа."""
        G = self.G
        if G.number_of_nodes() == 0:
            return {"nodes": 0, "edges": 0}

        degree = dict(G.degree())
        in_degree = dict(G.in_degree())
        out_degree = dict(G.out_degree())

        return {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "avg_degree": sum(degree.values()) / max(len(degree), 1),
            "density": nx.density(G),
            "is_connected": nx.is_weakly_connected(G) if G.number_of_nodes() > 1 else True,
            "components": nx.number_weakly_connected_components(G),
            "top_by_out_degree": sorted(out_degree.items(), key=lambda x: x[1], reverse=True)[:5],
        }

    def recommendations_for_goal(self, goal_id: str) -> list[dict]:
        """Рекомендации: какие сделки/пакеты УСИЛИТ цель (через граф)."""
        goal_key = f"goal:{goal_id}"
        if goal_key not in self.G:
            return []

        recs = []
        # Найти все deals/tasks connected to this goal
        for pred, _, data in self.G.in_edges(goal_key, data=True):
            pred_type = pred.split(":")[0]
            if pred_type in ("deal", "task"):
                recs.append({
                    "source_type": pred_type,
                    "source_id": ":".join(pred.split(":")[1:]),
                    "title": self.G.nodes[pred].get("title", ""),
                    "connection": f"{pred_type} → goal via {data.get('edge_type', '?')}",
                    "relevance": data.get("weight", 1.0),
                })
        return recs


# ─── Singleton ────────────────────────────────────────────────────

engine = GraphEngine()
