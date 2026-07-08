#!/usr/bin/env python3
"""
AgroPILOT BFF — FastAPI backend for object-centric AI workspace.
ТЗ §5.6: auth + CRUD + конверт/коды ошибок.
Port: 5556 (dev), 5555 (prod after migration).
"""

import os
import uuid
import json
import logging
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional, Any
from contextlib import asynccontextmanager
from decimal import Decimal

import jwt
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from fastapi import FastAPI, Request, Depends, HTTPException, Query, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


class AggJSONEncoder(json.JSONEncoder):
    """Handle UUID, datetime, date, Decimal, bytes, Enum for JSON responses."""
    def default(self, o):
        if isinstance(o, uuid.UUID):
            return str(o)
        if isinstance(o, datetime):
            return o.isoformat()
        from datetime import date as _date, timedelta as _td
        if isinstance(o, _date):
            return o.isoformat()
        if isinstance(o, _td):
            return str(o)
        if isinstance(o, Decimal):
            return float(o)
        if isinstance(o, bytes):
            return o.decode("utf-8", errors="replace")
        if isinstance(o, set):
            return list(o)
        if isinstance(o, Enum):
            return o.value
        return super().default(o)


def _json_response(data: Any, status_code: int = 200) -> JSONResponse:
    """Serialize with AggJSONEncoder."""
    return JSONResponse(
        status_code=status_code,
        content=json.loads(json.dumps(data, cls=AggJSONEncoder)),
    )


def _serialize_row(row) -> dict:
    """Convert psycopg row to plain dict with str UUIDs."""
    if isinstance(row, dict):
        return {k: str(v) if isinstance(v, uuid.UUID) else v for k, v in row.items()}
    # Tuple from cursor without dict_row — can't recover column names
    # This shouldn't happen if all cursors use dict_row
    return row

# ─── Config ───────────────────────────────────────────────────────
DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://gbrain:secure_password_123@localhost:5432/agropilot"
)
JWT_SECRET = os.environ.get("JWT_SECRET", "agropilot-jwt-secret-change-in-prod")
JWT_ALGORITHM = "HS256"
ACCESS_TTL = 30 * 60          # 30 min
REFRESH_TTL = 30 * 24 * 3600  # 30 days
PORT = int(os.environ.get("BFF_PORT", 5555))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

# ─── Token blacklist (logout) ─────────────────────────────────────
_token_blacklist: set[str] = set()  # jti of revoked tokens

# ─── Idempotency store (§5.6) ───────────────────────────────────
# In-memory TTL cache for Idempotency-Key dedup (24h TTL)
_idempotency_store: dict[str, tuple[float, dict]] = {}  # key → (timestamp, response)
_IDEMPOTENCY_TTL = 86400  # 24 hours

# ─── Accept-Language (§5.6) ──────────────────────────────────────
_SUPPORTED_LANGS = {"ru", "en"}
_DEFAULT_LANG = "ru"


# TASK-003: PII masking utility
import re as _re

def mask_phone(phone: str) -> str:
    """Маскировать телефон: +7 978 555-12-34 → +7 978 5**-**-34"""
    if not phone:
        return phone
    return _re.sub(r'(\+?\d{1,3}\s?\d{3}\s?\d)(\d{2})(-?\d{2})(-?\d{2})', r'\1**-**-\4', phone)

def mask_name(name: str) -> str:
    """Маскировать имя: Александр Морозов → А. М***"""
    if not name:
        return name
    parts = name.strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1][0]}***"
    return f"{name[0]}***"

def mask_pii(data: dict, visible: bool = True) -> dict:
    """Применить маскирование PII к словарю.
    visible=True  → данные в открытом виде (роль ТЕХДИРЕКТОР)
    visible=False → данные замаскированы (будущие роли без PII-доступа)
    """
    if visible:
        return data
    result = dict(data)
    if result.get("phone"):
        result["phone"] = mask_phone(result["phone"])
    if result.get("name"):
        result["name"] = mask_name(result["name"])
    if result.get("content"):
        # Маскировать телефоны внутри текстовых сообщений
        result["content"] = _re.sub(
            r'(\+?\d[\d\s\-]{8,14}\d)',
            lambda m: mask_phone(m.group(0)),
            result["content"]
        )
    result["_pii_masked"] = True
    return result

# Определить уровень видимости PII для пользователя
# Сейчас: ТЕХДИРЕКТОР (can_confirm=True) видит всё
# Будущие роли: Менеджер/Исполнитель — будут видеть замаскированные данные
def pii_visible(user) -> bool:
    """True = PII открыты, False = PII замаскированы."""
    return user.can_confirm  # только ТЕХДИРЕКТОР видит полные данные

def _get_lang(request: Request | None = None) -> str:
    """Extract language from Accept-Language header."""
    if not request:
        return _DEFAULT_LANG
    al = request.headers.get("accept-language", "")
    for lang in _SUPPORTED_LANGS:
        if lang in al.lower():
            return lang
    return _DEFAULT_LANG


def _idempotency_check(key: str) -> dict | None:
    """Check if key was seen before. Returns cached response or None."""
    import time
    now = time.time()
    # Cleanup expired entries (simple GC)
    expired = [k for k, (ts, _) in _idempotency_store.items() if now - ts > _IDEMPOTENCY_TTL]
    for k in expired:
        del _idempotency_store[k]
    if key in _idempotency_store:
        return _idempotency_store[key][1]
    return None


def _idempotency_save(key: str, response: dict):
    """Cache response for idempotency key."""
    import time
    _idempotency_store[key] = (time.time(), response)


def _token_jti(token: str) -> str | None:
    """Extract jti from token without verification."""
    try:
        payload = jwt.decode(token, options={"verify_signature": False})
        return payload.get("jti")
    except jwt.InvalidTokenError:
        return None

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("agropilot-bff")

from grif_guard import GrifGuard, PrivacyLevel
from search_engine import build_search_query, build_fallback_query
from bulk_engine import BulkEngine
from ai_engine import AIEngine
from llm_client import llm


# ─── Chat history (in-memory, per entity:item_id) ────────────────
_chat_history: dict[str, list[dict]] = {}  # key = "entity:item_id"
_CHAT_MAX_HISTORY = 20  # последних сообщений в контексте


def _chat_key(entity: str, item_id: str) -> str:
    return f"{entity}:{item_id}"


def _get_chat_history(entity: str, item_id: str) -> list[dict]:
    return _chat_history.get(_chat_key(entity, item_id), [])


def _append_chat(entity: str, item_id: str, role: str, content: str):
    key = _chat_key(entity, item_id)
    if key not in _chat_history:
        _chat_history[key] = []
    _chat_history[key].append({"role": role, "content": content})
    # Храним только последние N сообщений
    if len(_chat_history[key]) > _CHAT_MAX_HISTORY:
        _chat_history[key] = _chat_history[key][-_CHAT_MAX_HISTORY:]


class ReportIngestRequest(BaseModel):
    source_type: str = Field(..., pattern="^(text|voice|photo)$")
    content: str = Field(..., min_length=1, max_length=50000)
    linked_type: str = Field(..., pattern="^(deal|task|goal)$")
    linked_id: str = Field(...)


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=10000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=50)
    lang: str = Field(default="ru", pattern="^(ru|en)$")


# ─── DB Pool ──────────────────────────────────────────────────────
pool: Optional[AsyncConnectionPool] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global pool
    pool = AsyncConnectionPool(DB_URL, min_size=2, max_size=10, kwargs={"row_factory": dict_row})
    log.info("DB pool started")

    # Init grif guard
    global grif_guard
    grif_guard = GrifGuard(pool)

    # Init AI engine
    global ai_engine
    ai_engine = AIEngine(pool)
    log.info("AI engine started")

    yield
    await pool.close()
    await llm.close()
    log.info("DB pool closed")


grif_guard: GrifGuard | None = None
ai_engine: AIEngine | None = None


app = FastAPI(title="AgroPILOT BFF", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Helpers ───────────────────────────────────────────────────────


def _request_id() -> str:
    return str(uuid.uuid4())


def _ok(data: Any, request_id: str, **meta_extra) -> JSONResponse:
    meta = {"request_id": request_id}
    meta.update(meta_extra)
    return _json_response({"ok": True, "data": data, "meta": meta})


def _err(code: str, message: str, field: str | None = None, request_id: str = "") -> dict:
    e = {"code": code, "message": message, "request_id": request_id}
    if field:
        e["field"] = field
    return {"ok": False, "error": e}


def _err_response(code: str, message: str, field: str | None = None, request_id: str = "") -> JSONResponse:
    return _json_response(_err(code, message, field, request_id), status_code=_http_for_code(code))


def _http_for_code(code: str) -> int:
    return {
        "VALIDATION_ERROR": 400,
        "UNAUTHORIZED": 401,
        "FORBIDDEN": 403,
        "NOT_FOUND": 404,
        "CONFLICT": 409,
        "PRIVACY_VIOLATION": 422,
        "RATE_LIMITED": 429,
        "INTERNAL": 500,
    }.get(code, 500)


# ─── Auth ──────────────────────────────────────────────────────────


class User(BaseModel):
    user_id: str
    name: str
    role: str
    lang: str = "ru"
    can_confirm: bool = False


def create_token(user: User, ttl: int) -> str:
    payload = {
        "user_id": user.user_id,
        "name": user.name,
        "role": user.role,
        "lang": user.lang,
        "can_confirm": user.can_confirm,
        "jti": str(uuid.uuid4()),
        "exp": datetime.now(timezone.utc) + timedelta(seconds=ttl),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


async def current_user(authorization: str | None = Header(default=None)) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="Missing bearer token")
    try:
        payload = jwt.decode(authorization[7:], JWT_SECRET, algorithms=[JWT_ALGORITHM])
        # Check blacklist
        if payload.get("jti") in _token_blacklist:
            raise HTTPException(401, detail="Token revoked")
        return User(
            user_id=payload["user_id"],
            name=payload.get("name", "unknown"),
            role=payload.get("role", "viewer"),
            lang=payload.get("lang", "ru"),
            can_confirm=payload.get("can_confirm", False),
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, detail="Invalid token")


async def get_conn():
    async with pool.connection() as conn:
        yield conn


def require_confirm(user: User = Depends(current_user)) -> User:
    """Dependency: requires admin CONFIRM privilege (ТЗ §2.3 vs §4.4)."""
    if not user.can_confirm:
        raise HTTPException(403, detail={
            "code": "FORBIDDEN",
            "message": "Admin CONFIRM required for this action",
        })
    return user


# ─── Error handler ─────────────────────────────────────────────────


@app.exception_handler(HTTPException)
async def http_exc_handler(request: Request, exc: HTTPException):
    rid = request.state.request_id if hasattr(request.state, "request_id") else ""
    body = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    return JSONResponse(
        status_code=exc.status_code,
        content={"ok": False, "error": {**body, "request_id": rid}},
    )


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    rid = request.headers.get("X-Request-Id", str(uuid.uuid4()))
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["X-Request-Id"] = rid
    return response


# ─── Health ────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok", "service": "agropilot-bff", "version": "0.2.0"}


@app.get("/api/v1/health")
async def api_health():
    """Detailed health check with DB connectivity and component status."""
    db_status = "ok"
    try:
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
    except Exception as e:
        db_status = f"error: {str(e)[:100]}"
    return {
        "status": "ok" if db_status == "ok" else "degraded",
        "service": "agropilot-bff",
        "version": "0.2.0",
        "components": {
            "database": db_status,
            "api": "ok",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/status")
async def api_status():
    """Public status endpoint (no auth required)."""
    return {
        "service": "agropilot-bff",
        "version": "0.2.0",
        "status": "operational",
    }


# ─── Auth endpoints ────────────────────────────────────────────────


class LoginRequest(BaseModel):
    login: str
    password: str


@app.post("/api/v1/auth/login")
async def login(body: LoginRequest):
    """Check credentials against team table (name as login, simplified for P0)."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, name, role, can_confirm FROM agropilot.team WHERE name = %s",
                (body.login,),
            )
            row = await cur.fetchone()
    if not row:
        return _err_response("UNAUTHORIZED", "Invalid credentials")
    user = User(
        user_id=str(row["id"]),
        name=row["name"],
        role=row["role"],
        can_confirm=row["can_confirm"],
    )
    access = create_token(user, ACCESS_TTL)
    refresh_tok = create_token(user, REFRESH_TTL)
    return _ok(
        {
            "access_token": access,
            "refresh_token": refresh_tok,
            "user": user.model_dump(),
            "expires_in": ACCESS_TTL,
        },
        _request_id(),
    )


@app.post("/api/v1/auth/refresh")
async def refresh(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        return _err_response("UNAUTHORIZED", "Missing refresh token")
    try:
        payload = jwt.decode(authorization[7:], JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user = User(
            user_id=payload["user_id"],
            name=payload.get("name", "unknown"),
            role=payload.get("role", "viewer"),
            lang=payload.get("lang", "ru"),
            can_confirm=payload.get("can_confirm", False),
        )
        # Check if refresh token is blacklisted
        if payload.get("jti") in _token_blacklist:
            return _err_response("UNAUTHORIZED", "Token revoked")
        # Rotate: blacklist old refresh, issue new pair
        if payload.get("jti"):
            _token_blacklist.add(payload["jti"])
        new_user = User(
            user_id=payload["user_id"],
            name=payload.get("name", "unknown"),
            role=payload.get("role", "viewer"),
            lang=payload.get("lang", "ru"),
            can_confirm=payload.get("can_confirm", False),
        )
        new_access = create_token(new_user, ACCESS_TTL)
        new_refresh = create_token(new_user, REFRESH_TTL)
        return _ok({"access_token": new_access, "refresh_token": new_refresh, "expires_in": ACCESS_TTL}, _request_id())
    except jwt.InvalidTokenError:
        return _err_response("UNAUTHORIZED", "Invalid refresh token")


@app.post("/api/v1/auth/logout")
async def logout(authorization: str | None = Header(default=None)):
    """Revoke current access token (add jti to blacklist)."""
    if not authorization or not authorization.startswith("Bearer "):
        return _err_response("UNAUTHORIZED", "Missing bearer token")
    jti = _token_jti(authorization[7:])
    if jti:
        _token_blacklist.add(jti)
    return _ok({"message": "logged out"}, _request_id())


# ─── Audit helper ──────────────────────────────────────────────────


async def write_audit(conn, actor: str, action: str, table: str, record_id: str,
                      before: dict | None = None, after: dict | None = None,
                      grif_redact: bool = False):
    """Write audit entry. If grif_redact=True, sensitive fields are masked."""
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        from datetime import date as _date
        if isinstance(obj, _date) and not isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return float(obj)
        return obj

    # Grif guard: classify and redact if needed
    privacy = "public"
    summary = None
    if grif_redact and after:
        level = grif_guard.classify(after)
        if level.value == PrivacyLevel.GRIF.value:
            privacy = "grif"
            after = grif_guard.redact(after)
            summary = f"GRIF {action} on {table}:{record_id[:8]}"
        else:
            summary = f"{action} on {table}:{record_id[:8]}"
    elif after:
        summary = f"{action} on {table}:{record_id[:8]}"

    # Clean before if provided
    if before and grif_redact:
        if grif_guard.classify(before) == PrivacyLevel.GRIF:
            before = grif_guard.redact(before)

    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            """INSERT INTO agropilot.audit_log
               (actor, action, table_name, record_id, before_val, after_val, privacy, summary, ts)
               VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)""",
            (actor, action, table, record_id,
             psycopg.types.json.Json(_clean(before)) if before else None,
             psycopg.types.json.Json(_clean(after)) if after else None,
             privacy, summary, datetime.now(timezone.utc)),
        )


# ─── Generic CRUD router factory ───────────────────────────────────

# Entity config: table name, allowed filters, sortable fields
ENTITIES: dict[str, dict] = {
    "goals": {
        "table": "goals",
        "filters": ["industry", "status", "period", "signal"],
        "search_fields": ["title", "description"],
    },
    "deals": {
        "table": "deals",
        "filters": ["stage", "funnel_substage", "industry", "need_type",
                     "owner_sales", "owner_eng", "signal", "needs_review", "client_id"],
        "search_fields": ["name", "region", "culture"],
    },
    "packages": {
        "table": "packages",
        "filters": ["type", "industry", "status"],
        "search_fields": ["title"],
    },
    "content": {
        "table": "content",
        "filters": ["channel", "status"],
        "search_fields": ["title"],
    },
    "tasks": {
        "table": "tasks",
        "filters": ["status", "priority", "assignee", "source", "parent_type"],
        "search_fields": ["title"],
    },
    "artifacts": {
        "table": "artifacts",
        "filters": ["kind", "status"],
        "search_fields": ["blob_uri"],
    },
    "sources": {
        "table": "sources",
        "filters": ["type", "active", "added_by"],
        "search_fields": ["name", "url"],
    },
    "reports": {
        "table": "reports",
        "filters": ["source_type", "author"],
        "search_fields": ["summary"],
    },
    "team": {
        "table": "team",
        "filters": ["role"],
        "search_fields": ["name", "role"],
        "soft_delete": False,
    },
        "clients": {"table": "clients", "filters": ["industry", "region"], "search_fields": ["name", "company", "phone"]},
}


def _make_list_handler(table: str, filters: list[str], search_fields: list[str]):
    """Factory: returns a list handler with filter params captured via closure."""
    async def handler(
        request: Request,
        page: int = Query(1, ge=1),
        page_size: int = Query(50, ge=1, le=200),
        sort: str = Query("created_at"),
        q: str | None = None,
        archived: bool = False,
        user: User = Depends(current_user),
    ):
        rid = _request_id()
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                # Check if table supports soft delete
                has_archived = table not in ("team",)
                where = ["archived_at IS NOT NULL" if archived else "archived_at IS NULL"] if has_archived else ["true"]
                params: list = []
                qp = request.query_params
                for f in filters:
                    val = qp.get(f)
                    if val is not None:
                        where.append(f"{table}.{f} = %s")
                        params.append(val)
                if q:
                    sf_conds = " OR ".join(f"{table}.{sf}::text ILIKE %s" for sf in search_fields)
                    where.append(f"({sf_conds})")
                    params.extend([f"%{q}%"] * len(search_fields))
                sort_dir = "DESC" if sort.startswith("-") else "ASC"
                sort_col = sort.lstrip("-")
                allowed = {"created_at", "updated_at", "title", "name", "status", "stage", "priority", "due_at"}
                if sort_col not in allowed:
                    sort_col = "created_at"
                count_sql = f"SELECT COUNT(*) FROM agropilot.{table} WHERE " + " AND ".join(where)
                await cur.execute(count_sql, params)
                total = (await cur.fetchone())["count"]
                offset = (page - 1) * page_size
                data_sql = (f"SELECT * FROM agropilot.{table} WHERE " + " AND ".join(where)
                            + f" ORDER BY {table}.{sort_col} {sort_dir} LIMIT %s OFFSET %s")
                await cur.execute(data_sql, params + [page_size, offset])
                rows = await cur.fetchall()
        return _ok([_serialize_row(r) for r in rows], rid, page=page, page_size=page_size, total=total)
    return handler


def register_crud(entity: str, cfg: dict):
    table = cfg["table"]
    filters = cfg["filters"]
    search_fields = cfg["search_fields"]

    # ── LIST ──
    list_handler = _make_list_handler(table, filters, search_fields)
    app.get(f"/api/v1/{entity}", tags=[entity])(list_handler)

    # ── GET ONE ──
    @app.get(f"/api/v1/{entity}/{{item_id}}", tags=[entity])
    async def get_one(item_id: str, user: User = Depends(current_user)):
        rid = _request_id()
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"SELECT * FROM agropilot.{table} WHERE id = %s", (item_id,)
                )
                row = await cur.fetchone()
        if not row:
            return _err_response("NOT_FOUND", f"{entity} not found", request_id=rid)
        return _ok(_serialize_row(row), rid)

    # ── CREATE ──
    @app.post(f"/api/v1/{entity}", status_code=201, tags=[entity])
    async def create(item: dict, request: Request, user: User = Depends(current_user)):
        rid = _request_id()
        item_id = str(uuid.uuid4())
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                # Get columns from request body + defaults
                cols = list(item.keys())
                all_cols = ["id", "created_by", "created_at", "updated_at"] + cols
                vals = [item_id, user.user_id, datetime.now(timezone.utc), datetime.now(timezone.utc)]
                for c in cols:
                    v = item[c]
                    # Auto-serialize dict/list to JSON for jsonb columns
                    if isinstance(v, (dict, list)):
                        v = json.dumps(v, ensure_ascii=False, cls=AggJSONEncoder)
                    vals.append(v)
                placeholders = ", ".join(["%s"] * len(all_cols))
                col_names = ", ".join(all_cols)
                await cur.execute(
                    f"INSERT INTO agropilot.{table} ({col_names}) VALUES ({placeholders}) RETURNING *",
                    vals,
                )
                row = await cur.fetchone()
                await write_audit(conn, f"human:{user.user_id}", "create", table, item_id,
                                  after=_serialize_row(row), grif_redact=True)
                await conn.commit()
        # Auto-sync to graph (P1.1)
        try:
            node_type = GraphNodeType(entity.rstrip('s'))
            graph_engine._add_node(node_type, _serialize_row(row), None)
        except Exception:
            pass  # graph sync is best-effort
        return _ok(_serialize_row(row), rid)

    # ── UPDATE ──
    @app.patch(f"/api/v1/{entity}/{{item_id}}", tags=[entity])
    async def update(item_id: str, body: dict, request: Request,
                     user: User = Depends(current_user)):
        rid = _request_id()
        if not body:
            return _err_response("VALIDATION_ERROR", "Empty body", request_id=rid)

        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"SELECT * FROM agropilot.{table} WHERE id = %s", (item_id,)
                )
                old = await cur.fetchone()
                if not old:
                    return _err_response("NOT_FOUND", f"{entity} not found", request_id=rid)

                # optimistic lock
                if "updated_at" in body and body["updated_at"] != str(old.get("updated_at")):
                    return _err_response(
                        "CONFLICT", "Version conflict: stale updated_at",
                        field="updated_at", request_id=rid
                    )

                # build SET
                sets = []
                vals = []
                for k, v in body.items():
                    if k in ("id", "created_at", "created_by"):
                        continue
                    sets.append(f"{k} = %s")
                    if isinstance(v, (dict, list)):
                        vals.append(json.dumps(v, ensure_ascii=False, cls=AggJSONEncoder))
                    else:
                        vals.append(v)
                vals.append(item_id)

                await cur.execute(
                    f"UPDATE agropilot.{table} SET {', '.join(sets)} WHERE id = %s RETURNING *",
                    vals,
                )
                new_row = await cur.fetchone()
                await write_audit(conn, f"human:{user.user_id}", "update", table, item_id,
                                  before=_serialize_row(old), after=_serialize_row(new_row), grif_redact=True)
                await conn.commit()
        return _ok(_serialize_row(new_row), rid)

    # ── DELETE (soft) ──
    @app.delete(f"/api/v1/{entity}/{{item_id}}", tags=[entity])
    async def delete(item_id: str, user: User = Depends(current_user)):
        rid = _request_id()
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"UPDATE agropilot.{table} SET archived_at = %s WHERE id = %s RETURNING id, archived_at",
                    (datetime.now(timezone.utc), item_id),
                )
                row = await cur.fetchone()
                if not row:
                    return _err_response("NOT_FOUND", f"{entity} not found", request_id=rid)
                await write_audit(conn, f"human:{user.user_id}", "delete", table, item_id, grif_redact=True)
                await conn.commit()
        return _ok(_serialize_row(row), rid)

    # ── ACTIVITY ──
    @app.get(f"/api/v1/{entity}/{{item_id}}/activity", tags=[entity])
    async def activity(item_id: str, limit: int = Query(8, ge=1, le=50),
                       user: User = Depends(current_user)):
        rid = _request_id()
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT * FROM agropilot.audit_log
                       WHERE table_name = %s AND record_id = %s
                       ORDER BY ts DESC LIMIT %s""",
                    (table, item_id, limit),
                )
                rows = await cur.fetchall()
        return _ok([_serialize_row(r) for r in rows], rid)


# Register all 8 entities
for _ent, _cfg in ENTITIES.items():
    register_crud(_ent, _cfg)


# ─── AI stubs (P0.3 placeholder) ──────────────────────────────────



# ─── AI Functions (§4.1) ────────────────────────────────────────

@app.post("/api/v1/deals/{deal_id}/ai/enrich")
async def deal_ai_enrich(deal_id: str, user: User = Depends(current_user)):
    """§4.1 Обогащение карточки сделки (§6.7 п.3: fallback при ошибке LLM → HINT)."""
    rid = _request_id()
    try:
        result = await error_handler.execute_with_fallback(
            lambda: ai_engine.deal_enrich(deal_id, user_id=user.user_id),
            "enrich",
            original_grade="AUTO",
        )
        if result.success:
            return _ok(result.data, rid)
        else:
            # Fallback: вернуть degraded response с downgraded grade
            return JSONResponse(
                status_code=200,
                content={"ok": True, "data": result.data, "_warning": result.error.user_message if result.error else None, "request_id": rid})
    except Exception as e:
        log.error("deal_enrich failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/deals/{deal_id}/ai/score")
async def deal_ai_score(deal_id: str, user=Depends(current_user)):
    """§4.1 Скоринг сделки: budget_fit, need_clarity, decision_speed, competition, total."""
    rid = _request_id()
    try:
        result = await ai_engine.deal_score(deal_id, user_id=user.user_id)
        return _ok(result, rid)
    except Exception as e:
        log.error("deal_score failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/deals/{deal_id}/ai/followup")
async def deal_ai_followup(deal_id: str, user=Depends(current_user)):
    """§4.1 Рекомендация следующего шага по сделке."""
    rid = _request_id()
    try:
        result = await ai_engine.deal_followup(deal_id, user_id=user.user_id)
        return _ok(result, rid)
    except Exception as e:
        log.error("deal_followup failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


# --- Stubs for P0.2 (next steps) ---

AI_P02 = {"status": "pending", "eta": "P0.2"}


@app.post("/api/v1/deals/{deal_id}/ai/generate-kp")
async def deal_ai_kp(deal_id: str, user=Depends(current_user)):
    """§4.1 Генерация КП по данным сделки."""
    rid = _request_id()
    try:
        result = await ai_engine.deal_generate_kp(deal_id, user_id=user.user_id)
        return _ok(result, rid)
    except Exception as e:
        log.error("deal_generate_kp failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})

@app.post("/api/v1/deals/{deal_id}/ai/generate-contract")
async def deal_ai_contract(deal_id: str, user=Depends(current_user)):
    """§4.1 Генерация договора по данным сделки (grif)."""
    rid = _request_id()
    try:
        result = await ai_engine.deal_generate_contract(deal_id, user_id=user.user_id)
        return _ok(result, rid)
    except Exception as e:
        log.error("deal_generate_contract failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})

@app.post("/api/v1/deals/{deal_id}/ai/ingest-report")
async def deal_ai_ingest(deal_id: str, body: ReportIngestRequest | None = None, user=Depends(current_user)):
    """§4.1 Ingest отчёта по сделке."""
    rid = _request_id()
    try:
        if body is None:
            body = ReportIngestRequest(source_type="text", content="", linked_type="deal", linked_id=deal_id)
        result = await ai_engine.report_ingest(
            source_type=body.source_type, content=body.content,
            linked_type="deal", linked_id=deal_id,
            user_id=user.user_id,
        )
        return _ok(result, rid)
    except Exception as e:
        log.error("deal_ai_ingest failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/packages/{pkg_id}/ai/case-to-landing")
async def package_case_to_landing(pkg_id: str, user=Depends(current_user)):
    """§4.2: Кейс → черновик лендинга."""
    rid = _request_id()
    try:
        result = await ai_engine.case_to_landing(pkg_id, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/content/{content_id}/ai/draft")
async def content_ai_draft(content_id: str, user=Depends(current_user)):
    """§4.2: Генерация черновика материала."""
    rid = _request_id()
    try:
        result = await ai_engine.content_draft(content_id, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/content/{content_id}/ai/trends")
async def content_ai_trends(content_id: str, user=Depends(current_user)):
    """§4.2: Анализ трендов для контента."""
    rid = _request_id()
    try:
        result = await ai_engine.content_trends(content_id, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/content/{content_id}/ai/repurpose")
async def content_ai_repurpose(content_id: str, user=Depends(current_user)):
    """§4.2: Перепаковка контента под разные каналы."""
    rid = _request_id()
    try:
        result = await ai_engine.content_repurpose(content_id, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/artifacts/{art_id}/ai/new-version")
async def artifact_ai_new_version(art_id: str, user=Depends(current_user)):
    """§4.3: Новая версия артефакта с улучшениями."""
    rid = _request_id()
    try:
        result = await ai_engine.artifact_new_version(art_id, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.get("/api/v1/artifacts/{art_id}/versions")
async def artifact_versions(art_id: str, user: User = Depends(current_user)):
    """§5.3: Version chain for an artifact (parent_artifact lineage)."""
    rid = _request_id()
    versions = []
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            current_id = art_id
            visited = set()
            while current_id and current_id not in visited:
                visited.add(current_id)
                await cur.execute(
                    """SELECT id, kind, version, parent_artifact, status, created_at, created_by
                       FROM agropilot.artifacts WHERE id = %s""",
                    (current_id,))
                row = await cur.fetchone()
                if not row:
                    break
                versions.append(_serialize_row(row))
                current_id = row.get("parent_artifact")

            await cur.execute(
                """SELECT id, kind, version, parent_artifact, status, created_at, created_by
                   FROM agropilot.artifacts WHERE parent_artifact = %s ORDER BY created_at DESC""",
                (art_id,))
            children = [_serialize_row(r) for r in await cur.fetchall()]

    return _ok({"lineage": versions, "children": children, "root": versions[-1]["id"] if versions else art_id}, rid)


@app.post("/api/v1/reports/ai/ingest")
async def report_ingest_endpoint(body: ReportIngestRequest, user=Depends(current_user)):
    """§4.1 INGEST: любой контент → структурированный отчёт."""
    rid = _request_id()
    try:
        result = await ai_engine.report_ingest(
            source_type=body.source_type, content=body.content,
            linked_type=body.linked_type, linked_id=body.linked_id,
            user_id=user.user_id,
        )
        return _ok(result, rid)
    except Exception as e:
        log.error("report_ingest failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/telegram/ingest")
async def telegram_ingest(body: dict, user: User = Depends(current_user)):
    """§5.2: Telegram INGEST — голос/текст/фото со объекта → структурированный отчёт."""
    rid = _request_id()
    text = body.get("text", "")
    voice_url = body.get("voice_url", "")
    photo_url = body.get("photo_url", "")
    linked_type = body.get("linked_type", "deal")
    linked_id = body.get("linked_id", "")
    source_type = "text"
    content = text

    if not linked_id:
        return _err_response("VALIDATION_ERROR", "linked_id is required", request_id=rid)

    # Если голос — запускаем STT
    if voice_url and not text:
        try:
            import subprocess
            # Скачиваем аудио
            audio_path = f"/tmp/agropilot/voice_{rid}.ogg"
            subprocess.run(["curl", "-sL", "-o", audio_path, voice_url], timeout=30, check=True)
            # STT через whisper
            stt_result = subprocess.run(
                ["python3", "/root/.openclaw/workspace/skills/whisper-stt/scripts/transcribe.py", audio_path],
                capture_output=True, text=True, timeout=60)
            if stt_result.returncode == 0:
                content = stt_result.stdout.strip()
                source_type = "voice"
            else:
                content = f"[STT failed: {stt_result.stderr[:100]}]"
                source_type = "voice_error"
        except Exception as e:
            content = f"[STT error: {str(e)[:100]}]"
            source_type = "voice_error"

    # Если фото — добавляем описание
    if photo_url:
        content += f"\n[Фото: {photo_url}]"
        if source_type == "text":
            source_type = "photo"

    if not content.strip():
        return _err_response("VALIDATION_ERROR", "No content provided (text/voice/photo)", request_id=rid)

    # Вызываем report_ingest
    try:
        result = await ai_engine.report_ingest(
            source_type=source_type, content=content,
            linked_type=linked_type, linked_id=linked_id, user_id=user.name)
                # TASK-003: маскировать PII в ответе если нет полного доступа
        if not pii_visible(user) and isinstance(result, dict):
            result = mask_pii(result, visible=False)
        return _ok(result, rid)
    except Exception as e:
        log.error("telegram_ingest failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


# ─── Orchestrator ПЕТРУШКА ────────────────────────────────────────

@app.get("/api/v1/orchestrator/digest")
async def orchestrator_digest(
    scope: str = Query("day", pattern="^(day|week|month|quarter)$"),
    user: User = Depends(current_user),
):
    """Daily digest: pre-computed if available, else live (ТЗ §6.2)."""
    rid = _request_id()

    # Try cache first
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT data, computed_at FROM agropilot.digest_cache
                   WHERE scope = %s AND valid_until > now()""",
                (scope,),
            )
            cached = await cur.fetchone()

    if cached:
        row = _serialize_row(cached)
        digest_data = row.get("data", {})
        if isinstance(digest_data, str):
            import json as _json
            digest_data = _json.loads(digest_data)
        digest_data["_source"] = "cache"
        digest_data["_cached_at"] = row.get("computed_at")
        return _ok(digest_data, rid)

    # Fallback: live compute
    result = await _compute_digest_live(scope, rid)
    return result


async def _compute_digest_live(scope: str, rid: str):
    """Live digest computation (fallback when cache miss)."""
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT id, name, stage, last_activity_at, signal
                   FROM agropilot.deals
                   WHERE archived_at IS NULL
                     AND last_activity_at < now() - make_interval(days => 7)
                   ORDER BY last_activity_at ASC LIMIT 10"""
            )
            stale_deals = [_serialize_row(r) for r in await cur.fetchall()]

            await cur.execute(
                """SELECT id, title, assignee, due_at, status
                   FROM agropilot.tasks
                   WHERE archived_at IS NULL
                     AND status NOT IN ('done')
                     AND due_at < now()
                   ORDER BY due_at ASC LIMIT 10"""
            )
            overdue_tasks = [_serialize_row(r) for r in await cur.fetchall()]

            await cur.execute(
                """SELECT id, title, status, signal, metric, period_start, period_end
                   FROM agropilot.goals
                   WHERE archived_at IS NULL ORDER BY created_at DESC LIMIT 10"""
            )
            goal_rows = [_serialize_row(r) for r in await cur.fetchall()]
            goal_analyses = goal_engine.analyze_batch(goal_rows)
            behind_goals = [g for g in goal_analyses if g.is_behind]
            goals = [
                {
                    "id": g.goal_id,
                    "title": g.title,
                    "status": g.status.value,
                    "signal": g.signal.value,
                    "progress_pct": g.progress_pct,
                    "time_elapsed_pct": g.time_elapsed_pct,
                    "gap_pp": g.gap_pp,
                    "recommendation": g.recommendation,
                }
                for g in goal_analyses
            ]

    return _ok(
        {
            "scope": scope,
            "_source": "live",
            "signals": {
                "stale_deals": len(stale_deals),
                "overdue_tasks": len(overdue_tasks),
                "active_goals": len(goals),
            },
            "red_flags": [
                *[
                    {"type": "stale_deal", "deal_id": d["id"], "name": d["name"],
                     "days_inactive": (datetime.now(timezone.utc) - d["last_activity_at"]).days}
                    for d in stale_deals
                ],
                *[
                    {"type": "overdue_task", "task_id": t["id"], "title": t["title"],
                     "due_at": str(t["due_at"])}
                    for t in overdue_tasks
                ],
                *[
                    {"type": "goal_behind", "goal_id": g.goal_id, "title": g.title,
                     "gap_pp": g.gap_pp, "recommendation": g.recommendation}
                    for g in behind_goals
                ],
            ],
            "recommendations": [],
            "goals": goals[:3],
        },
        rid,
    )


@app.get("/api/v1/orchestrator/context")
async def orchestrator_context(route: str | None = None, user: User = Depends(current_user)):
    """§6.2.4: Контекст ПЕТРУШКИ по объекту/route."""
    rid = _request_id()
    context = {"route": route, "object": None, "suggestions": [], "reply": ""}

    if not route:
        return _ok(context, rid)

    # Парсим route: /deal/UUID, /task/UUID, /goal/UUID и т.д.
    import re
    m = re.match(r'^/(\w+)/(?:([\w-]+))?$', route)
    if not m:
        return _ok(context, rid)

    entity_type, item_id = m.group(1), m.group(2)
    entity_map = {"deal": "deals", "task": "tasks", "goal": "goals",
                  "project": "packages", "package": "packages",
                  "content": "content", "client": "deals"}
    table = entity_map.get(entity_type)
    if not table or not item_id:
        return _ok(context, rid)

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            if table == "deals":
                await cur.execute("SELECT id, name, stage, signal FROM agropilot.deals WHERE id = %s", (item_id,))
            elif table == "tasks":
                await cur.execute("SELECT id, title, status, priority FROM agropilot.tasks WHERE id = %s", (item_id,))
            elif table == "goals":
                await cur.execute("SELECT id, title, status, signal FROM agropilot.goals WHERE id = %s", (item_id,))
            elif table == "packages":
                await cur.execute("SELECT id, title, type, status FROM agropilot.packages WHERE id = %s", (item_id,))
            elif table == "content":
                await cur.execute("SELECT id, title, channel, status FROM agropilot.content WHERE id = %s", (item_id,))
            else:
                return _ok(context, rid)
            obj = await cur.fetchone()

    if obj:
        obj = _serialize_row(obj)
        context["object"] = obj
        # Генерируем контекстные подсказки
        if entity_type == "deal":
            context["suggestions"] = ["enrich", "score", "followup", "generate-kp", "generate-contract"]
            context["reply"] = f"Сделка «{obj.get('name', '')}» — стадия {obj.get('stage', '?')}"
        elif entity_type == "task":
            context["suggestions"] = ["chat"]
            context["reply"] = f"Задача «{obj.get('title', '')}» — статус {obj.get('status', '?')}"
        elif entity_type == "goal":
            context["suggestions"] = ["goal-review", "chat"]
            context["reply"] = f"Цель «{obj.get('title', '')}» — сигнал {obj.get('signal', '?')}"
        elif entity_type == "package":
            context["suggestions"] = ["case-to-landing"]
            context["reply"] = f"Упаковка «{obj.get('title', '')}»"
        elif entity_type == "content":
            context["suggestions"] = ["draft", "trends", "repurpose"]
            context["reply"] = f"Контент «{obj.get('title', '')}» — {obj.get('channel', '?')}"

    return _ok(context, rid)


@app.post("/api/v1/orchestrator/feedback")
async def orchestrator_feedback(body: dict, user: User = Depends(current_user)):
    """§4.3: Feedback-loop — накопление обратной связи."""
    rid = _request_id()
    feedback = body.get("feedback", "")
    context = body.get("context", "")
    category = body.get("category", "general")
    rating = body.get("rating", None)  # good/bad/neutral

    if not feedback:
        return _err_response("BAD_REQUEST", "feedback is required", request_id=rid)

    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO agropilot.feedback_log (category, feedback, context, rating, actor)
                   VALUES (%s, %s, %s, %s, %s)""",
                (category, feedback, context, rating, user.name))

    return _ok({"accepted": True, "feedback": feedback, "category": category, "rating": rating}, rid)


@app.get("/api/v1/orchestrator/feedback/analyze")
async def orchestrator_feedback_analyze(user: User = Depends(current_user)):
    """§4.3: Анализ накопленного feedback для корректировки порогов."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT category, rating, count(*) as cnt FROM agropilot.feedback_log
                   WHERE created_at > now() - interval '30 days'
                   GROUP BY category, rating ORDER BY category, rating""")
            stats = [_serialize_row(r) for r in await cur.fetchall()]
            await cur.execute(
                """SELECT category, feedback, rating, created_at FROM agropilot.feedback_log
                   ORDER BY created_at DESC LIMIT 10""")
            recent = [_serialize_row(r) for r in await cur.fetchall()]

    # AI-анализ feedback
    try:
        result = await ai_engine.analyze_feedback(
            {"stats": stats, "recent": recent}, user.name)
        return _ok({"stats": stats, "recent": recent, "ai_analysis": result}, rid)
    except Exception as e:
        return _ok({"stats": stats, "recent": recent, "ai_analysis": {"error": str(e)}}, rid)


@app.post("/api/v1/orchestrator/recommendations")
async def orchestrator_recommendations(user: User = Depends(current_user)):
    """§4.2: AI-рекомендации ПЕТРУШКИ на основе дайджеста."""
    rid = _request_id()
    try:
        # Загружаем дайджест как контекст
        async with pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    """SELECT data FROM agropilot.digest_cache
                       WHERE scope = 'day' AND valid_until > now()""")
                cached = await cur.fetchone()

        digest_data = {}
        if cached:
            digest_data = cached["data"]
            if isinstance(digest_data, str):
                digest_data = json.loads(digest_data)

        result = await ai_engine.orchestrator_recommendations(digest_data, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.get("/api/v1/orchestrator/goals/review")
async def orchestrator_goal_review(
    scope: str = Query("week", pattern="^(week|month|quarter)$"),
    user: User = Depends(current_user),
):
    """§4.2: Обзор целей с AI-анализом."""
    rid = _request_id()
    try:
        result = await ai_engine.goal_review(scope, user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


@app.post("/api/v1/orchestrator/chat")
async def orchestrator_chat(body: dict, user: User = Depends(current_user)):
    """§4.2: Диалог с оркестратором ПЕТРУШКА."""
    rid = _request_id()
    message = body.get("message", "")
    if not message:
        return _err_response("BAD_REQUEST", "message is required", request_id=rid)
    try:
        result = await ai_engine.orchestrator_chat(message, user_id=user.name)
        return _ok(result, rid)
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


# ─── Search (P1.4) ───────────────────────────────────────────────


class SearchRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=200)
    type: str | None = None
    limit: int = Field(20, ge=1, le=50)


@app.get("/api/v1/search")
async def search_objects(
    q: str = Query(..., min_length=1, max_length=200),
    type: str | None = None,
    limit: int = Query(20, ge=1, le=50),
    user: User = Depends(current_user),
):
    """Global full-text search across all objects (Ctrl+K, ТЗ §6.4)."""
    rid = _request_id()

    # Try tsvector search first
    sql, params = build_search_query(q, type, limit)

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = [_serialize_row(r) for r in await cur.fetchall()]

            # Fallback to LIKE if no results
            if not rows:
                sql_fb, params_fb = build_fallback_query(q, type, limit)
                await cur.execute(sql_fb, params_fb)
                rows = [_serialize_row(r) for r in await cur.fetchall()]

    return _ok(
        {
            "query": q,
            "type_filter": type,
            "total": len(rows),
            "results": rows,
        },
        rid,
    )


# ─── Audit log (P1.6) ──────────────────────────────────────────────


@app.get("/api/v1/audit-log")
async def audit_log(entity: str | None = Query(None), privacy: str | None = Query(None),
                   limit: int = Query(50, ge=1, le=200),
                   user: User = Depends(require_confirm)):
    """View audit log with grif filter (ТЗ §6.6)."""
    rid = _request_id()
    conditions = []
    params = []
    if entity:
        conditions.append("table_name = %s")
        params.append(entity)
    if privacy:
        conditions.append("privacy = %s")
        params.append(privacy)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    sql = f"SELECT * FROM agropilot.audit_log {where} ORDER BY ts DESC LIMIT %s"
    params.append(limit)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = [_serialize_row(r) for r in await cur.fetchall()]
    return _ok({"total": len(rows), "items": rows}, rid)
# ─── Bulk operations (P1.5) ──────────────────────────────────────


class BulkCreateRequest(BaseModel):
    items: list[dict] = Field(..., min_length=1, max_length=100)


class BulkUpdateRequest(BaseModel):
    items: list[dict] = Field(..., min_length=1, max_length=100)


class BulkDeleteRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1, max_length=100)


class BulkStageRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1, max_length=100)
    stage: str


class BulkCreateStrictRequest(BaseModel):
    items: list[dict] = Field(..., min_length=1, max_length=100)


@app.post("/api/v1/bulk-strict/{entity}/create")
async def bulk_create_strict(entity: str, body: BulkCreateStrictRequest, user: User = Depends(current_user),
                              idempotency_key: str | None = Header(None, alias="Idempotency-Key")):
    """All-or-nothing bulk create (§5.6: Idempotency-Key support)."""
    rid = _request_id()
    if idempotency_key:
        cached = _idempotency_check(idempotency_key)
        if cached:
            return _ok(cached, rid, cached=True)
    engine = BulkEngine(pool)
    result = await engine.bulk_create_strict(entity, body.items, user.user_id)
    data = result.to_dict()
    if idempotency_key:
        _idempotency_save(idempotency_key, data)
    return _ok(data, rid)


@app.post("/api/v1/bulk/{entity}/create")
async def bulk_create(entity: str, body: BulkCreateRequest, user: User = Depends(current_user)):
    """Bulk create objects with per-row validation (ТЗ §6.5)."""
    rid = _request_id()
    engine = BulkEngine(pool)
    result = await engine.bulk_create(entity, body.items, user.user_id)
    return _ok(result.to_dict(), rid)


@app.patch("/api/v1/bulk/{entity}/update")
async def bulk_update(entity: str, body: BulkUpdateRequest, user: User = Depends(current_user)):
    """Bulk update objects with per-row validation (ТЗ §6.5)."""
    rid = _request_id()
    engine = BulkEngine(pool)
    result = await engine.bulk_update(entity, body.items, user.user_id)
    return _ok(result.to_dict(), rid)


@app.post("/api/v1/bulk/{entity}/delete")
async def bulk_delete(entity: str, body: BulkDeleteRequest, user: User = Depends(current_user)):
    """Bulk soft-delete objects (ТЗ §6.5)."""
    rid = _request_id()
    engine = BulkEngine(pool)
    result = await engine.bulk_delete(entity, body.ids, user.user_id)
    return _ok(result.to_dict(), rid)

@app.get("/api/v1/inbox")
async def get_inbox(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    user: User = Depends(current_user)
):
    """Входящие сообщения с PII-контролем (TASK-003).
    ТЕХДИРЕКТОР видит полные данные.
    Другие роли (будущие) получают замаскированные данные.
    """
    rid = _request_id()
    visible = pii_visible(user)
    offset = (page - 1) * page_size
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM agropilot.reports "
                "WHERE archived_at IS NULL"
            )
            total = (await cur.fetchone())["count"]
            await cur.execute(
                "SELECT id, source_type, linked_type, linked_id, "
                "summary, author, created_at, extracted_fields "
                "FROM agropilot.reports "
                "WHERE archived_at IS NULL "
                "ORDER BY created_at DESC "
                "LIMIT %s OFFSET %s",
                (page_size, offset)
            )
            rows = [mask_pii(_serialize_row(r), visible=visible)
                    for r in await cur.fetchall()]
    return _ok(rows, rid, {
        "page": page,
        "page_size": page_size,
        "total": total,
        "pii_visibility": "full" if visible else "masked"
    })

@app.get("/api/v1/deals/needs-review")
async def deals_needs_review(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    user: User = Depends(current_user)
):
    """Сделки без привязки к клиенту — требуют ручной обработки."""
    rid = _request_id()
    offset = (page - 1) * page_size
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT COUNT(*) FROM agropilot.deals "
                "WHERE needs_review = true AND archived_at IS NULL"
            )
            total = (await cur.fetchone())["count"]
            await cur.execute(
                "SELECT id, name, stage, created_by, created_at, "
                "client_id, needs_review "
                "FROM agropilot.deals "
                "WHERE needs_review = true AND archived_at IS NULL "
                "ORDER BY created_at DESC "
                "LIMIT %s OFFSET %s",
                (page_size, offset)
            )
            rows = [_serialize_row(r) for r in await cur.fetchall()]
    return _ok(rows, rid, {"page": page, "page_size": page_size, "total": total})


@app.patch("/api/v1/deals/{deal_id}/assign-client")
async def deal_assign_client(
    deal_id: str,
    body: dict,
    user: User = Depends(current_user)
):
    """Привязать клиента к сделке вручную."""
    rid = _request_id()
    client_id = body.get("client_id")
    if not client_id:
        return _err_response("VALIDATION_ERROR", "client_id is required", request_id=rid)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id FROM agropilot.clients "
                "WHERE id = %s AND archived_at IS NULL",
                (client_id,)
            )
            if not await cur.fetchone():
                return _err_response("NOT_FOUND", "Client not found", request_id=rid)
            await cur.execute(
                "UPDATE agropilot.deals "
                "SET client_id = %s, needs_review = false, "
                "updated_at = %s "
                "WHERE id = %s AND archived_at IS NULL "
                "RETURNING id, name, client_id, needs_review",
                (client_id, datetime.now(timezone.utc), deal_id)
            )
            row = await cur.fetchone()
            if not row:
                return _err_response("NOT_FOUND", "Deal not found", request_id=rid)
            await conn.commit()
    return _ok(_serialize_row(row), rid)


@app.post("/api/v1/deals/{deal_id}/approve")
async def deal_approve(deal_id: str, user: User = Depends(require_confirm)):
    """Подтвердить переход сделки в pending_stage. Только ТЕХДИРЕКТОР."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT stage, pending_stage FROM agropilot.deals "
                "WHERE id = %s AND archived_at IS NULL",
                (deal_id,)
            )
            row = await cur.fetchone()
            if not row:
                return _err_response("NOT_FOUND", "Deal not found", request_id=rid)
            if not row.get("pending_stage"):
                return _err_response(
                    "VALIDATION_ERROR",
                    "No pending stage to approve",
                    request_id=rid
                )
            target_stage = row["pending_stage"]
            now = datetime.now(timezone.utc)
            await cur.execute(
                "UPDATE agropilot.deals "
                "SET stage = %s, pending_stage = NULL, "
                "approval_requested_at = NULL, "
                "approval_requested_by = NULL, "
                "updated_at = %s, last_activity_at = %s "
                "WHERE id = %s AND archived_at IS NULL",
                (target_stage, now, now, deal_id)
            )
            await conn.commit()
    return _ok(
        {"deal_id": deal_id, "approved_stage": target_stage},
        rid
    )


@app.post("/api/v1/deals/{deal_id}/reject")
async def deal_reject(deal_id: str, user: User = Depends(require_confirm)):
    """Отклонить переход сделки. Только ТЕХДИРЕКТОР. Stage остаётся прежним."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT stage, pending_stage FROM agropilot.deals "
                "WHERE id = %s AND archived_at IS NULL",
                (deal_id,)
            )
            row = await cur.fetchone()
            if not row:
                return _err_response("NOT_FOUND", "Deal not found", request_id=rid)
            if not row.get("pending_stage"):
                return _err_response(
                    "VALIDATION_ERROR",
                    "No pending stage to reject",
                    request_id=rid
                )
            rejected_stage = row["pending_stage"]
            now = datetime.now(timezone.utc)
            await cur.execute(
                "UPDATE agropilot.deals "
                "SET pending_stage = NULL, "
                "approval_requested_at = NULL, "
                "approval_requested_by = NULL, "
                "updated_at = %s, last_activity_at = %s "
                "WHERE id = %s AND archived_at IS NULL",
                (now, now, deal_id)
            )
            await conn.commit()
    return _ok(
        {"deal_id": deal_id, "rejected_stage": rejected_stage,
         "current_stage": row["stage"]},
        rid
    )



@app.post("/api/v1/deals/bulk-stage")
async def bulk_stage(body: BulkStageRequest, user: User = Depends(current_user)):
    """Bulk change deal stage (ТЗ §6.5)."""
    rid = _request_id()
    engine = BulkEngine(pool)
    result = await engine.bulk_stage(body.ids, body.stage, user.user_id, user.can_confirm)
    return _ok(result.to_dict(), rid)


# ─── Pre-calc (P1.2) ────────────────────────────────────────────


@app.post("/api/v1/orchestrator/digest/precalc")
async def precalc_digest(
    scope: str = Query("day", pattern="^(day|week|month|quarter)$"),
    user: User = Depends(require_confirm),
):
    """Manually trigger digest pre-calculation (ТЗ §6.2). Admin only."""
    rid = _request_id()
    import subprocess
    try:
        result = subprocess.run(
            ["python3", "/root/agropilot_bff_new/precalc_digest.py", scope],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            return _ok({"status": "ok", "scope": scope, "output": result.stdout[-200:]}, rid)
        else:
            return _err_response("PRECALC_ERROR", result.stderr[-200:], request_id=rid)
    except Exception as e:
        return _err_response("PRECALC_ERROR", str(e), request_id=rid)


@app.get("/api/v1/orchestrator/digest/cache")
async def digest_cache_status(
    user: User = Depends(current_user),
):
    """Check digest cache status."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT scope, computed_at, valid_until,
                          CASE WHEN valid_until > now() THEN 'fresh' ELSE 'stale' END as state
                   FROM agropilot.digest_cache ORDER BY scope"""
            )
            rows = [_serialize_row(r) for r in await cur.fetchall()]
    return _ok({"cache": rows, "count": len(rows)}, rid)


@app.post("/api/v1/graph/sync")
async def graph_sync(user: User = Depends(require_confirm)):
    """Full sync PG → Graph (ТЗ §6.1). Admin only."""
    rid = _request_id()
    try:
        graph_engine.full_sync()
        stats = graph_engine.stats()
        return _ok({"synced": True, "stats": stats}, rid)
    except Exception as e:
        return _err_response("GRAPH_SYNC_ERROR", str(e), request_id=rid)


@app.get("/api/v1/graph/stats")
async def graph_stats(user: User = Depends(current_user)):
    """Graph statistics."""
    rid = _request_id()
    return _ok(graph_engine.stats(), rid)


@app.get("/api/v1/graph/connections/{node_type}/{node_id}")
async def graph_connections(
    node_type: str, node_id: str,
    depth: int = Query(2, ge=1, le=5),
    user: User = Depends(current_user),
):
    """Get all connections for a node up to depth."""
    rid = _request_id()
    result = graph_engine.connections(node_type, node_id, max_depth=depth)
    return _ok(result, rid)


@app.get("/api/v1/graph/node/{node_type}/{node_id}")
async def graph_node(
    node_type: str, node_id: str,
    user: User = Depends(current_user),
):
    """Get node details with edges."""
    rid = _request_id()
    node = graph_engine.get_node(node_type, node_id)
    if not node:
        return _err_response("NOT_FOUND", f"Node {node_type}:{node_id} not in graph", request_id=rid)
    return _ok(node, rid)


@app.get("/api/v1/graph/neighbors/{node_type}/{node_id}")
async def graph_neighbors(
    node_type: str, node_id: str,
    user: User = Depends(current_user),
):
    """Direct neighbors of a node."""
    rid = _request_id()
    neighbors = graph_engine.get_neighbors(node_type, node_id)
    return _ok({"node": f"{node_type}:{node_id}", "neighbors": neighbors}, rid)


@app.get("/api/v1/graph/object/{obj_type}/{obj_id}")
async def graph_object(
    obj_type: str, obj_id: str,
    user: User = Depends(current_user),
):
    """§5.6.5: Object context in graph — node + direct edges (for navigation)."""
    rid = _request_id()
    try:
        node = graph_engine.get_node(obj_type, obj_id)
        neighbors = graph_engine.get_neighbors(obj_type, obj_id)
        # Build edges from neighbors
        edges = []
        for n in neighbors:
            edges.append({"source": f"{obj_type}:{obj_id}", "target": f"{n['type']}:{n['id']}", "relation": n.get("relation", "related")})
        return _ok({"nodes": [{**node, "type": obj_type, "id": obj_id}] + neighbors, "edges": edges}, rid)
    except Exception as e:
        return _ok({"nodes": [], "edges": [], "error": str(e)}, rid)


@app.get("/api/v1/graph/goal/{goal_id}/penetration")
async def graph_goal_penetration(
    goal_id: str,
    user: User = Depends(current_user),
):
    """§5.6.5: Goal penetration — deals by industry/need_type (soft link)."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            # Goal info
            await cur.execute("SELECT id, title, industry FROM agropilot.goals WHERE id = %s", (goal_id,))
            goal = await cur.fetchone()
            if not goal:
                return _err_response("NOT_FOUND", "Goal not found", request_id=rid)

            # Deals in same industry (soft link)
            industry = goal["industry"]
            await cur.execute(
                """SELECT id, name, stage, industry, need_type, signal FROM agropilot.deals
                   WHERE industry = %s AND archived_at IS NULL""",
                (industry,))
            deals = [_serialize_row(r) for r in await cur.fetchall()]

    # Aggregate
    by_industry = {}
    by_need_type = {}
    for d in deals:
        ind = d.get("industry", "unknown")
        nt = d.get("need_type", "unknown")
        by_industry[ind] = by_industry.get(ind, 0) + 1
        by_need_type[nt] = by_need_type.get(nt, 0) + 1

    return _ok({
        "goal": {"id": goal["id"], "title": goal["title"], "industry": industry},
        "by_industry": by_industry,
        "by_need_type": by_need_type,
        "deals": deals,
    }, rid)


# ─── Agent config ──────────────────────────────────────────────────

@app.get("/api/v1/config/agent")
async def get_agent_config(user: User = Depends(current_user)):
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute("SELECT * FROM agropilot.agent_config ORDER BY id")
            rows = await cur.fetchall()
    return _ok([_serialize_row(r) for r in rows], rid)


class ConfigPatch(BaseModel):
    id: str
    grade: str = Field(..., pattern="^(AUTO|CONFIRM|HINT)$")


@app.patch("/api/v1/config/agent")
async def patch_agent_config(body: ConfigPatch, user: User = Depends(require_confirm)):
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT grade FROM agropilot.agent_config WHERE id = %s", (body.id,)
            )
            old = await cur.fetchone()
            if not old:
                return _err_response("NOT_FOUND", "Config not found", request_id=rid)
            await cur.execute(
                "UPDATE agropilot.agent_config SET grade = %s, updated_at = now(), updated_by = %s WHERE id = %s",
                (body.grade, user.user_id, body.id),
            )
            await cur.execute(
                """INSERT INTO agropilot.agent_change_log (config_id, old_grade, new_grade, changed_by, confirmed)
                   VALUES (%s, %s, %s, %s, true)""",
                (body.id, old["grade"], body.grade, user.user_id),
            )
            await conn.commit()
    return _ok({"id": body.id, "grade": body.grade, "updated": True}, rid)


# ─── Thresholds (§6.6 п.3) ────────────────────────────────────────


@app.get("/api/v1/config/thresholds")
async def get_thresholds(user: User = Depends(current_user)):
    """Get all configurable thresholds for red flags."""
    rid = _request_id()
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute("SELECT * FROM agropilot.agent_thresholds ORDER BY id")
            rows = [_serialize_row(r) for r in await cur.fetchall()]
    return _ok(rows, rid)


@app.patch("/api/v1/config/thresholds/{threshold_id}")
async def patch_threshold(threshold_id: str, body: dict, user: User = Depends(require_confirm)):
    """Update threshold value (requires CONFIRM)."""
    rid = _request_id()
    value = body.get("value")
    if value is None:
        return _err_response("VALIDATION_ERROR", "value is required", request_id=rid)
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "UPDATE agropilot.agent_thresholds SET value = %s, updated_at = now(), updated_by = %s WHERE id = %s RETURNING *",
                (value, user.user_id, threshold_id))
            row = await cur.fetchone()
            if not row:
                return _err_response("NOT_FOUND", f"Threshold {threshold_id} not found", request_id=rid)
            await conn.commit()
    return _ok(_serialize_row(row), rid)


# ─── Bulk operations ───────────────────────────────────────────────

class BulkRequest(BaseModel):
    ids: list[str]
    op: str
    payload: dict = {}


@app.post("/api/v1/{entity}/bulk")
async def bulk_op(entity: str, body: BulkRequest, user: User = Depends(current_user)):
    rid = _request_id()
    if entity not in ENTITIES:
        return _err_response("NOT_FOUND", f"Unknown entity: {entity}")
    table = ENTITIES[entity]["table"]
    updated = 0
    skipped = 0

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            for item_id in body.ids:
                try:
                    if body.op == "complete" and entity == "tasks":
                        await cur.execute(
                            f"UPDATE agropilot.{table} SET status = 'done' WHERE id = %s AND status != 'done'",
                            (item_id,),
                        )
                    elif body.op == "set_owner":
                        owner = body.payload.get("owner_id")
                        if owner:
                            await cur.execute(
                                f"UPDATE agropilot.{table} SET owner_id = %s WHERE id = %s",
                                (owner, item_id),
                            )
                    elif body.op == "set_stage" and entity == "deals":
                        stage = body.payload.get("stage")
                        if stage:
                            # TASK-001: проверка требуется ли подтверждение
                            requires_approval = stage in {"contract", "design", "build"}
                            now = datetime.now(timezone.utc)
                            if requires_approval and not user.can_confirm:
                                await cur.execute(
                                    f"UPDATE agropilot.{table} SET pending_stage = %s, "
                                    "approval_requested_at = %s, "
                                    "approval_requested_by = %s, updated_at = %s, "
                                    "last_activity_at = %s WHERE id = %s AND archived_at IS NULL",
                                    (stage, now, user.user_id, now, now, item_id),
                                )
                            else:
                                await cur.execute(
                                    "UPDATE agropilot.{table} SET stage = %s, updated_at = %s, "
                                    "last_activity_at = %s WHERE id = %s AND archived_at IS NULL",
                                    (stage, now, now, item_id),
                                )
                    else:
                        skipped += 1
                        continue
                    if cur.rowcount > 0:
                        updated += 1
                    else:
                        skipped += 1
                except Exception:
                    skipped += 1
            await conn.commit()

    return _ok({"updated": updated, "skipped": skipped}, rid)


# ─── Chat (stub) ───────────────────────────────────────────────────

@app.get("/api/v1/{entity}/{item_id}/chat")
async def get_chat(entity: str, item_id: str, user: User = Depends(current_user)):
    """§4.1 Получить историю чата по объекту."""
    history = _get_chat_history(entity, item_id)
    return _ok({"messages": history}, _request_id())


@app.post("/api/v1/{entity}/{item_id}/chat")
async def post_chat(entity: str, item_id: str, body: ChatRequest,
                    user: User = Depends(current_user)):
    """§4.1 Контекстный чат по объекту (RAG)."""
    rid = _request_id()
    try:
        result = await ai_engine.object_chat(
            entity=entity, item_id=item_id,
            messages=[m.model_dump() for m in body.messages],
            lang=body.lang,
        )
        # Сохраняем в историю
        last_user_msg = body.messages[-1].content if body.messages else ""
        _append_chat(entity, item_id, "user", last_user_msg)
        _append_chat(entity, item_id, "assistant", result.get("reply", ""))
        return _ok(result, rid)
    except Exception as e:
        log.error("chat failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e), "request_id": rid})


# ─── Access Control ─────────────────────────────────────────────


@app.get("/api/v1/auth/me")
async def me(user: User = Depends(current_user)):
    """Current user info with permissions."""
    return _ok(
        {
            "user_id": user.user_id,
            "name": user.name,
            "role": user.role,
            "lang": user.lang,
            "can_confirm": user.can_confirm,
            "permissions": {
                "read_all": True,           # полная прозрачность (§2.3)
                "create_all": True,          # все могут создавать
                "edit_all": True,            # все могут редактировать
                "delete_all": True,          # все могут удалять (soft)
                "change_config": user.can_confirm,  # только админ (§4.4)
                "bulk_operations": True,     # bulk доступен всем
            },
        },
        _request_id(),
    )


# ─── Goal Formula (P0.6) ────────────────────────────────────────


class ThresholdsRequest(BaseModel):
    behind_pp: float = 20.0
    at_risk_pp: float = 10.0
    ahead_pp: float = 10.0


@app.get("/api/v1/orchestrator/goals/analyze", tags=["orchestrator"])
async def analyze_goals(
    behind_pp: float = 20.0,
    at_risk_pp: float = 10.0,
    ahead_pp: float = 10.0,
    user: User = Depends(current_user),
):
    """Analyze all active goals for behind-plan status (ТЗ §6.6 п.1)."""
    rid = _request_id()
    thresholds = GoalThresholds(behind_pp=behind_pp, at_risk_pp=at_risk_pp, ahead_pp=ahead_pp)
    custom_engine = GoalFormulaEngine(thresholds)

    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """SELECT id, title, metric, period_start, period_end, status
                   FROM agropilot.goals WHERE archived_at IS NULL"""
            )
            rows = await cur.fetchall()

    goals_raw = [_serialize_row(r) for r in rows]
    results = custom_engine.analyze_batch(goals_raw)

    behind = [r for r in results if r.is_behind]
    at_risk = [r for r in results if r.is_at_risk]
    ahead = [r for r in results if r.is_ahead]

    return _ok(
        {
            "total": len(results),
            "behind": [
                {
                    "goal_id": r.goal_id,
                    "title": r.title,
                    "status": r.status.value,
                    "signal": r.signal.value,
                    "progress_pct": r.progress_pct,
                    "time_elapsed_pct": r.time_elapsed_pct,
                    "gap_pp": r.gap_pp,
                    "recommendation": r.recommendation,
                }
                for r in behind
            ],
            "at_risk": [
                {
                    "goal_id": r.goal_id,
                    "title": r.title,
                    "gap_pp": r.gap_pp,
                    "recommendation": r.recommendation,
                }
                for r in at_risk
            ],
            "ahead": [
                {
                    "goal_id": r.goal_id,
                    "title": r.title,
                    "gap_pp": r.gap_pp,
                }
                for r in ahead
            ],
            "thresholds": {
                "behind_pp": behind_pp,
                "at_risk_pp": at_risk_pp,
                "ahead_pp": ahead_pp,
            },
        },
        rid,
    )


# ─── LLM Router (P0.3) ───────────────────────────────────────────

from llm_router import router, PrivacyViolationError, PrivacyLevel
from petrushka_errors import error_handler, ErrorSeverity, FallbackLevel, OrchestratorResponse
from goal_formula import engine as goal_engine, GoalFormulaEngine, GoalThresholds
from graph_engine import engine as graph_engine, NodeType as GraphNodeType


class RouteRequest(BaseModel):
    task_type: str = "simple"
    data: dict = {}
    artifact_kind: str | None = None
    preferred_model: str | None = None


class ValidateRequest(BaseModel):
    data: dict = {}
    target_provider: str = "external"


@app.get("/api/v1/llm/router/status")
async def llm_router_status(user: User = Depends(current_user)):
    """Router status and statistics."""
    rid = _request_id()
    log = router.get_call_log()
    grif_leaks = router.get_external_calls_with_grif()
    return _ok(
        {
            "total_routes": len(log),
            "external_calls_with_grif": len(grif_leaks),
            "privacy_violations_blocked": len([c for c in log if c["model_provider"] == "external" and c["privacy_level"] == "grif"]),
            "recent_routes": log[-10:],
        },
        rid,
    )


@app.post("/api/v1/llm/router/route")
async def llm_route(body: RouteRequest, user: User = Depends(current_user)):
    """Route a task to appropriate LLM model based on privacy level."""
    rid = _request_id()
    try:
        decision = router.route(body.task_type, body.data, body.artifact_kind, body.preferred_model)
        return _ok(
            {
                "model": decision.model.name,
                "provider": decision.model.provider,
                "privacy_level": decision.privacy_level.value,
                "reason": decision.reason,
                "request_id": decision.request_id,
            },
            rid,
        )
    except PrivacyViolationError as e:
        return _err_response("PRIVACY_VIOLATION", str(e), field=e.field, request_id=rid)


@app.post("/api/v1/llm/router/validate")
async def llm_validate(body: ValidateRequest, user: User = Depends(current_user)):
    """Validate that data can be sent to target provider without privacy leak."""
    rid = _request_id()
    try:
        router.validate_no_grif_leak(body.data, body.target_provider)
        return _ok({"valid": True, "target": body.target_provider}, rid)
    except PrivacyViolationError as e:
        return _err_response("PRIVACY_VIOLATION", str(e), field=e.field, request_id=rid)


@app.post("/api/v1/llm/router/test-zero-grif-leak")
async def test_zero_grif_leak(user: User = Depends(current_user)):
    """Privacy test: verify 0 external calls ever carried grif data (ТЗ §6.5 п.5)."""
    rid = _request_id()
    # Simulate routing various data through the router
    tests = [
        {"task_type": "enrich", "data": {"name": "Хозяйство Крым", "industry": "vineyards"}},
        {"task_type": "score", "data": {"name": "Test Deal", "finance": {"budget": 500000, "currency": "RUB"}}},
        {"task_type": "generate_kp", "data": {"industry": "vineyards", "area_ha": 10}},
        {"task_type": "contract", "data": {"client": "ООО Виноград", "contract_text": "Договор на проектирование..."}},
    ]
    results = []
    for t in tests:
        try:
            decision = router.route(t["task_type"], t["data"])
            results.append({
                "task": t["task_type"],
                "model": decision.model.name,
                "provider": decision.model.provider,
                "privacy": decision.privacy_level.value,
                "has_grif": "finance" in t["data"] or "contract" in t["task_type"],
                "safe": not ("finance" in t.get("data", {}) and decision.model.provider == "external"),
            })
        except Exception as e:
            results.append({"task": t["task_type"], "error": str(e), "safe": True})

    # The actual assertion: 0 grif data to external
    grif_to_external = router.get_external_calls_with_grif()

    return _ok(
        {
            "test": "zero_grif_leak",
            "passed": len(grif_to_external) == 0,
            "grif_external_calls": len(grif_to_external),
            "results": results,
        },
        rid,
    )


# ─── Petrushka Error Handling (P0.4) ────────────────────────────


class SimulateErrorRequest(BaseModel):
    error_type: str = Field(..., pattern="^(timeout|model_error|privacy_violation|system_error)$")
    task_name: str = "digest"
    original_grade: str = Field("AUTO", pattern="^(AUTO|CONFIRM|HINT)$")


@app.get("/api/v1/orchestrator/errors/status")
async def error_status(user: User = Depends(current_user)):
    """Petrushka error statistics (§6.7 п.3)."""
    rid = _request_id()
    stats = error_handler.get_stats()
    return _ok(stats, rid)


@app.post("/api/v1/orchestrator/errors/simulate")
async def simulate_error(body: SimulateErrorRequest, user: User = Depends(current_user)):
    """Simulate an orchestrator error to test fallback behavior."""
    rid = _request_id()

    async def failing_call():
        if body.error_type == "timeout":
            raise TimeoutError("LLM timeout after 30s")
        elif body.error_type == "model_error":
            raise ValueError("Invalid JSON from model")
        elif body.error_type == "privacy_violation":
            raise PermissionError("Grif data leak detected")
        elif body.error_type == "system_error":
            raise RuntimeError("Out of memory")

    response = await error_handler.execute_with_fallback(
        failing_call,
        body.task_name,
        original_grade=body.original_grade,
    )

    return _ok(
        {
            "success": response.success,
            "fallback_level": response.fallback_level.value if response.fallback_level else None,
            "duration_ms": round(response.duration_ms, 1),
            "error": {
                "code": response.error.code if response.error else None,
                "severity": response.error.severity.value if response.error else None,
                "original_grade": response.error.original_grade if response.error else None,
                "downgraded_grade": response.error.downgraded_grade if response.error else None,
                "retries": response.error.retry_count if response.error else 0,
                "user_message": response.error.user_message if response.error else None,
            },
            "data": response.data,
        },
        rid,
    )


# ─── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("bff:app", host="0.0.0.0", port=PORT, log_level="info")
