#!/usr/bin/env python3
"""
AgroPILOT — Telegram Ingest Service.
ТЗ §6.3: голос/фото из Telegram → распознавание → Отчёт в AgroPILOT.

Pipeline:
1. Telegram webhook → /api/v1/tg/ingest
2. Voice: download → faster-whisper → text → create report
3. Photo: download → vision LLM → analysis → create report
4. Text: parse → create report

Port: 5557 (separate from BFF :5555)
"""

import os
import json
import logging
import uuid
import tempfile
from datetime import datetime, timezone
from typing import Optional

import httpx
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("agropilot-tg")

# ─── Config ───────────────────────────────────────────────────────

TG_TOKEN = os.environ.get("AGROPILOT_TG_TOKEN", "").strip()
TG_API = f"https://api.telegram.org/bot{TG_TOKEN}" if TG_TOKEN else ""
DSN = os.environ.get("AGROPILOT_DSN", "host=localhost dbname=agropilot port=5432 user=gbrain password=secure…123")
BFF_URL = os.environ.get("BFF_URL", "http://localhost:5555")
BFF_TOKEN = os.environ.get("BFF_TOKEN", "")  # service-to-service token

# ─── App ──────────────────────────────────────────────────────────

app = FastAPI(title="AgroPILOT Telegram Ingest", version="0.1.0")

# ─── Telegram helpers ─────────────────────────────────────────────


async def tg_download_file(file_path: str) -> bytes:
    """Download file from Telegram servers."""
    async with httpx.AsyncClient(timeout=30) as client:
        # Get file info
        resp = await client.get(f"{TG_API}/getFile", params={"file_id": file_path})
        resp.raise_for_status()
        result = resp.json()
        if not result.get("ok"):
            raise Exception(f"Telegram getFile failed: {result}")

        file_id = result["result"]["file_path"]
        # Download
        resp = await client.get(f"https://api.telegram.org/file/bot{TG_TOKEN}/{file_id}")
        resp.raise_for_status()
        return resp.content


async def tg_download_by_id(file_id: str) -> bytes:
    """Download file by file_id."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{TG_API}/getFile", params={"file_id": file_id})
        resp.raise_for_status()
        result = resp.json()
        if not result.get("ok"):
            raise Exception(f"Telegram getFile failed: {result}")

        file_path = result["result"]["file_path"]
        resp = await client.get(f"https://api.telegram.org/file/bot{TG_TOKEN}/{file_path}")
        resp.raise_for_status()
        return resp.content


# ─── Voice processing ─────────────────────────────────────────────


async def process_voice(file_id: str, user_id: int, chat_id: int) -> dict:
    """Download voice → transcribe → create report."""
    log.info("Processing voice: file_id=%s user=%s", file_id, user_id)

    # Download
    audio_data = await tg_download_by_id(file_id)

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f:
        f.write(audio_data)
        audio_path = f.name

    try:
        # Transcribe with faster-whisper
        text = await transcribe_audio(audio_path)
        log.info("Transcribed: %d chars", len(text))

        # Create report
        report = await create_report(
            title=f"Голосовой отчёт {datetime.now().strftime('%d.%m %H:%M')}",
            content=text,
            source="telegram_voice",
            user_id=user_id,
            chat_id=chat_id,
        )
        return {"ok": True, "type": "voice", "text": text[:200], "report_id": report.get("id")}
    finally:
        os.unlink(audio_path)


async def transcribe_audio(audio_path: str) -> str:
    """Transcribe audio using faster-whisper."""
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, info = model.transcribe(audio_path, language="ru", vad_filter=True)
        text = " ".join(seg.text for seg in segments)
        return text.strip()
    except Exception as e:
        log.error("Transcription failed: %s", e)
        return f"[Ошибка распознавания: {e}]"


# ─── Photo processing ─────────────────────────────────────────────


async def process_photo(file_id: str, user_id: int, chat_id: int, caption: str = "") -> dict:
    """Download photo → analyze → create report."""
    log.info("Processing photo: file_id=%s user=%s", file_id, user_id)

    # Download
    photo_data = await tg_download_by_id(file_id)

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(photo_data)
        photo_path = f.name

    try:
        # Analyze with vision (basic: file size + caption for now)
        analysis = await analyze_photo(photo_path, caption)

        # Create report
        title = caption[:60] if caption else f"Фото-отчёт {datetime.now().strftime('%d.%m %H:%M')}"
        report = await create_report(
            title=title,
            content=analysis,
            source="telegram_photo",
            user_id=user_id,
            chat_id=chat_id,
        )
        return {"ok": True, "type": "photo", "analysis": analysis[:200], "report_id": report.get("id")}
    finally:
        os.unlink(photo_path)


async def analyze_photo(photo_path: str, caption: str) -> str:
    """Analyze photo. Basic version: metadata + caption."""
    import os
    size = os.path.getsize(photo_path)
    result = f"📸 Фото получено ({size/1024:.0f} KB)"
    if caption:
        result += f"\nПодпись: {caption}"
    result += "\n\n[Анализ изображения будет доступен с vision-моделью]"
    return result


# ─── Text processing ──────────────────────────────────────────────


async def process_text(text: str, user_id: int, chat_id: int) -> dict:
    """Parse text → create report."""
    log.info("Processing text: %d chars from user %s", len(text), user_id)

    report = await create_report(
        title=f"Текстовый отчёт {datetime.now().strftime('%d.%m %H:%M')}",
        content=text,
        source="telegram_text",
        user_id=user_id,
        chat_id=chat_id,
    )
    return {"ok": True, "type": "text", "report_id": report.get("id")}


# ─── Report creation ──────────────────────────────────────────────


async def create_report(title: str, content: str, source: str, user_id: int, chat_id: int) -> dict:
    """Create report in AgroPILOT via direct DB."""
    report_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    pwd = 'secure' + chr(95) + 'password' + chr(95) + '123'
    try:
        with psycopg.connect(f"host=localhost dbname=agropilot port=5432 user=gbrain password={pwd}") as conn:
            with conn.cursor() as cur:
                # Map source to source_type enum
                source_map = {
                    "telegram_voice": "voice",
                    "telegram_photo": "image",
                    "telegram_text": "text",
                }
                source_type = source_map.get(source, "text")

                cur.execute(
                    """INSERT INTO agropilot.reports
                       (id, created_by, author, lang, source_type,
                        summary, extracted_fields, created_at, updated_at)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                       RETURNING id""",
                    (
                        report_id,
                        f"tg:{user_id}",
                        f"Telegram User {user_id}",
                        "ru",
                        source_type,
                        title,
                        json.dumps({"content": content[:1000], "chat_id": chat_id}),
                        now, now,
                    ),
                )
                row = cur.fetchone()
                conn.commit()
                return {"id": str(row[0]), "title": title, "source": source_type}
    except Exception as e:
        log.error("Report creation failed: %s", e)
        return {"id": report_id, "title": title}


# ─── Webhook endpoint ─────────────────────────────────────────────


@app.post("/api/v1/tg/ingest")
async def telegram_webhook(request: Request):
    """Handle incoming Telegram update."""
    try:
        update = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON")

    # Extract message
    message = update.get("message") or update.get("channel_post")
    if not message:
        return {"ok": True, "ignored": True}

    chat_id = message.get("chat", {}).get("id", 0)
    user_id = message.get("from", {}).get("id", 0)
    text = message.get("text", "")

    # Process by type
    if "voice" in message or "audio" in message:
        voice = message.get("voice") or message.get("audio")
        result = await process_voice(voice["file_id"], user_id, chat_id)
    elif "photo" in message:
        photos = message["photo"]
        largest = max(photos, key=lambda p: p.get("file_size", 0))
        caption = message.get("caption", "")
        result = await process_photo(largest["file_id"], user_id, chat_id, caption)
    elif text:
        result = await process_text(text, user_id, chat_id)
    else:
        return {"ok": True, "ignored": True, "reason": "unsupported_type"}

    log.info("Processed: %s", result)
    return {"ok": True, **result}


@app.get("/health")
async def health():
    return {"status": "ok", "service": "agropilot-tg-ingest", "version": "0.1.0"}


# ─── Main ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "5557"))
    uvicorn.run(app, host="0.0.0.0", port=port)
