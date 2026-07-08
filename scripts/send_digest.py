#!/usr/bin/env python3
"""AgroPILOT → Telegram digest sender (cron: пн-пт 08:00, пн 09:00)"""
import json, urllib.request, urllib.error, os, sys, subprocess
from datetime import datetime

# Auto-load .env from script directory AND /etc/environment
for _env_file in [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.env'),
    '/etc/environment',
]:
    if os.path.exists(_env_file):
        for _line in open(_env_file):
            _line = _line.strip()
            if _line and not _line.startswith('#') and '=' in _line:
                _k, _v = _line.split('=', 1)
                os.environ.setdefault(_k.strip(), _v.strip())

BFF_URL = os.environ.get("BFF_URL", "http://localhost:5555")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "") or os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT = os.environ.get("TELEGRAM_CHAT", "1051427322")
LOGIN = os.environ.get("AGROPILOT_LOGIN", "Александр")
BOT_LABEL = os.environ.get("BOT_LABEL", "petrushka")

HEADERS = {"Content-Type": "application/json"}

def http(method, path, body=None, token=""):
    url = f"{BFF_URL}{path}"
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, method=method, headers=dict(HEADERS))
    if token: req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return True, json.loads(r.read())
    except Exception as e:
        return False, str(e)

def send_telegram(text):
    if not TELEGRAM_TOKEN:
        print("[SKIP] No TELEGRAM_TOKEN")
        return
    import subprocess as _sp
    payload = json.dumps({"chat_id": TELEGRAM_CHAT, "text": text, "parse_mode": "HTML"})
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        result = _sp.run(["curl", "-s", "-X", "POST", url,
            "-H", "Content-Type: application/json",
            "-d", payload],
            capture_output=True, text=True, timeout=30)
        out = json.loads(result.stdout)
        if out.get("ok"):
            print(f"[OK] Telegram sent, message_id={out['result']['message_id']}")
        else:
            print(f"[FAIL] Telegram: {out}")
    except Exception as e:
        print(f"[FAIL] Telegram: {e}")

def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "day"
    now = datetime.now()
    
    # Login
    ok, resp = http("POST", "/api/v1/auth/login", {"login": LOGIN, "password": ""})
    if not ok or not resp.get("ok"):
        send_telegram("⚠️ <b>AgroPILOT {BOT_LABEL}</b>: login failed at {now:%Y-%m-%d %H:%M}")
        return
    
    token = resp["data"]["access_token"]
    
    # Get digest
    ok, resp = http("GET", f"/api/v1/orchestrator/digest?scope={scope}", token=token)
    if not ok or not resp.get("ok"):
        send_telegram(f"⚠️ <b>AgroPILOT {BOT_LABEL}</b>: digest failed at {now:%Y-%m-%d %H:%M}")
        return
    
    d = resp["data"]
    signals = d.get("signals", {})
    red_flags = d.get("red_flags", [])
    summary = d.get("summary", "Нет данных")
    
    # Format message
    if scope == "day":
        title = "☀️ <b>Доброе утеру! Вот твой дневной дайджест</b>"
    elif scope == "week":
        title = "📊 <b>Еженедельный обзор целей</b>"
    else:
        title = f"📊 <b>Дайджест ({scope})</b>"
    
    lines = [title, "", summary, ""]
    lines.append(f"📊 Сигналы: сделок {signals.get('active_deals',0)} (зависших {signals.get('stale_deals',0)}), целей {signals.get('active_goals',0)}")
    
    if red_flags:
        lines.append("")
        lines.append("🔴 <b>Красные флаги:</b>")
        for f in red_flags[:5]:
            if f.get("type") == "stale_deal":
                lines.append(f"  • Сделка «{f['name']}» без движения {f['days_inactive']} дней")
            elif f.get("type") == "behind_goal":
                lines.append(f"  • Цель «{f['title']}» отстаёт на {f['behind_pp']} пп")
            else:
                lines.append(f"  • {f.get('type', 'unknown')}")
    
    lines.append("")
    lines.append(f"🤖 {BOT_LABEL} | {now:%Y-%m-%d %H:%M}")
    
    text = "\n".join(lines)
    # Telegram limit = 4096
    if len(text) > 4000:
        text = text[:4000] + "…"
    send_telegram(text)

if __name__ == "__main__":
    main()
