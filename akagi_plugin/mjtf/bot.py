"""Akagi v3 mjai subprocess plugin bridging to mjtf/serve_akagi.py over HTTP.

Pure Python stdlib (no pyproject.toml needed -> activates immediately in Akagi).
Protocol:
  - stdin:  one JSON array of mjai events per line
  - stdout: exactly one JSON reaction object per line
  - stderr: diagnostic logs and @@AKAGI_NOTIFY@@ toasts
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

NOTIFY_PREFIX = "@@AKAGI_NOTIFY@@ "
DEFAULT_SERVER_URL = "http://127.0.0.1:18765"


def notify(level: str, title: str, body: str | None = None, *, sticky: bool = False, id: str | None = None):
    payload: dict[str, Any] = {"level": level, "title": title}
    if body is not None:
        payload["body"] = body
    if sticky:
        payload["sticky"] = True
    if id is not None:
        payload["id"] = id
    sys.stderr.write(NOTIFY_PREFIX + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n")
    sys.stderr.flush()


def log(msg: str):
    sys.stderr.write(f"[mjtf-plugin] {msg}\n")
    sys.stderr.flush()


def load_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "server_url": os.environ.get("MJTF_SERVER_URL", DEFAULT_SERVER_URL),
        "tonpuu": False,
        "top_k": 5,
    }
    path = os.environ.get("AKAGI_BOT_CONFIG")
    if path and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                cfg.update(user_cfg)
        except Exception as ex:
            log(f"Failed to read AKAGI_BOT_CONFIG ({path}): {ex}")
    cfg["server_url"] = str(cfg.get("server_url") or DEFAULT_SERVER_URL).rstrip("/")
    cfg["tonpuu"] = bool(cfg.get("tonpuu", False))
    cfg["top_k"] = max(1, min(10, int(cfg.get("top_k", 5))))
    return cfg


def resolve_player_id() -> int:
    if len(sys.argv) > 1:
        try:
            return int(sys.argv[1])
        except ValueError:
            pass
    env_id = os.environ.get("AKAGI_PLAYER_ID")
    if env_id is not None:
        try:
            return int(env_id)
        except ValueError:
            pass
    return 0


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 4.5) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_health(server_url: str):
    try:
        info = http_json(f"{server_url}/health", payload=None, timeout=2.0)
        mode = info.get("mode", "model")
        ckpt = info.get("ckpt", "unknown")
        dev = info.get("device", "cpu")
        notify("success", "MJTF 已连接", f"{ckpt} ({mode}/{dev})", id="mjtf-conn")
        log(f"Connected to {server_url}: {info}")
    except Exception as ex:
        notify(
            "error",
            "MJTF 推理服务未连接",
            f"无法访问 {server_url}，请先启动 Docker/WSL 中的 mjtf/serve_akagi.py",
            sticky=True,
            id="mjtf-conn",
        )
        log(f"Health check failed for {server_url}: {ex}")


def main():
    cfg = load_config()
    server_url = cfg["server_url"]
    tonpuu = cfg["tonpuu"]
    top_k = cfg["top_k"]
    player_id = resolve_player_id()
    session_id: str | None = None
    error_notified = False

    check_health(server_url)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as ex:
            log(f"Invalid JSON from Akagi: {ex}")
            sys.stdout.write('{"type":"none"}\n')
            sys.stdout.flush()
            continue

        events = parsed if isinstance(parsed, list) else [parsed]
        for ev in events:
            if isinstance(ev, dict) and ev.get("type") == "start_game" and "id" in ev:
                try:
                    player_id = int(ev["id"])
                except (TypeError, ValueError):
                    pass

        reaction: dict[str, Any] = {"type": "none"}
        try:
            resp = http_json(
                f"{server_url}/react",
                payload={
                    "session_id": session_id,
                    "player_id": player_id,
                    "tonpuu": tonpuu,
                    "top_k": top_k,
                    "events": events,
                },
                timeout=4.5,
            )
            if isinstance(resp.get("session_id"), str):
                session_id = resp["session_id"]
            if isinstance(resp.get("reaction"), dict):
                reaction = resp["reaction"]
            error_notified = False
        except Exception as ex:
            log(f"Inference request failed: {ex}")
            if not error_notified:
                notify("error", "MJTF 推理超时/失败", str(ex), id="mjtf-err")
                error_notified = True

        sys.stdout.write(json.dumps(reaction, separators=(",", ":"), ensure_ascii=False) + "\n")
        sys.stdout.flush()

        if any(isinstance(ev, dict) and ev.get("type") == "end_game" for ev in events):
            break


if __name__ == "__main__":
    main()
