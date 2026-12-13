"""Persistent HTTP inference server bridging Akagi v3 to mjtf + libriichi.

Run inside Linux / Docker / WSL2 (Python 3.11 + engine/libriichi.so):
    PYTHONPATH=engine:mjtf python mjtf/serve_akagi.py --ckpt models/final_rl_it40.pth

For smoke-testing without a model checkpoint:
    PYTHONPATH=engine:mjtf python mjtf/serve_akagi.py --rule
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from libriichi.mjai import Bot

from engine import RuleEngine, TFEngine
from model import TileTransformer

TILES = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + list("ESWNPFC")
    + ["5mr", "5pr", "5sr"]
)

ACTION_LABELS = {
    37: ("立直", "reach"),
    38: ("吃(低)", "chi"),
    39: ("吃(中)", "chi"),
    40: ("吃(高)", "chi"),
    41: ("碰", "pon"),
    42: ("杠", "kan"),
    43: ("和了", "hora"),
    44: ("流局", "ryukyoku"),
    45: ("跳过", "none"),
}


class RecordingTFEngine(TFEngine):
    """TFEngine wrapper that records the latest (probs, mask) for Akagi HUD meta.show."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_probs: list[float] | None = None
        self.last_mask: list[bool] | None = None

    def clear_last(self):
        self.last_probs = None
        self.last_mask = None

    def _react(self, obs, masks):
        acts, qs, ms, greedy = super()._react(obs, masks)
        if qs and ms:
            q_arr = np.asarray(qs[0], dtype=np.float64)
            m_arr = np.asarray(ms[0], dtype=bool)
            legal = np.where(m_arr, q_arr, -np.inf)
            max_v = np.max(legal)
            if math.isfinite(max_v):
                ex = np.where(m_arr, np.exp(legal - max_v), 0.0)
                s = float(ex.sum())
                probs = (ex / s).tolist() if s > 0 else [0.0] * len(qs[0])
            else:
                probs = [0.0] * len(qs[0])
            self.last_probs = probs
            self.last_mask = ms[0]
        return acts, qs, ms, greedy


class RecordingRuleEngine(RuleEngine):
    """RuleEngine wrapper for smoke-testing without a model checkpoint."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_probs: list[float] | None = None
        self.last_mask: list[bool] | None = None

    def clear_last(self):
        self.last_probs = None
        self.last_mask = None

    def react_batch(self, obs, masks, invisible_obs):
        acts, qs, ms, greedy = super().react_batch(obs, masks, invisible_obs)
        if acts and ms:
            probs = [0.0] * 46
            probs[acts[0]] = 1.0
            self.last_probs = probs
            self.last_mask = ms[0]
        return acts, qs, ms, greedy


def build_hud_show(probs: list[float], mask: list[bool], top_k: int = 5) -> dict[str, Any]:
    """Format model probabilities into Akagi's meta.show HUD card structure."""
    legal_idx = [i for i, ok in enumerate(mask) if ok]
    legal_idx.sort(key=lambda i: probs[i], reverse=True)
    items = []
    for rank, idx in enumerate(legal_idx[: max(1, top_k)]):
        p = float(probs[idx])
        if idx < 37:
            tile = TILES[idx]
            item: dict[str, Any] = {
                "label": f"切 {tile}",
                "pais": [tile],
                "value": f"{p * 100:.1f}%",
                "prob": round(p, 5),
                "type": "dahai",
            }
        else:
            label, ev_type = ACTION_LABELS.get(idx, (f"act_{idx}", "none"))
            item = {
                "label": label,
                "value": f"{p * 100:.1f}%",
                "prob": round(p, 5),
                "type": ev_type,
            }
        if rank == 0:
            item["color"] = "#00e676"
        elif p >= 0.15:
            item["color"] = "#ffd54f"
        items.append(item)
    return {"title": "MJTF Transformer", "items": items}


class Session:
    def __init__(self, engine: Any, player_id: int, tonpuu: bool = False, top_k: int = 5):
        self.engine = engine
        self.player_id = player_id
        self.tonpuu = tonpuu
        self.top_k = top_k
        self.bot = Bot(engine, player_id)
        self.lock = threading.Lock()
        self.last_used = time.monotonic()

    def react_batch(self, events: list[dict[str, Any]], top_k: int | None = None) -> dict[str, Any]:
        with self.lock:
            self.last_used = time.monotonic()
            k = top_k if top_k is not None else self.top_k
            last_reaction: dict[str, Any] | None = None
            last_probs: list[float] | None = None
            last_mask: list[bool] | None = None

            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ev_type = ev.get("type")
                if ev_type == "start_game" and "id" in ev:
                    new_id = int(ev["id"])
                    if new_id != self.player_id:
                        self.player_id = new_id
                        self.bot = Bot(self.engine, self.player_id)
                if self.tonpuu and ev_type == "start_kyoku":
                    ev = dict(ev)
                    ev["tonpuu"] = True

                self.engine.clear_last()
                raw = self.bot.react(json.dumps(ev, separators=(",", ":")))
                if self.engine.last_probs is not None:
                    last_probs = self.engine.last_probs
                    last_mask = self.engine.last_mask
                if raw:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            last_reaction = parsed
                    except json.JSONDecodeError:
                        pass

            reaction = last_reaction if last_reaction is not None else {"type": "none"}
            if last_probs is not None and last_mask is not None:
                meta = reaction.get("meta")
                if not isinstance(meta, dict):
                    meta = {}
                meta["show"] = build_hud_show(last_probs, last_mask, top_k=k)
                reaction["meta"] = meta
            return reaction


class ServerState:
    def __init__(self, model: TileTransformer | None, device: str, rule_mode: bool, ckpt_label: str):
        self.model = model
        self.device = device
        self.rule_mode = rule_mode
        self.ckpt_label = ckpt_label
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def _make_engine(self):
        if self.rule_mode or self.model is None:
            return RecordingRuleEngine(name="mjtf-rule")
        return RecordingTFEngine(
            self.model,
            device=self.device,
            name="mjtf",
            enable_amp=(self.device == "cuda"),
        )

    def get_or_create(
        self,
        session_id: str | None,
        player_id: int,
        tonpuu: bool = False,
        top_k: int = 5,
    ) -> tuple[str, Session]:
        with self.lock:
            self._gc_locked()
            if session_id and session_id in self.sessions:
                return session_id, self.sessions[session_id]
            sid = session_id or uuid.uuid4().hex
            sess = Session(self._make_engine(), player_id=player_id, tonpuu=tonpuu, top_k=top_k)
            self.sessions[sid] = sess
            return sid, sess

    def delete(self, session_id: str):
        with self.lock:
            self.sessions.pop(session_id, None)

    def _gc_locked(self, max_idle_s: float = 7200.0):
        now = time.monotonic()
        stale = [sid for sid, s in self.sessions.items() if now - s.last_used > max_idle_s]
        for sid in stale:
            self.sessions.pop(sid, None)


def make_handler(state: ServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args):
            sys.stderr.write(f"[serve_akagi] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, code: int, obj: dict[str, Any]):
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "mode": "rule" if state.rule_mode else "model",
                        "ckpt": state.ckpt_label,
                        "device": state.device,
                        "sessions": len(state.sessions),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            try:
                data = self._read_json()
            except Exception as ex:
                self._send_json(400, {"error": f"bad_json: {ex}"})
                return

            if self.path == "/session":
                player_id = int(data.get("player_id", 0))
                tonpuu = bool(data.get("tonpuu", False))
                top_k = int(data.get("top_k", 5))
                sid, _ = state.get_or_create(None, player_id=player_id, tonpuu=tonpuu, top_k=top_k)
                self._send_json(200, {"session_id": sid})
                return

            if self.path == "/react":
                sid = data.get("session_id")
                player_id = int(data.get("player_id", 0))
                tonpuu = bool(data.get("tonpuu", False))
                top_k = int(data.get("top_k", 5))
                events = data.get("events", [])
                if not isinstance(events, list):
                    self._send_json(400, {"error": "events must be a list"})
                    return
                try:
                    sid, sess = state.get_or_create(sid, player_id=player_id, tonpuu=tonpuu, top_k=top_k)
                    reaction = sess.react_batch(events, top_k=top_k)
                    if any(isinstance(e, dict) and e.get("type") == "end_game" for e in events):
                        state.delete(sid)
                    self._send_json(200, {"session_id": sid, "reaction": reaction})
                except Exception as ex:
                    import traceback

                    traceback.print_exc(file=sys.stderr)
                    self._send_json(500, {"error": str(ex), "reaction": {"type": "none"}})
                return

            self._send_json(404, {"error": "not_found"})

        def do_DELETE(self):
            if self.path.startswith("/session/"):
                sid = self.path.split("/session/", 1)[1]
                state.delete(sid)
                self._send_json(200, {"ok": True})
                return
            self._send_json(404, {"error": "not_found"})

    return Handler


def load_model(ckpt_path: str, device: str) -> TileTransformer:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TileTransformer(**st["cfg"]["model"]).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="HTTP inference server for Akagi v3 mjai plugin")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--ckpt", default=os.environ.get("MJTF_CKPT", os.path.join(ROOT, "models", "final_rl_it40.pth")))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--rule", action="store_true", help="Use RuleEngine (no checkpoint required; for bridge testing)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("MJTF_THREADS", "4")))
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if args.rule:
        model = None
        label = "RuleEngine"
        sys.stderr.write("[serve_akagi] Starting in --rule mode (no model weights loaded)\n")
    else:
        if not os.path.isfile(args.ckpt):
            sys.stderr.write(f"[serve_akagi] ERROR: checkpoint not found: {args.ckpt}\n")
            sys.stderr.write("[serve_akagi] Download final_rl_it40.pth to models/ or pass --rule for testing.\n")
            sys.exit(2)
        t0 = time.monotonic()
        model = load_model(args.ckpt, dev)
        label = os.path.basename(args.ckpt)
        sys.stderr.write(f"[serve_akagi] Loaded {args.ckpt} on {dev} in {time.monotonic() - t0:.2f}s\n")
    sys.stderr.flush()

    state = ServerState(model=model, device=dev, rule_mode=args.rule, ckpt_label=label)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    sys.stderr.write(f"[serve_akagi] Listening on http://{args.host}:{args.port}\n")
    sys.stderr.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
