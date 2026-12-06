"""Real-time Web Spectator & Interactive Arena Server for alphaTank AI Battles."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(WEB_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

LEGACY_BACKEND_AVAILABLE = os.path.isfile(os.path.join(ROOT_DIR, "gpt_arena", "eval_arena.py"))
if LEGACY_BACKEND_AVAILABLE:
    import pygame
    import torch

    import configs.config_basic as cfg
    import env.gaming_env as ge
    from configs.config_basic import GRID_SIZE, HEIGHT, MAX_BULLETS, WIDTH
    from env.bots.bot_factory import BotFactory
    from env.gaming_env import GamingENV
    from env.gym_env import MultiAgentEnv
    from gpt_arena.eval_arena import PPOOpponentRunner, ensure_headless_pygame, load_bot_class

INDEX_HTML_PATH = os.path.join(WEB_DIR, "index.html")
PID_PATH = os.path.join(WEB_DIR, "server.pid")


def build_rosters() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Discover available GPT Champions, RL PPO Bosses, and built-in bots on disk."""
    gpt_entries = [
        ("gpt_best", "GPTTankBot (Gen 16 最终冠军)", os.path.join(ROOT_DIR, "gpt_arena", "gpt_bot_best.py")),
        ("champ_13", "Champion Gen 13 (99.53分 冻结王)", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_13.py")),
        ("cand_15", "Candidate Gen 15 (108/108 快测)", os.path.join(ROOT_DIR, "gpt_arena", "candidates", "gen_15_instant_hit.py")),
        ("champ_08", "Champion Gen 8", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_08.py")),
        ("champ_06", "Champion Gen 6", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_06.py")),
        ("champ_05", "Champion Gen 5", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_05.py")),
        ("champ_02", "Champion Gen 2", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_02.py")),
        ("champ_00", "Baseline Gen 0 (Smart)", os.path.join(ROOT_DIR, "gpt_arena", "champions", "champ_gen_00.py")),
    ]
    heuristic_entries = [
        ("smart", "Built-in SmartStrategyBot", None),
        ("aggressive", "Built-in AggressiveBot", None),
        ("defensive", "Built-in DefensiveBot", None),
        ("dodge", "Built-in DodgeBot", None),
        ("random", "Built-in RandomBot", None),
    ]
    ppo_entries = [
        ("ppo_vs_smart", "PPO vs Smart (最强预训练 RL · 61墙)", os.path.join(ROOT_DIR, "demo_checkpoints", "single_ppo_vs_bots", "ppo_agent_vs_smart.pt")),
        ("counter_ppo_v2", "Counter-PPO v2 (Phase 3 专杀魔王)", os.path.join(ROOT_DIR, "gpt_arena", "counter_bosses", "ppo_counter_v2.pt")),
        ("counter_ppo_v1", "Counter-PPO v1 (Phase 2 专杀魔王)", os.path.join(ROOT_DIR, "gpt_arena", "counter_bosses", "ppo_counter_v1.pt")),
        ("ppo_vs_aggressive", "PPO vs Aggressive (RL · 八角笼)", os.path.join(ROOT_DIR, "demo_checkpoints", "single_ppo_vs_bots", "ppo_agent_vs_aggressive.pt")),
        ("ppo_vs_defensive", "PPO vs Defensive (RL · 八角笼)", os.path.join(ROOT_DIR, "demo_checkpoints", "single_ppo_vs_bots", "ppo_agent_vs_defensive.pt")),
    ]

    t1_roster: List[Dict[str, Any]] = []
    for bid, label, path in gpt_entries:
        if os.path.exists(path):
            t1_roster.append({"id": bid, "label": label, "kind": "gpt", "path": path})
    for bid, label, _ in heuristic_entries:
        t1_roster.append({"id": bid, "label": label, "kind": "builtin", "path": None})

    t2_roster: List[Dict[str, Any]] = []
    for bid, label, path in ppo_entries:
        if os.path.exists(path):
            t2_roster.append({"id": bid, "label": label, "kind": "ppo", "path": path})
    for item in t1_roster:
        t2_roster.append(dict(item))
    t2_roster.append({"id": "human", "label": "人类玩家 (WASD / 方向键 + 空格)", "kind": "human", "path": None})

    return t1_roster, t2_roster


class ArenaManager:
    """Thread-safe alphaTank real-time simulation loop and state publisher."""

    MAX_STEPS = 1200

    def __init__(self) -> None:
        ensure_headless_pygame()
        self.t1_roster, self.t2_roster = build_rosters()
        self.t1_map = {x["id"]: x for x in self.t1_roster}
        self.t2_map = {x["id"]: x for x in self.t2_roster}

        self.lock = threading.Lock()
        self.sim_ticks = [1000]
        pygame.time.get_ticks = lambda: self.sim_ticks[0]

        self.t1_id = "gpt_best" if "gpt_best" in self.t1_map else self.t1_roster[0]["id"]
        self.t2_id = "ppo_vs_smart" if "ppo_vs_smart" in self.t2_map else self.t2_roster[0]["id"]
        self.map_mode = "auto"  # auto | battlefield | octagon
        self.speed = 1.0
        self.paused = False

        self.round_num = 0
        self.step_num = 0
        self.score = [0, 0]
        self.draws = 0
        self.kill_feed: List[Dict[str, Any]] = []
        self.banner: Optional[str] = None
        self.hold_frames = 0
        self.explosion: Optional[Dict[str, Any]] = None
        self.last_ms = [0.0, 0.0]

        self.human_keys = {"left": False, "right": False, "up": False, "down": False, "shoot": False}

        self._gym_env: Optional[MultiAgentEnv] = None
        self._game_env: Optional[GamingENV] = None
        self._bot1 = None
        self._bot2 = None
        self._ppo_runner: Optional[PPOOpponentRunner] = None
        self._last_obs = None
        self._is_ppo_match = False
        self._map_locked = False
        self._map_label = "61墙掩体战场"
        self._walls_cache: List[List[int]] = []

        self._latest_state: Dict[str, Any] = {}
        self._latest_json: str = "{}"
        self._state_seq = 0
        self._stop_event = threading.Event()

        self._start_new_round(increment_round=True)
        self._publish_snapshot()

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _create_bot_instance(self, entry: Dict[str, Any], tank):
        if entry["kind"] == "gpt":
            cls = load_bot_class(entry["path"], "GPTTankBot")
            return cls(tank)
        return BotFactory.create_bot(entry["id"], tank)

    def _start_new_round(self, increment_round: bool = True) -> None:
        if increment_round:
            self.round_num += 1
        self.step_num = 0
        self.sim_ticks[0] = 1000
        self.banner = None
        self.hold_frames = 0
        self.explosion = None
        self.last_ms = [0.0, 0.0]

        e1 = self.t1_map[self.t1_id]
        e2 = self.t2_map[self.t2_id]
        self._is_ppo_match = (e2["kind"] == "ppo")

        if self._is_ppo_match:
            ckpt = e2["path"]
            sd = torch.load(ckpt, map_location="cpu")
            ckpt_obs_dim = int(sd["critic.0.weight"].shape[1])
            use_oct = (ckpt_obs_dim == 388)
            self._map_locked = True
            self._map_label = "40墙八角笼 (PPO锁定)" if use_oct else "61墙掩体战场 (PPO锁定)"
            cfg.USE_OCTAGON = use_oct
            ge.USE_OCTAGON = use_oct

            self._gym_env = MultiAgentEnv(mode="bot_agent", type="inference", bot_type="smart")
            obs, _ = self._gym_env.reset()
            self._game_env = self._gym_env.game_env
            obs_dim = self._gym_env.observation_space.shape[0] // self._gym_env.num_tanks
            act_dim = self._gym_env.action_space.nvec[:3]

            # Keep PPO running stats across rounds for same opponent, reset if opponent changed
            if (
                self._ppo_runner is None
                or getattr(self._ppo_runner, "_ckpt_path", None) != ckpt
                or self._ppo_runner.obs_dim != obs_dim
            ):
                self._ppo_runner = PPOOpponentRunner(ckpt, obs_dim, act_dim, obs_index=1)
                self._ppo_runner._ckpt_path = ckpt

            self._last_obs = obs
            self._game_env.tanks[0].last_shot_time = -1000
            self._game_env.tanks[1].last_shot_time = -1000
            self._bot1 = self._create_bot_instance(e1, self._game_env.tanks[0])
            self._bot2 = None

            class _WebBotProxy:
                def __init__(self, manager: ArenaManager, bot):
                    self._m = manager
                    self._bot = bot
                    self.state = "web"
                    self.stuck_timer = 0
                    self.target = None

                def get_action(self):
                    t0 = time.perf_counter()
                    act = self._bot.get_action()
                    self._m.last_ms[0] = (time.perf_counter() - t0) * 1000.0
                    return [int(act[0]), int(act[1]), int(act[2])]

            self._game_env.bot = _WebBotProxy(self, self._bot1)
        else:
            use_oct = (self.map_mode == "octagon")
            self._map_locked = False
            self._map_label = "40墙八角笼" if use_oct else "61墙掩体战场"
            cfg.USE_OCTAGON = use_oct
            ge.USE_OCTAGON = use_oct

            self._gym_env = None
            self._ppo_runner = None
            self._game_env = GamingENV(mode="bot_vs_bot")
            self._game_env.tanks[0].last_shot_time = -1000
            self._game_env.tanks[1].last_shot_time = -1000
            self._bot1 = self._create_bot_instance(e1, self._game_env.tanks[0])
            self._bot2 = None if e2["kind"] == "human" else self._create_bot_instance(e2, self._game_env.tanks[1])

        self._walls_cache = [[int(round(w.x)), int(round(w.y)), int(round(w.size))] for w in self._game_env.walls]

    def _human_action(self) -> List[int]:
        k = self.human_keys
        rot = 0 if k["left"] and not k["right"] else (2 if k["right"] and not k["left"] else 1)
        mov = 2 if k["up"] and not k["down"] else (0 if k["down"] and not k["up"] else 1)
        shoot = 1 if k["shoot"] else 0
        return [rot, mov, shoot]

    def _step_once(self) -> None:
        if self.hold_frames > 0:
            self.hold_frames -= 1
            if self.explosion:
                self.explosion["timer"] += 1
            if self.hold_frames == 0:
                self._start_new_round(increment_round=True)
            return

        self.step_num += 1
        self.sim_ticks[0] = 1000 + self.step_num * 17
        game_env = self._game_env
        assert game_env is not None

        if self._is_ppo_match:
            assert self._gym_env is not None and self._ppo_runner is not None
            t0 = time.perf_counter()
            ppo_act = self._ppo_runner.act(self._last_obs, self._gym_env.num_tanks)
            self.last_ms[1] = (time.perf_counter() - t0) * 1000.0
            self._last_obs, _, done, _, _ = self._gym_env.step([ppo_act])
        else:
            t0 = time.perf_counter()
            a1 = self._bot1.get_action()
            self.last_ms[0] = (time.perf_counter() - t0) * 1000.0
            a1 = [int(a1[0]), int(a1[1]), int(a1[2])]

            if self._bot2 is None:
                a2 = self._human_action()
                self.last_ms[1] = 0.0
            else:
                t1 = time.perf_counter()
                a2 = self._bot2.get_action()
                self.last_ms[1] = (time.perf_counter() - t1) * 1000.0
                a2 = [int(a2[0]), int(a2[1]), int(a2[2])]

            game_env.step([a1, a2])
            done = (not game_env.tanks[0].alive) or (not game_env.tanks[1].alive)

        t_green = game_env.tanks[0]
        t_red = game_env.tanks[1]
        if done or not t_green.alive or not t_red.alive or self.step_num >= self.MAX_STEPS:
            n1 = self.t1_map[self.t1_id]["label"].split(" (")[0]
            n2 = self.t2_map[self.t2_id]["label"].split(" (")[0]
            if t_green.alive and not t_red.alive:
                self.score[0] += 1
                self.banner = f"GREEN WINS · {n1} 击毁对手！"
                self.explosion = {"x": round(t_red.x, 1), "y": round(t_red.y, 1), "timer": 0, "color": "#ff4d6d"}
                winner_tag = "GREEN"
            elif t_red.alive and not t_green.alive:
                self.score[1] += 1
                self.banner = f"RED WINS · {n2} 胜出！"
                self.explosion = {"x": round(t_green.x, 1), "y": round(t_green.y, 1), "timer": 0, "color": "#2ef2a4"}
                winner_tag = "RED"
            else:
                self.draws += 1
                self.banner = "DRAW · 回合平局"
                self.explosion = None
                winner_tag = "DRAW"

            self.kill_feed.insert(0, {
                "round": self.round_num,
                "winner": winner_tag,
                "steps": self.step_num,
                "t1": n1,
                "t2": n2,
            })
            self.kill_feed = self.kill_feed[:12]
            self.hold_frames = 28

    def _publish_snapshot(self) -> None:
        game_env = self._game_env
        assert game_env is not None

        tanks_data = []
        for idx, tk in enumerate(game_env.tanks):
            active_bullets = sum(1 for b in game_env.bullets if b.owner == tk)
            tanks_data.append({
                "idx": idx,
                "x": round(float(tk.x), 2),
                "y": round(float(tk.y), 2),
                "angle": round(float(tk.angle), 2),
                "alive": bool(tk.alive),
                "in_buff": bool(tk.in_buff_zone),
                "in_debuff": bool(tk.in_debuff_zone),
                "active_bullets": active_bullets,
                "max_bullets": int(getattr(tk, "max_bullets", MAX_BULLETS)),
                "ms": round(self.last_ms[idx], 3),
            })

        bullets_data = []
        for b in game_env.bullets:
            owner_idx = 0 if b.owner == game_env.tanks[0] else 1
            bullets_data.append({
                "x": round(float(b.x), 2),
                "y": round(float(b.y), 2),
                "dx": round(float(b.dx), 4),
                "dy": round(float(b.dy), 4),
                "owner": owner_idx,
                "bounces": int(b.bounces),
            })

        state = {
            "seq": self._state_seq + 1,
            "width": WIDTH,
            "height": HEIGHT,
            "grid_size": GRID_SIZE,
            "round": self.round_num,
            "step": self.step_num,
            "max_steps": self.MAX_STEPS,
            "paused": self.paused,
            "speed": self.speed,
            "t1_id": self.t1_id,
            "t2_id": self.t2_id,
            "t1_name": self.t1_map[self.t1_id]["label"],
            "t2_name": self.t2_map[self.t2_id]["label"],
            "is_human": self.t2_id == "human",
            "map_mode": self.map_mode,
            "map_label": self._map_label,
            "map_locked": self._map_locked,
            "score": list(self.score),
            "draws": self.draws,
            "banner": self.banner,
            "explosion": self.explosion,
            "tanks": tanks_data,
            "bullets": bullets_data,
            "walls": self._walls_cache,
            "buff_zones": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in game_env.buff_zones],
            "debuff_zones": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in game_env.debuff_zones],
            "kill_feed": self.kill_feed,
        }
        self._state_seq += 1
        self._latest_state = state
        self._latest_json = json.dumps(state, separators=(",", ":"), ensure_ascii=False)

    def _run_loop(self) -> None:
        tick_interval = 1.0 / 30.0
        accum = 0.0
        last_t = time.perf_counter()

        while not self._stop_event.is_set():
            now = time.perf_counter()
            dt = min(0.1, now - last_t)
            last_t = now

            with self.lock:
                if not self.paused:
                    accum += self.speed * (dt / tick_interval)
                    steps_to_run = min(6, int(accum))
                    if steps_to_run > 0:
                        accum -= steps_to_run
                        for _ in range(steps_to_run):
                            self._step_once()
                            if self.hold_frames == 28:
                                break
                        self._publish_snapshot()
                else:
                    accum = 0.0

            sleep_for = tick_interval - (time.perf_counter() - now)
            if sleep_for > 0.002:
                time.sleep(sleep_for)

    def get_roster_payload(self) -> str:
        with self.lock:
            payload = {
                "t1_roster": [{"id": x["id"], "label": x["label"], "kind": x["kind"]} for x in self.t1_roster],
                "t2_roster": [{"id": x["id"], "label": x["label"], "kind": x["kind"]} for x in self.t2_roster],
                "t1_id": self.t1_id,
                "t2_id": self.t2_id,
                "map_mode": self.map_mode,
                "speed": self.speed,
            }
            return json.dumps(payload, ensure_ascii=False)

    def get_latest_json(self) -> Tuple[int, str]:
        with self.lock:
            return self._state_seq, self._latest_json

    def set_config(self, t1_id: str, t2_id: str, map_mode: str = "auto") -> None:
        with self.lock:
            if t1_id in self.t1_map:
                self.t1_id = t1_id
            if t2_id in self.t2_map:
                self.t2_id = t2_id
            if map_mode in ("auto", "battlefield", "octagon"):
                self.map_mode = map_mode
            self.round_num = 0
            self.score = [0, 0]
            self.draws = 0
            self.kill_feed = []
            self.paused = False
            self._start_new_round(increment_round=True)
            self._publish_snapshot()

    def control(self, action: str, value: Any = None) -> None:
        with self.lock:
            if action == "toggle_pause":
                self.paused = not self.paused
            elif action == "next_round":
                self.paused = False
                self._start_new_round(increment_round=True)
            elif action == "reset_score":
                self.round_num = 0
                self.score = [0, 0]
                self.draws = 0
                self.kill_feed = []
                self._start_new_round(increment_round=True)
            elif action == "set_speed" and value is not None:
                self.speed = max(0.25, min(6.0, float(value)))
            self._publish_snapshot()

    def set_human_input(self, keys: Dict[str, Any]) -> None:
        with self.lock:
            for k in self.human_keys:
                if k in keys:
                    self.human_keys[k] = bool(keys[k])


ARENA: Optional[ArenaManager] = None


class ArenaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(INDEX_HTML_PATH, "rb") as f:
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", f.read())
            return

        if path.endswith(".js"):
            rel = path.lstrip("/")
            cand = os.path.realpath(os.path.join(WEB_DIR, rel))
            web_real = os.path.realpath(WEB_DIR)
            if cand.startswith(web_real + os.sep) and os.path.isfile(cand):
                with open(cand, "rb") as f:
                    self._send_bytes(HTTPStatus.OK, "application/javascript; charset=utf-8", f.read())
                return

        if ARENA is None and path.startswith("/api/"):
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Optional simulation backend is unavailable")
            return

        if path == "/api/roster":
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", ARENA.get_roster_payload().encode("utf-8"))
            return

        if path == "/api/state":
            _, payload = ARENA.get_latest_json()
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", payload.encode("utf-8"))
            return

        if path == "/api/stream":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    seq, payload = ARENA.get_latest_json()
                    if seq != last_seq:
                        last_seq = seq
                        msg = f"data: {payload}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                    time.sleep(0.025)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self) -> None:
        if ARENA is None:
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Optional simulation backend is unavailable")
            return
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json()
        except Exception as e:
            self._send_bytes(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(e)}).encode("utf-8"))
            return

        if path == "/api/config":
            ARENA.set_config(
                str(body.get("t1_id", "")),
                str(body.get("t2_id", "")),
                str(body.get("map_mode", "auto")),
            )
            self._send_bytes(HTTPStatus.OK, "application/json", b'{"ok":true}')
            return

        if path == "/api/control":
            ARENA.control(str(body.get("action", "")), body.get("value"))
            self._send_bytes(HTTPStatus.OK, "application/json", b'{"ok":true}')
            return

        if path == "/api/input":
            ARENA.set_human_input(body)
            self._send_bytes(HTTPStatus.OK, "application/json", b'{"ok":true}')
            return

        self._send_bytes(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"unknown endpoint"}')


def main() -> None:
    global ARENA
    parser = argparse.ArgumentParser(description="AI Tank Battle Web Arena Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if LEGACY_BACKEND_AVAILABLE:
        ARENA = ArenaManager()
        with open(PID_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))

    server = ThreadingHTTPServer((args.host, args.port), ArenaHandler)
    print(f"[WebArena] Serving on http://{args.host}:{args.port} (PID={os.getpid()})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
