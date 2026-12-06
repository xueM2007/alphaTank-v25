"""Isolated holdout opponent session & Gymnasium env backed by holdout_bridge.js."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import struct
import subprocess
import weakref

import gymnasium as gym
from gymnasium.error import ResetNeeded
import numpy as np

from .env_unified import (
    AVAILABLE_BOTS,
    _MODES,
    _NO_WINDOW,
    _PLAYER_COUNTS,
    _RESET,
    _STEP,
    _SEAT_FLOATS,
    _close_worker,
    _integer,
    _mode_flags,
    _mode_id,
)
from .obs_v2 import HEADER_DIM, make_obs_v2_space, unpack_seat_packet
from .rewards import SeatRewardTracker

HOLDOUT_BOTS = (
    "holdout_sniper_ricochet",
    "holdout_rush_suppressor",
    "holdout_defensive_kiter",
    "holdout_stochastic_mixer",
)
ALL_HOLDOUT_BRIDGE_BOTS = AVAILABLE_BOTS + HOLDOUT_BOTS
_HOLDOUT_ROLE_IDS = {name: idx for idx, name in enumerate(ALL_HOLDOUT_BRIDGE_BOTS)} | {"external": -1}
_HOLDOUT_BRIDGE = Path(__file__).with_name("holdout_bridge.js").resolve()


class TT2HoldoutSession:
    """Multi-agent session connecting to holdout_bridge.js with 4 parameterized holdout bots."""

    def __init__(self, max_round_frames: int = 3600, reward_config=None) -> None:
        self.max_round_frames = _integer(max_round_frames, 1, 2**31 - 1, "max_round_frames")
        self.reward_config = reward_config
        self.n_players = None
        self.round_frames = 0
        self.round_ended = False
        self.external_seats = ()
        self._worker = subprocess.Popen(
            ["node", str(_HOLDOUT_BRIDGE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
        )
        self._finalizer = weakref.finalize(self, _close_worker, self._worker)

    @property
    def worker_pid(self):
        return self._worker.pid

    def _worker_error(self, message: str) -> RuntimeError:
        try:
            self._worker.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            self._worker.kill()
            self._worker.wait()
        stderr = self._worker.stderr.read().decode("utf-8", errors="replace").strip()
        return RuntimeError(f"{message}. Node stderr: {stderr or '(empty)'}")

    def _read_exact(self, n: int):
        data = self._worker.stdout.read(n)
        if len(data) == n:
            return data
        result = bytearray(data)
        while len(result) < n:
            chunk = self._worker.stdout.read(n - len(result))
            if not chunk:
                raise self._worker_error(f"Holdout TT2 worker returned {len(result)} of {n} expected bytes")
            result.extend(chunk)
        return result

    def _exchange(self, command: bytes, seats, n_players: int):
        if not self._finalizer.alive:
            raise RuntimeError("TT2 holdout session is closed")
        try:
            self._worker.stdin.write(command)
            self._worker.stdin.flush()
        except OSError as error:
            raise self._worker_error("Could not write to the TT2 holdout worker") from error
        header = np.frombuffer(self._read_exact(HEADER_DIM * 4), dtype="<f4")
        count, ended, players, frames = header
        if count != len(seats) or players != n_players or ended not in (0, 1) or not frames >= 0:
            raise self._worker_error(f"Invalid TT2 response header {header.tolist()}")
        values = np.frombuffer(self._read_exact(len(seats) * _SEAT_FLOATS * 4), dtype="<f4")
        self.round_ended = bool(ended)
        self.round_frames = int(frames)
        observations, infos = {}, {}
        for i, seat in enumerate(seats):
            obs, info = unpack_seat_packet(values[i * _SEAT_FLOATS : (i + 1) * _SEAT_FLOATS])
            info.update(seat=seat, n_players=n_players)
            observations[seat], infos[seat] = obs, info
        return observations, infos

    def reset(self, *, seed=None, n_players: int, seat_roles, fast_forward_mode: int = 0,
              max_round_frames=None, action_assist="none"):
        n_players = _integer(n_players, 2, 9, "n_players")
        if isinstance(seat_roles, Mapping):
            seat_roles = tuple(seat_roles[seat] for seat in range(n_players))
        else:
            seat_roles = tuple(seat_roles)
        if len(seat_roles) != n_players or any(role not in _HOLDOUT_ROLE_IDS for role in seat_roles):
            raise ValueError(f"Unknown holdout seat_roles {seat_roles!r}")
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        seed = _integer(seed, -2**31, 2**31 - 1, "seed")
        mode = _mode_flags(fast_forward_mode, action_assist)
        limit = self.max_round_frames if max_round_frames is None else _integer(max_round_frames, 1, 2**31 - 1, "max_round_frames")
        role_ids = tuple(_HOLDOUT_ROLE_IDS[role] for role in seat_roles)
        seats = tuple(seat for seat, role in enumerate(role_ids) if role == -1)
        command = _RESET.pack(1, seed, n_players, limit, mode, *role_ids, *([9] * (9 - n_players)))
        obs, infos = self._exchange(command, seats, n_players)
        self.n_players, self.external_seats = n_players, seats
        self._trackers = {seat: SeatRewardTracker(n_players, self.reward_config) for seat in seats}
        for seat, tracker in self._trackers.items():
            tracker.reset(infos[seat])
        return obs, infos

    def step(self, actions, substeps: int = 1):
        if self.n_players is None or self.round_ended:
            raise ResetNeeded("Reset the TT2 holdout session before stepping")
        substeps = _integer(substeps, 1, 255, "substeps")
        slots = [0] * 27
        for seat, action in actions.items():
            seat = _integer(seat, 0, self.n_players - 1, "action seat")
            rot, mov, shoot = action
            slots[3 * seat : 3 * seat + 3] = [_integer(rot, -1, 1, "rot"), _integer(mov, -1, 1, "mov"), _integer(shoot, 0, 1, "shoot")]
        obs, infos = self._exchange(_STEP.pack(2, substeps, *slots), self.external_seats, self.n_players)
        rewards, terminated, truncated = {}, {}, {}
        for seat, tracker in self._trackers.items():
            info = infos[seat]
            rewards[seat] = tracker.update(info)
            truncated[seat] = info["timeout_survivor"]
            terminated[seat] = tracker.settled and not truncated[seat]
        return obs, rewards, terminated, truncated, infos

    def close(self):
        self._finalizer()


class TT2HoldoutUnifiedEnv(gym.Env):
    """Drop-in replacement for TT2UnifiedEnv connected to holdout_bridge.js."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_players=None,
        player_counts=None,
        opponent_pool=None,
        learner_seat="random",
        max_round_frames=3600,
        fast_forward_mode="countdown_only",
        frame_skip=1,
        reward_config=None,
        action_assist="none",
    ) -> None:
        super().__init__()
        self.player_counts = tuple(player_counts) if player_counts is not None else (2 if n_players is None else n_players,)
        if not self.player_counts or any(n not in _PLAYER_COUNTS for n in self.player_counts):
            raise ValueError(f"Supported player counts are {_PLAYER_COUNTS}")
        self.opponent_pool = tuple(opponent_pool) if opponent_pool is not None else HOLDOUT_BOTS
        if not self.opponent_pool or any(bot not in ALL_HOLDOUT_BRIDGE_BOTS for bot in self.opponent_pool):
            raise ValueError(f"Invalid opponent_pool {self.opponent_pool!r}")
        if learner_seat != "random":
            learner_seat = _integer(learner_seat, 0, min(self.player_counts) - 1, "learner_seat")
        self.learner_seat = learner_seat
        self.fast_forward_mode = _mode_id(fast_forward_mode)
        self.action_assist = action_assist
        self.frame_skip = _integer(frame_skip, 1, 255, "frame_skip")
        self.observation_space = make_obs_v2_space()
        self.action_space = gym.spaces.MultiDiscrete([3, 3, 2])
        self._session = TT2HoldoutSession(max_round_frames, reward_config)
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        n_players = int(self.np_random.choice(self.player_counts)) if options.get("n_players") is None else int(options["n_players"])
        seat = options.get("learner_seat", self.learner_seat)
        seat = int(self.np_random.integers(n_players)) if seat == "random" else _integer(seat, 0, n_players - 1, "learner_seat")
        opponents = tuple(self.np_random.choice(self.opponent_pool, size=n_players - 1, replace=True).tolist())
        roles = list(opponents)
        roles.insert(seat, "external")
        arena_seed = int(self.np_random.integers(0, 2**31))
        obs, infos = self._session.reset(
            seed=arena_seed, n_players=n_players, seat_roles=roles, fast_forward_mode=self.fast_forward_mode,
            action_assist=self.action_assist,
        )
        self._episode_seat, self._episode_roles = seat, tuple(roles)
        self._needs_reset = False
        return obs[seat], {**infos[seat], "seat_roles": self._episode_roles, "arena_seed": arena_seed}

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("Call reset() before stepping TT2HoldoutUnifiedEnv")
        rot, mov, shoot = action
        rot = _integer(rot, 0, 2, "rot") - 1
        mov = _integer(mov, 0, 2, "mov") - 1
        seat = self._episode_seat
        obs, reward, terminated, truncated, info = self._session.step({seat: (rot, mov, shoot)}, self.frame_skip)
        self._needs_reset = terminated[seat] or truncated[seat]
        return obs[seat], reward[seat], terminated[seat], truncated[seat], {**info[seat], "seat_roles": self._episode_roles}

    def close(self):
        session = getattr(self, "_session", None)
        if session is not None:
            session.close()
        self._needs_reset = True

    def __del__(self):
        self.close()
