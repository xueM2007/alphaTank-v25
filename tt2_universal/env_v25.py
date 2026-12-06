"""Gymnasium and multi-agent interfaces to the V2.5 bounce-aware TT2 workers."""

from __future__ import annotations

from collections.abc import Mapping
import operator
from pathlib import Path
import struct
import subprocess
import weakref

import gymnasium as gym
from gymnasium.error import ResetNeeded
import numpy as np

from .obs_v25 import HEADER_DIM, META_DIM, OBS_V25_FLAT_DIM, make_obs_v25_space, unpack_seat_packet_v25
from .rewards import SeatRewardTracker

AVAILABLE_BOTS_V25 = (
    "gpt62",
    "gpt15",
    "gpt13",
    "cppo2",
    "gpt08",
    "gpt02",
    "ppos",
    "smart",
    "aggro",
    "idle",
    "human_erratic",
    "human_ricochet",
)
HOLDOUT_BOTS_V25 = (
    "holdout_sniper_ricochet",
    "holdout_rush_suppressor",
    "holdout_defensive_kiter",
    "holdout_stochastic_mixer",
)
ALL_HOLDOUT_BOTS_V25 = AVAILABLE_BOTS_V25 + HOLDOUT_BOTS_V25

_ROLE_IDS_V25 = {name: index for index, name in enumerate(AVAILABLE_BOTS_V25)} | {"external": -1}
_HOLDOUT_ROLE_IDS_V25 = {name: index for index, name in enumerate(ALL_HOLDOUT_BOTS_V25)} | {"external": -1}

_MODES = {"none": 0, "countdown_only": 1, "full": 2}
_PLAYER_COUNTS = (2, 4, 6, 9)
_BRIDGE_V25 = Path(__file__).with_name("bridge_v25.js").resolve()
_RESET = struct.Struct("<BiBiB9b")
_STEP = struct.Struct("<BB" + "bbB" * 9)
_SEAT_FLOATS = META_DIM + OBS_V25_FLAT_DIM
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _close_worker(worker):
    try:
        if worker.poll() is None:
            try:
                worker.stdin.write(b"\x03")
                worker.stdin.flush()
            except OSError:
                pass
            try:
                worker.wait(timeout=1)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    finally:
        for stream in (worker.stdin, worker.stdout, worker.stderr):
            stream.close()


def _integer(value, low, high, name):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if not low <= result <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return result


def _mode_id(mode):
    if isinstance(mode, str):
        if mode not in _MODES:
            raise ValueError(f"Unknown fast-forward mode {mode!r}")
        return _MODES[mode]
    return _integer(mode, 0, 2, "fast_forward_mode")


def _mode_flags_v25(fast_forward, action_assist="none"):
    if action_assist != "none":
        raise ValueError(f"V2.5 only supports raw action_assist='none', got {action_assist!r}")
    return _mode_id(fast_forward)


class TT2SessionV25:
    """Multi-agent session connecting to bridge_v25.js with V2.5 bounce-aware observations."""

    _ROLE_MAP = _ROLE_IDS_V25
    _HOLD_ARG: tuple[str, ...] = ()

    def __init__(self, max_round_frames=3600, reward_config=None):
        self.max_round_frames = _integer(max_round_frames, 1, 2**31 - 1, "max_round_frames")
        self.reward_config = reward_config
        self.n_players = None
        self.round_frames = 0
        self.round_ended = False
        self.external_seats = ()
        self._worker = subprocess.Popen(
            ["node", str(_BRIDGE_V25), *self._HOLD_ARG],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
        )
        self._finalizer = weakref.finalize(self, _close_worker, self._worker)

    @property
    def worker_pid(self):
        return self._worker.pid

    def _worker_error(self, message):
        try:
            self._worker.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            self._worker.kill()
            self._worker.wait()
        stderr = self._worker.stderr.read().decode("utf-8", errors="replace").strip()
        return RuntimeError(f"{message}. Node stderr: {stderr or '(empty)'}")

    def _read_exact(self, n):
        data = self._worker.stdout.read(n)
        if len(data) == n:
            return data
        result = bytearray(data)
        while len(result) < n:
            chunk = self._worker.stdout.read(n - len(result))
            if not chunk:
                raise self._worker_error(f"TT2 V2.5 worker returned {len(result)} of {n} expected bytes")
            result.extend(chunk)
        return result

    def _exchange(self, command, seats, n_players):
        if not self._finalizer.alive:
            raise RuntimeError("TT2 V2.5 session is closed")
        try:
            self._worker.stdin.write(command)
            self._worker.stdin.flush()
        except OSError as error:
            raise self._worker_error("Could not write to the TT2 V2.5 worker") from error
        header = np.frombuffer(self._read_exact(HEADER_DIM * 4), dtype="<f4")
        count, ended, players, frames = header
        if count != len(seats) or players != n_players or ended not in (0, 1) or not frames >= 0:
            raise self._worker_error(f"Invalid TT2 V2.5 response header {header.tolist()}")
        values = np.frombuffer(self._read_exact(len(seats) * _SEAT_FLOATS * 4), dtype="<f4")
        self.round_ended = bool(ended)
        self.round_frames = int(frames)
        observations, infos = {}, {}
        for i, seat in enumerate(seats):
            obs, info = unpack_seat_packet_v25(values[i * _SEAT_FLOATS : (i + 1) * _SEAT_FLOATS])
            info.update(seat=seat, n_players=n_players)
            observations[seat], infos[seat] = obs, info
        return observations, infos

    def reset(
        self,
        *,
        seed=None,
        n_players,
        seat_roles,
        fast_forward_mode=0,
        max_round_frames=None,
        action_assist="none",
    ):
        n_players = _integer(n_players, 2, 9, "n_players")
        if isinstance(seat_roles, Mapping):
            if set(seat_roles) != set(range(n_players)):
                raise ValueError("seat_roles must specify every seat from 0 through n_players - 1")
            seat_roles = tuple(seat_roles[seat] for seat in range(n_players))
        else:
            seat_roles = tuple(seat_roles)
        if len(seat_roles) != n_players or any(role not in self._ROLE_MAP for role in seat_roles):
            raise ValueError(f"Unsupported role in seat_roles: {seat_roles!r}")
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        seed = _integer(seed, -2**31, 2**31 - 1, "seed")
        mode = _mode_flags_v25(fast_forward_mode, action_assist)
        limit = self.max_round_frames if max_round_frames is None else _integer(
            max_round_frames, 1, 2**31 - 1, "max_round_frames"
        )
        role_ids = tuple(self._ROLE_MAP[role] for role in seat_roles)
        seats = tuple(seat for seat, role in enumerate(role_ids) if role == -1)
        command = _RESET.pack(1, seed, n_players, limit, mode, *role_ids, *([9] * (9 - n_players)))
        obs, infos = self._exchange(command, seats, n_players)
        self.n_players, self.external_seats = n_players, seats
        self._trackers = {seat: SeatRewardTracker(n_players, self.reward_config) for seat in seats}
        for seat, tracker in self._trackers.items():
            tracker.reset(infos[seat])
        return obs, infos

    def step(self, actions, substeps=1):
        if self.n_players is None or self.round_ended:
            raise ResetNeeded("Reset the TT2 V2.5 session before stepping")
        substeps = _integer(substeps, 1, 255, "substeps")
        slots = [0] * 27
        for seat, action in actions.items():
            seat = _integer(seat, 0, self.n_players - 1, "action seat")
            if seat not in self._trackers:
                raise ValueError(f"Seat {seat} is controlled by an engine bot")
            rot, mov, shoot = action
            slots[3 * seat : 3 * seat + 3] = [
                _integer(rot, -1, 1, "rot"),
                _integer(mov, -1, 1, "mov"),
                _integer(shoot, 0, 1, "shoot"),
            ]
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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TT2HoldoutSessionV25(TT2SessionV25):
    """V2.5 evaluation session with blind holdout bots enabled."""

    _ROLE_MAP = _HOLDOUT_ROLE_IDS_V25
    _HOLD_ARG = ("--holdout",)


class TT2EnvV25(gym.Env):
    """Single-agent Gymnasium wrapper around TT2SessionV25."""

    metadata = {"render_modes": []}

    def __init__(self, n_players=None, player_counts=None, opponent_pool=None, learner_seat="random",
                 max_round_frames=3600, fast_forward_mode="countdown_only", frame_skip=1, reward_config=None):
        super().__init__()
        self.player_counts = tuple(player_counts) if player_counts is not None else (2 if n_players is None else n_players,)
        if not self.player_counts or any(n not in _PLAYER_COUNTS for n in self.player_counts):
            raise ValueError(f"Supported player counts are {_PLAYER_COUNTS}")
        self.opponent_pool = tuple(opponent_pool) if opponent_pool is not None else ("smart", "ppos")
        self.learner_seat = learner_seat
        self.fast_forward_mode = _mode_id(fast_forward_mode)
        self.frame_skip = _integer(frame_skip, 1, 255, "frame_skip")
        self.observation_space = make_obs_v25_space()
        self.action_space = gym.spaces.MultiDiscrete([3, 3, 2])
        self._session = TT2SessionV25(max_round_frames, reward_config)
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        n_players = int(self.np_random.choice(self.player_counts))
        seat = int(self.np_random.integers(n_players)) if self.learner_seat == "random" else int(self.learner_seat)
        opponents = self.np_random.choice(
            self.opponent_pool, size=n_players - 1, replace=len(self.opponent_pool) < n_players - 1
        ).tolist()
        roles = list(opponents)
        roles.insert(seat, "external")
        arena_seed = int(self.np_random.integers(0, 2**31))
        obs, infos = self._session.reset(
            seed=arena_seed, n_players=n_players, seat_roles=roles,
            fast_forward_mode=self.fast_forward_mode, action_assist="none",
        )
        self._episode_seat, self._episode_roles = seat, tuple(roles)
        self._needs_reset = False
        return obs[seat], {**infos[seat], "seat_roles": self._episode_roles, "arena_seed": arena_seed}

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("Call reset() before stepping TT2EnvV25")
        rot, mov, shoot = action
        seat = self._episode_seat
        obs, reward, terminated, truncated, info = self._session.step(
            {seat: (int(rot) - 1, int(mov) - 1, int(shoot))}, self.frame_skip
        )
        self._needs_reset = terminated[seat] or truncated[seat]
        return obs[seat], reward[seat], terminated[seat], truncated[seat], {**info[seat], "seat_roles": self._episode_roles}

    def close(self):
        session = getattr(self, "_session", None)
        if session is not None:
            session.close()
        self._needs_reset = True
