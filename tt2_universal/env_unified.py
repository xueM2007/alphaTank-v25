"""Gymnasium and multi-agent interfaces to the persistent TT2 worker."""

from collections.abc import Mapping
import operator
from pathlib import Path
import struct
import subprocess
import weakref

import gymnasium as gym
from gymnasium.error import ResetNeeded
import numpy as np

from .obs_v2 import HEADER_DIM, META_DIM, OBS_V2_FLAT_DIM, make_obs_v2_space, unpack_seat_packet
from .rewards import SeatRewardTracker

AVAILABLE_BOTS = ("gpt62", "gpt15", "gpt13", "cppo2", "gpt08", "gpt02", "ppos", "smart", "aggro", "idle")
_ROLE_IDS = {name: index for index, name in enumerate(AVAILABLE_BOTS)} | {"external": -1}
_MODES = {"none": 0, "countdown_only": 1, "full": 2}
_ASSIST_MODES = {
    "none": 0, "physics": 1, "duel_hybrid": 2, "duel_planner": 3,
    "crowd_hybrid": 4, "crowd_planner": 5, "crowd_survival": 6,
}
_PLAYER_COUNTS = (2, 4, 6, 9)
_DEFAULT_POOL = tuple(reversed(AVAILABLE_BOTS))
_BRIDGE = Path(__file__).with_name("bridge_unified.js").resolve()
_RESET = struct.Struct("<BiBiB9b")
_STEP = struct.Struct("<BB" + "bbB" * 9)
_SEAT_FLOATS = META_DIM + OBS_V2_FLAT_DIM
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


def _mode_flags(fast_forward, action_assist):
    if action_assist not in _ASSIST_MODES:
        raise ValueError(f"Unknown action assist mode {action_assist!r}")
    return _mode_id(fast_forward) | (_ASSIST_MODES[action_assist] << 2)


class TT2MultiAgentSession:
    """One Node worker with stable integer seat IDs and signed raw actions.

    RESET returns observation and info dictionaries keyed by external seat.
    STEP holds each action for up to `substeps` frames. Omitted external
    actions are idle. Keep stepping until `round_ended` when tracking a full
    match. Eliminated seats remain in packets and their in-flight rounds can
    still register kills. A death during the final countdown settles with
    the round, so a delayed double knockout can change the outcome.
    """

    def __init__(self, max_round_frames=3600, reward_config=None):
        self.max_round_frames = _integer(max_round_frames, 1, 2**31 - 1, "max_round_frames")
        self.reward_config = reward_config
        self.n_players = None
        self.round_frames = 0
        self.round_ended = False
        self.external_seats = ()
        self._worker = subprocess.Popen(
            ["node", str(_BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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
                raise self._worker_error(f"TT2 worker returned {len(result)} of {n} expected bytes")
            result.extend(chunk)
        return result

    def _exchange(self, command, seats, n_players):
        if not self._finalizer.alive:
            raise RuntimeError("TT2 session is closed")
        try:
            self._worker.stdin.write(command)
            self._worker.stdin.flush()
        except OSError as error:
            raise self._worker_error("Could not write to the TT2 worker") from error
        header = np.frombuffer(self._read_exact(HEADER_DIM * 4), dtype="<f4")
        count, ended, players, frames = header
        if count != len(seats) or players != n_players or ended not in (0, 1) or not frames >= 0:
            raise self._worker_error(f"Invalid TT2 response header {header.tolist()}")
        values = np.frombuffer(self._read_exact(len(seats) * _SEAT_FLOATS * 4), dtype="<f4")
        self.round_ended = bool(ended)
        self.round_frames = int(frames)
        observations, infos = {}, {}
        for i, seat in enumerate(seats):
            obs, info = unpack_seat_packet(values[i * _SEAT_FLOATS:(i + 1) * _SEAT_FLOATS])
            info.update(seat=seat, n_players=n_players)
            observations[seat], infos[seat] = obs, info
        return observations, infos

    def reset(self, *, seed=None, n_players, seat_roles, fast_forward_mode=0, max_round_frames=None,
              action_assist="none"):
        n_players = _integer(n_players, 2, 9, "n_players")
        if isinstance(seat_roles, Mapping):
            if set(seat_roles) != set(range(n_players)):
                raise ValueError("seat_roles must specify every seat from 0 through n_players - 1")
            seat_roles = tuple(seat_roles[seat] for seat in range(n_players))
        else:
            seat_roles = tuple(seat_roles)
        if len(seat_roles) != n_players or any(role not in _ROLE_IDS for role in seat_roles):
            raise ValueError(f"Specify one role per seat using 'external' or one of {AVAILABLE_BOTS}")
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31))
        seed = _integer(seed, -2**31, 2**31 - 1, "seed")
        mode = _mode_flags(fast_forward_mode, action_assist)
        limit = self.max_round_frames if max_round_frames is None else _integer(
            max_round_frames, 1, 2**31 - 1, "max_round_frames",
        )
        role_ids = tuple(_ROLE_IDS[role] for role in seat_roles)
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
            raise ResetNeeded("Reset the TT2 session before stepping")
        substeps = _integer(substeps, 1, 255, "substeps")
        slots = [0] * 27
        for seat, action in actions.items():
            seat = _integer(seat, 0, self.n_players - 1, "action seat")
            if seat not in self._trackers:
                raise ValueError(f"Seat {seat} is controlled by an engine bot")
            rot, mov, shoot = action
            slots[3 * seat:3 * seat + 3] = [
                _integer(rot, -1, 1, "rot"), _integer(mov, -1, 1, "mov"), _integer(shoot, 0, 1, "shoot"),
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


class TT2UnifiedEnv(gym.Env):
    """One learner with Gymnasium actions encoded as [rot + 1, mov + 1, shoot]."""

    metadata = {"render_modes": []}

    def __init__(self, n_players=None, player_counts=None, opponent_pool=None, learner_seat="random",
                 max_round_frames=3600, fast_forward_mode="countdown_only", frame_skip=1, reward_config=None,
                 action_assist="none"):
        super().__init__()
        if n_players is not None and player_counts is not None:
            raise ValueError("Choose n_players or player_counts")
        self.player_counts = tuple(player_counts) if player_counts is not None else (2 if n_players is None else n_players,)
        if not self.player_counts or any(n not in _PLAYER_COUNTS for n in self.player_counts):
            raise ValueError(f"Supported player counts are {_PLAYER_COUNTS}")
        self.opponent_pool = tuple(opponent_pool) if opponent_pool is not None else _DEFAULT_POOL
        if not self.opponent_pool or any(bot not in AVAILABLE_BOTS for bot in self.opponent_pool):
            raise ValueError(f"opponent_pool must contain bot names from {AVAILABLE_BOTS}")
        if learner_seat != "random":
            learner_seat = _integer(learner_seat, 0, min(self.player_counts) - 1, "learner_seat")
        self.learner_seat = learner_seat
        self.fast_forward_mode = _mode_id(fast_forward_mode)
        self.action_assist = action_assist
        self.frame_skip = _integer(frame_skip, 1, 255, "frame_skip")
        self.observation_space = make_obs_v2_space()
        self.action_space = gym.spaces.MultiDiscrete([3, 3, 2])
        self._session = TT2MultiAgentSession(max_round_frames, reward_config)
        self._needs_reset = True

    @property
    def worker_pid(self):
        return self._session.worker_pid

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        n_players = options.get("n_players")
        if n_players is None:
            n_players = int(self.np_random.choice(self.player_counts))
        if n_players not in self.player_counts:
            raise ValueError(f"n_players must be in the configured player counts {self.player_counts}")
        seat = options.get("learner_seat", self.learner_seat)
        seat = int(self.np_random.integers(n_players)) if seat == "random" else _integer(
            seat, 0, n_players - 1, "learner_seat",
        )
        opponents = tuple(self.np_random.choice(
            self.opponent_pool, size=n_players - 1, replace=len(self.opponent_pool) < n_players - 1,
        ).tolist())
        roles = list(opponents)
        roles.insert(seat, "external")
        arena_seed = int(self.np_random.integers(0, 2**31))
        obs, infos = self._session.reset(
            seed=arena_seed, n_players=n_players, seat_roles=roles, fast_forward_mode=self.fast_forward_mode,
            action_assist=self.action_assist,
        )
        self._episode_seat, self._episode_roles = seat, tuple(roles)
        self._needs_reset = False
        return obs[seat], {**self._info(infos[seat]), "arena_seed": arena_seed}

    def _info(self, info):
        return {**info, "seat_roles": self._episode_roles}

    def step(self, action):
        if self._needs_reset:
            raise ResetNeeded("Call reset() before stepping TT2UnifiedEnv")
        rot, mov, shoot = action
        rot = _integer(rot, 0, 2, "rot") - 1
        mov = _integer(mov, 0, 2, "mov") - 1
        seat = self._episode_seat
        obs, reward, terminated, truncated, info = self._session.step({seat: (rot, mov, shoot)}, self.frame_skip)
        self._needs_reset = terminated[seat] or truncated[seat]
        return obs[seat], reward[seat], terminated[seat], truncated[seat], self._info(info[seat])

    def close(self):
        session = getattr(self, "_session", None)
        if session is not None:
            session.close()
        self._needs_reset = True

    def __del__(self):
        self.close()
