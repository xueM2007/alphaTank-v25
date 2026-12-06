"""Spawned game workers and centrally scheduled training matches for PPO V1."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Client, Listener
import os
import re
import socket
import sys
import traceback
from dataclasses import asdict, dataclass

import numpy as np

from .env_unified import TT2MultiAgentSession
from .rewards import RewardConfig


MODES = (2, 4, 6, 9)
TEACHERS = ("gpt08", "gpt13", "cppo2", "gpt15", "gpt62")
BC_MEMBER = "bc_calibrated"
TRAIN_SEEDS = (1_000_000, 1_999_999)
DEV_SEEDS = (455_000, 459_999)
SHAPING_PROFILES = ("default", "super_tank", "super_tank_v2", "dodge_master_v3")


@dataclass(frozen=True)
class Match:
    seed: int
    seat: int
    lineup: tuple[str, ...]  # 'learner', engine bot IDs, or frozen league member IDs
    snapshot_seats: tuple[int, ...] = ()

    @property
    def players(self):
        return len(self.lineup)

    @property
    def roles(self):
        return ["external" if i == self.seat or i in self.snapshot_seats else name
                for i, name in enumerate(self.lineup)]

    def record(self):
        return {**asdict(self), "players": self.players}


def stack_obs(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def signed_action(action):
    rot, mov, shoot = map(int, action)
    return rot - 1, mov - 1, shoot


def _weights(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Weights must be a nonempty finite nonnegative vector")
    total = values.sum()
    if not 0 < total < np.inf:
        raise ValueError("Weights must have a positive finite sum")
    return values / total


class OpponentMix:
    """Sample independent opposing seats, with a random ordering before the SP cap."""

    def __init__(self, teachers, snapshots, self_play_prob, max_sp_seats):
        if not set(teachers) <= set(TEACHERS) or not teachers:
            raise ValueError("Training accepts only the five known JS teachers")
        if any(name != BC_MEMBER and not re.fullmatch(r"ppo_[0-9]{8,}", name) for name in snapshots):
            raise ValueError("Invalid league member ID")
        if not 0 <= self_play_prob <= 1 or not 0 <= max_sp_seats <= 8:
            raise ValueError("Invalid self-play probability or seat cap")
        self.teachers = tuple(teachers)
        self.teacher_weights = _weights(list(teachers.values()))
        self.snapshots = tuple(snapshots)
        self.snapshot_weights = _weights(list(snapshots.values())) if snapshots else None
        self.self_play_prob = self_play_prob
        self.max_sp_seats = max_sp_seats

    def sample(self, rng, mode_weights):
        n = int(rng.choice(MODES, p=mode_weights))
        seat = int(rng.integers(n))
        lineup = ["learner"] * n
        opponent_seats = [int(i) for i in rng.permutation(n) if i != seat]
        sp = []
        for i in opponent_seats:
            if self.snapshots and len(sp) < self.max_sp_seats and rng.random() < self.self_play_prob:
                lineup[i] = str(rng.choice(self.snapshots, p=self.snapshot_weights))
                sp.append(i)
            else:
                lineup[i] = str(rng.choice(self.teachers, p=self.teacher_weights))
        seed = int(rng.integers(TRAIN_SEEDS[0], TRAIN_SEEDS[1] + 1))
        return Match(seed, seat, tuple(lineup), tuple(sorted(sp)))


class Episode:
    def __init__(self, match):
        self.match = match
        self.shots = self.kills = self.alive_frames = 0
        self.self_kill = False
        self.reward = 0.0

    def update(self, info, reward, obs=None):
        self.shots += info["shots_this_step"]
        self.kills += info["kills_this_step"]
        self.self_kill |= info["self_kill_this_step"]
        self.reward += reward
        if info["seat_alive"] or info["died_this_step"]:
            self.alive_frames = info["round_frames"]
        return reward

    def finish(self, info):
        n = self.match.players
        rank = float(info["seat_rank"])
        scored = rank if rank > 0 else n
        return dict(**self.match.record(), rank=rank, scored_rank=scored,
                    rank_score_pct=(n - scored) / (n - 1), win=bool(info["seat_won"]),
                    top3=0 < rank <= min(3, n), shots=int(self.shots), kills=int(self.kills),
                    self_kill=bool(self.self_kill), survival_frames=int(self.alive_frames),
                    reward=float(self.reward), round_frames=info["round_frames"],
                    round_ended=bool(info["round_ended"]), timeout=bool(info["timeout_draw"]),
                    timeout_survivor=bool(info["timeout_survivor"]),
                    draw=bool(info["timeout_draw"] or info["all_dead_draw"]))


class SuperTankEpisode(Episode):
    """Adjust the learner's training reward using the aim before each action."""

    def __init__(self, match, initial_info):
        super().__init__(match)
        self.prev_info = initial_info
        self.safe_shots_seen = 0
        self.outlast_bonus = 0.0

    def update(self, info, reward, obs=None):
        prev = self.prev_info
        shots = info["shots_this_step"]
        if info["self_kill_this_step"]:
            reward -= 6.0
        # SeatRewardTracker pays only aimed shots, with self-hit taking precedence.
        if shots > 0 and prev["muzzle_hits_self"]:
            reward -= shots
        elif shots > 0 and prev["muzzle_hits_enemy"]:
            paid = min(shots, RewardConfig.safe_shot_limit - self.safe_shots_seen)
            self.safe_shots_seen += paid
            reward -= 0.25 * paid

        if self.match.players >= 6 and prev["seat_alive"] and info["seat_alive"]:
            bonus = 0.5 * max(0, prev["alive_count"] - info["alive_count"])
            reward += bonus
            self.outlast_bonus += bonus
        if info["round_ended"] and info["timeout_survivor"]:
            reward -= self.outlast_bonus
            self.outlast_bonus = 0.0
        self.prev_info = info
        return super().update(info, reward, obs)


class SuperTankV2Episode(Episode):
    """Trim risky FFA kills and reward surviving into each higher place."""

    def __init__(self, match, initial_info):
        super().__init__(match)
        self.prev_info = initial_info
        self.safe_shots_seen = 0
        self.outlast_bonus = 0.0

    def update(self, info, reward, obs=None):
        prev = self.prev_info
        shots = info["shots_this_step"]
        if info["self_kill_this_step"]:
            reward -= 8.0
        if shots > 0 and prev["muzzle_hits_self"]:
            reward -= 1.5 * shots
        elif shots > 0 and prev["muzzle_hits_enemy"]:
            paid = min(shots, RewardConfig.safe_shot_limit - self.safe_shots_seen)
            self.safe_shots_seen += paid
            reward -= 0.25 * paid

        if self.match.players >= 4 and info["kills_this_step"] > 0:
            reward -= 1.5 * info["kills_this_step"]
        if self.match.players >= 4 and prev["seat_alive"] and info["seat_alive"]:
            dropped = max(0, prev["alive_count"] - info["alive_count"])
            if dropped > 0:
                bonus = sum(1.5 if rem <= 3 else 0.6
                            for rem in range(info["alive_count"], prev["alive_count"]))
                reward += bonus
                self.outlast_bonus += bonus
        if info["round_ended"] and info["timeout_survivor"]:
            reward -= self.outlast_bonus
            self.outlast_bonus = 0.0
        if self.match.players >= 4 and info["round_ended"] and info["seat_won"]:
            reward += 4.0
        self.prev_info = info
        return super().update(info, reward, obs)


def _imminent_bullet_risk(obs):
    if obs is None:
        return 0.0
    mask = np.asarray(obs["bullet_mask"]) > 0.5
    b = np.asarray(obs["bullets"], dtype=np.float32)
    v = b[mask]
    if not len(v):
        return 0.0
    # Bridge columns: armed, normalized time to impact, closest approach, threat score.
    imminent = ((v[:, 6] > 0.5) & (v[:, 8] < 0.65)
                & (v[:, 9] < 0.20) & (v[:, 10] > 0.30))
    return min(2.0, float(v[imminent, 10].sum()))


class DodgeMasterV3Episode(SuperTankV2Episode):
    def update(self, info, reward, obs=None):
        if self.match.players >= 4:
            if info["killed_by_enemy_this_step"]:
                reward -= 4.0
            if info["seat_alive"]:
                reward -= 0.025 * _imminent_bullet_risk(obs)
        return super().update(info, reward, obs)


def _low_latency(conn):
    sock = socket.socket(fileno=conn.fileno())
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    finally:
        sock.detach()


def _worker(address, key, session_type, full_round, shaping_profile):
    conn = Client(address, family="AF_INET", authkey=key)
    _low_latency(conn)
    session = None
    try:
        session = session_type(max_round_frames=3600)
        if "torch" in sys.modules:
            raise RuntimeError("A game worker imported torch")
        conn.send({"pid": os.getpid(), "node_pid": session._worker.pid, "torch_loaded": False})
        while True:
            command, value = conn.recv()
            if command == "close":
                return
            if command == "reset":
                match = value
                # Countdown acceleration is safe only without other neural seats.
                # Full-round evaluation uses individual ticks for exact death frames.
                fast = "none" if match.snapshot_seats or full_round else "countdown_only"
                obs, infos = session.reset(seed=match.seed, n_players=match.players, seat_roles=match.roles,
                                           fast_forward_mode=fast, action_assist="none")
                if shaping_profile == "dodge_master_v3":
                    episode = DodgeMasterV3Episode(match, infos[match.seat])
                elif shaping_profile == "super_tank_v2":
                    episode = SuperTankV2Episode(match, infos[match.seat])
                elif shaping_profile == "super_tank":
                    episode = SuperTankEpisode(match, infos[match.seat])
                else:
                    episode = Episode(match)
                conn.send(obs)
            elif command == "step":
                actions = {seat: signed_action(a) for seat, a in value.items()}
                obs, rewards, _, _, infos = session.step(actions)
                seat = match.seat
                info = infos[seat]
                reward = episode.update(info, rewards[seat], obs=obs[seat])
                settled = info["round_ended"] or (not info["seat_alive"] and not info["countdown_active"])
                if full_round and not info["seat_alive"]:
                    if match.snapshot_seats:
                        raise ValueError("Full-round drain requires engine-controlled opponents")
                    while not session.round_ended:
                        obs, more, _, _, infos = session.step({}, substeps=255)
                        info = infos[seat]
                        episode.update(info, more[seat], obs=obs[seat])
                    settled = True
                result = episode.finish(info) if settled else None
                live = {i: row for i, row in obs.items() if i == seat or infos[i]["seat_alive"]}
                conn.send((live, reward, result))
            else:
                raise ValueError(f"Unknown worker command {command}")
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            conn.send({"worker_error": traceback.format_exc()})
        except OSError:
            pass
    finally:
        if session is not None:
            session.close()
        conn.close()


class ArenaPool:
    """One persistent Node game per Python spawn worker. The parent owns all policies."""

    def __init__(self, count, session_type=TT2MultiAgentSession, *, full_round=False, shaping_profile="default"):
        if count < 1:
            raise ValueError("At least one environment is required")
        if shaping_profile not in SHAPING_PROFILES:
            raise ValueError(f"Unknown training reward profile: {shaping_profile}")
        ctx = mp.get_context("spawn")
        self.remotes, self.processes = [], []
        try:
            # A local authenticated socket also works in Windows restricted tokens
            # that allow spawn but deny reopening multiprocessing's named pipe.
            key = os.urandom(32)
            with Listener(("127.0.0.1", 0), family="AF_INET", authkey=key) as listener:
                listener._listener._socket.settimeout(30)
                for _ in range(count):
                    proc = ctx.Process(target=_worker, args=(listener.address, key, session_type, full_round, shaping_profile),
                                       daemon=True)
                    proc.start()
                    self.processes.append(proc)
                    conn = listener.accept()
                    self.remotes.append(conn)
                    _low_latency(conn)
            self.identities = [self._recv(i) for i in range(count)]
        except BaseException:
            self.close()
            raise

    def _recv(self, index):
        reply = self.remotes[index].recv()
        if isinstance(reply, dict) and "worker_error" in reply:
            raise RuntimeError(reply["worker_error"])
        return reply

    def exchange(self, command, by_worker):
        for i, data in by_worker.items():
            self.remotes[i].send((command, data))
        return {i: self._recv(i) for i in by_worker}

    def close(self):
        for conn in self.remotes:
            try:
                conn.send(("close", None))
            except OSError:
                pass
            conn.close()
        for proc in self.processes:
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            proc.close()
        self.remotes.clear()
        self.processes.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class LeagueEnv:
    def __init__(self, pool, rng, mode_weights, opponent_mix):
        self.pool, self.rng = pool, rng
        self.mode_weights = _weights(mode_weights)
        if len(self.mode_weights) != len(MODES):
            raise ValueError("Specify weights for 2p, 4p, 6p and 9p")
        self.set_opponent_mix(opponent_mix)
        self.matches, self.obs, self.started = {}, {}, []
        self.reset(range(len(pool.remotes)))

    def set_opponent_mix(self, opponent_mix):
        self.opponent_mix = opponent_mix  # Only future resets see this change.

    def reset(self, indices):
        new = {i: self.opponent_mix.sample(self.rng, self.mode_weights) for i in indices}
        self.obs.update(self.pool.exchange("reset", new))
        self.matches.update(new)
        self.started.extend(m.record() for m in new.values())

    def learner_obs(self):
        return stack_obs([self.obs[i][self.matches[i].seat] for i in range(len(self.matches))])

    def step(self, learner_actions, snapshot_actions):
        by_worker = {i: {**snapshot_actions.get(i, {}), m.seat: learner_actions[i]}
                     for i, m in self.matches.items()}
        replies = self.pool.exchange("step", by_worker)
        done = np.zeros(len(replies), dtype=bool)
        rewards = np.zeros(len(replies), dtype=np.float32)
        completed = []
        for i, (obs, reward, row) in replies.items():
            self.obs[i], rewards[i] = obs, reward
            if row is not None:
                done[i] = True
                completed.append(row)
        self.reset(np.flatnonzero(done).tolist())
        return rewards, done, completed
