"""Spawned game workers and centrally scheduled training matches for V2.5."""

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

from .env_v25 import TT2SessionV25
from .rewards import RewardConfig

MODES = (2, 4, 6, 9)
BASE_TEACHERS = ("gpt08", "gpt13", "cppo2", "gpt15", "gpt62")
SPARRING_TEACHERS = ("human_erratic", "human_ricochet")
TEACHERS_V25 = BASE_TEACHERS + SPARRING_TEACHERS
BC_MEMBER = "bc_calibrated"
TRAIN_SEEDS = (1_000_000, 1_999_999)
DEV_SEEDS = (455_000, 459_999)
SHAPING_PROFILES_V25 = ("default", "apex_v25", "apex_9p_survivor")


@dataclass(frozen=True)
class MatchV25:
    seed: int
    seat: int
    lineup: tuple[str, ...]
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


class OpponentMixV25:
    """Sample opposing seats from V2.5 training teachers (strictly disjoint from eval pools)."""

    def __init__(self, teachers, snapshots, self_play_prob, max_sp_seats):
        if not set(teachers) <= set(TEACHERS_V25) or not teachers:
            raise ValueError("V2.5 training accepts only known training teachers + sparring bots")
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
        return MatchV25(seed, seat, tuple(lineup), tuple(sorted(sp)))


class EpisodeV25:
    def __init__(self, match):
        self.match = match
        self.shots = self.kills = self.alive_frames = 0
        self.self_kill = False
        self.reward = 0.0

    def update(self, info, reward, obs=None, action=None):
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
        return dict(
            **self.match.record(),
            rank=rank,
            scored_rank=scored,
            rank_score_pct=(n - scored) / (n - 1),
            win=bool(info["seat_won"]),
            top3=0 < rank <= min(3, n),
            shots=int(self.shots),
            kills=int(self.kills),
            self_kill=bool(self.self_kill),
            survival_frames=int(self.alive_frames),
            reward=float(self.reward),
            round_frames=info["round_frames"],
            round_ended=bool(info["round_ended"]),
            timeout=bool(info["timeout_draw"]),
            timeout_survivor=bool(info["timeout_survivor"]),
            draw=bool(info["timeout_draw"] or info["all_dead_draw"]),
        )


class ApexV25Episode(EpisodeV25):
    """Bounce-radar counterfactual dodging + self-kill elimination + FFA endgame conversion."""

    def __init__(self, match, initial_info, initial_obs):
        super().__init__(match)
        self.prev_info = initial_info
        self.prev_obs = initial_obs
        self.safe_shots_seen = 0
        self.outlast_bonus = 0.0

    def update(self, info, reward, obs=None, action=None):
        prev = self.prev_info
        prev_obs = self.prev_obs
        shots = info["shots_this_step"]
        if info["self_kill_this_step"]:
            reward -= 10.0

        self_risk_prev = float(prev_obs["self"][25]) if prev_obs is not None else 0.0
        if shots > 0 and (prev["muzzle_hits_self"] or self_risk_prev > 0.5):
            reward -= 2.0 * shots
        elif shots > 0 and prev["muzzle_hits_enemy"]:
            paid = min(shots, RewardConfig.safe_shot_limit - self.safe_shots_seen)
            self.safe_shots_seen += paid
            reward -= 0.25 * paid

        # Counterfactual bounce-radar dodge shaping across all modes (n >= 2).
        if prev["seat_alive"] and prev_obs is not None and action is not None:
            rot_s, mov_s, _ = action
            radar = prev_obs["self"][16:25]
            act_idx = (rot_s + 1) * 3 + (mov_s + 1)
            chosen_danger = float(radar[act_idx])
            min_danger = float(radar.min())
            if chosen_danger - min_danger > 0.12:
                reward -= 0.045 * (chosen_danger - min_danger)

        # FFA early/mid brawl death penalty + Top-3/victory conversion.
        if self.match.players >= 4:
            if info["killed_by_enemy_this_step"]:
                alive_before = int(prev["alive_count"])
                if alive_before >= 5:
                    reward -= 7.0
                elif alive_before >= 3:
                    reward -= 4.0
                else:
                    reward -= 1.5
            if info["kills_this_step"] > 0 and int(prev["alive_count"]) >= 5:
                reward -= 1.5 * info["kills_this_step"]
            if prev["seat_alive"] and info["seat_alive"]:
                dropped = max(0, int(prev["alive_count"]) - int(info["alive_count"]))
                if dropped > 0:
                    bonus = sum(
                        2.0 if rem <= 3 else 0.8
                        for rem in range(int(info["alive_count"]), int(prev["alive_count"]))
                    )
                    reward += bonus
                    self.outlast_bonus += bonus
            if info["round_ended"] and info["timeout_survivor"]:
                reward -= self.outlast_bonus
                self.outlast_bonus = 0.0
            if info["round_ended"] and info["seat_won"]:
                reward += 6.0

        self.prev_info = info
        self.prev_obs = obs
        return super().update(info, reward, obs=obs, action=action)


class Apex9pSurvivorEpisode(EpisodeV25):
    """Stronger 9p early/mid survival + endgame kill conversion + sharper bounce-radar dodge."""

    def __init__(self, match, initial_info, initial_obs):
        super().__init__(match)
        self.prev_info = initial_info
        self.prev_obs = initial_obs
        self.safe_shots_seen = 0
        self.outlast_bonus = 0.0

    def update(self, info, reward, obs=None, action=None):
        prev = self.prev_info
        prev_obs = self.prev_obs
        shots = info["shots_this_step"]
        if info["self_kill_this_step"]:
            reward -= 12.0

        self_risk_prev = float(prev_obs["self"][25]) if prev_obs is not None else 0.0
        if shots > 0 and (prev["muzzle_hits_self"] or self_risk_prev > 0.5):
            reward -= 2.5 * shots
        elif shots > 0 and prev["muzzle_hits_enemy"]:
            paid = min(shots, RewardConfig.safe_shot_limit - self.safe_shots_seen)
            self.safe_shots_seen += paid
            reward -= 0.25 * paid

        if prev["seat_alive"] and prev_obs is not None and action is not None:
            rot_s, mov_s, _ = action
            radar = prev_obs["self"][16:25]
            act_idx = (rot_s + 1) * 3 + (mov_s + 1)
            chosen_danger = float(radar[act_idx])
            min_danger = float(radar.min())
            if chosen_danger - min_danger > 0.10:
                reward -= 0.065 * (chosen_danger - min_danger)

        if self.match.players >= 4:
            alive_before = int(prev["alive_count"])
            if info["killed_by_enemy_this_step"]:
                if self.match.players >= 6:
                    if alive_before >= 6:
                        reward -= 9.0
                    elif alive_before >= 4:
                        reward -= 5.5
                    elif alive_before == 3:
                        reward -= 2.5
                    else:
                        reward -= 1.0
                else:
                    if alive_before >= 4:
                        reward -= 6.0
                    elif alive_before == 3:
                        reward -= 3.5
                    else:
                        reward -= 1.5
            if self.match.players >= 6 and info["kills_this_step"] > 0 and alive_before >= 6:
                reward -= 2.0 * info["kills_this_step"]
            elif self.match.players == 4 and info["kills_this_step"] > 0 and alive_before >= 4:
                reward -= 1.2 * info["kills_this_step"]

            if prev["seat_alive"] and info["seat_alive"]:
                dropped = max(0, alive_before - int(info["alive_count"]))
                if dropped > 0:
                    bonus = sum(
                        2.5 if rem <= 3 else 1.0
                        for rem in range(int(info["alive_count"]), alive_before)
                    )
                    reward += bonus
                    self.outlast_bonus += bonus
            if info["round_ended"] and info["timeout_survivor"]:
                reward -= self.outlast_bonus
                self.outlast_bonus = 0.0
            if info["round_ended"] and info["seat_won"]:
                reward += 8.0

        self.prev_info = info
        self.prev_obs = obs
        return super().update(info, reward, obs=obs, action=action)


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
                fast = "none" if match.snapshot_seats or full_round else "countdown_only"
                obs, infos = session.reset(
                    seed=match.seed, n_players=match.players, seat_roles=match.roles,
                    fast_forward_mode=fast, action_assist="none",
                )
                if shaping_profile == "apex_9p_survivor":
                    episode = Apex9pSurvivorEpisode(match, infos[match.seat], obs[match.seat])
                elif shaping_profile == "apex_v25":
                    episode = ApexV25Episode(match, infos[match.seat], obs[match.seat])
                else:
                    episode = EpisodeV25(match)
                conn.send(obs)
            elif command == "step":
                actions = {seat: signed_action(a) for seat, a in value.items()}
                obs, rewards, _, _, infos = session.step(actions)
                seat = match.seat
                info = infos[seat]
                reward = episode.update(info, rewards[seat], obs=obs[seat], action=actions.get(seat))
                settled = info["round_ended"] or (not info["seat_alive"] and not info["countdown_active"])
                if full_round and not info["seat_alive"]:
                    if match.snapshot_seats:
                        raise ValueError("Full-round drain requires engine-controlled opponents")
                    while not session.round_ended:
                        obs, more, _, _, infos = session.step({}, substeps=255)
                        info = infos[seat]
                        episode.update(info, more[seat], obs=obs[seat], action=None)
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


class ArenaPoolV25:
    """One persistent Node game per Python spawn worker for V2.5."""

    def __init__(self, count, session_type=TT2SessionV25, *, full_round=False, shaping_profile="default"):
        if count < 1:
            raise ValueError("At least one environment is required")
        if shaping_profile not in SHAPING_PROFILES_V25:
            raise ValueError(f"Unknown V2.5 reward profile: {shaping_profile}")
        ctx = mp.get_context("spawn")
        self.remotes, self.processes = [], []
        try:
            key = os.urandom(32)
            with Listener(("127.0.0.1", 0), family="AF_INET", authkey=key) as listener:
                listener._listener._socket.settimeout(30)
                for _ in range(count):
                    proc = ctx.Process(
                        target=_worker,
                        args=(listener.address, key, session_type, full_round, shaping_profile),
                        daemon=True,
                    )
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


class LeagueEnvV25:
    def __init__(self, pool, rng, mode_weights, opponent_mix):
        self.pool, self.rng = pool, rng
        self.mode_weights = _weights(mode_weights)
        if len(self.mode_weights) != len(MODES):
            raise ValueError("Specify weights for 2p, 4p, 6p and 9p")
        self.set_opponent_mix(opponent_mix)
        self.matches, self.obs, self.started = {}, {}, []
        self.reset(range(len(pool.remotes)))

    def set_opponent_mix(self, opponent_mix):
        self.opponent_mix = opponent_mix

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
