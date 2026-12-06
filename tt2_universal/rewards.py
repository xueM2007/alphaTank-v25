"""Per-seat rewards and episode accounting for the unified TT2 environment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    duel_win: float = 10.0
    duel_kill: float = 3.0
    duel_loss: float = -6.0
    duel_self_kill: float = -8.0
    duel_timeout: float = -7.0
    duel_all_dead: float = -6.0
    duel_all_dead_self_kill: float = -2.0
    ffa_rank_scale: float = 6.0
    ffa_win_bonus: float = 4.0
    ffa_kill: float = 2.5
    ffa_self_kill: float = -3.5
    ffa_timeout: float = -6.5
    ffa_all_dead_adjustment: float = -1.0
    bfs_potential_scale: float = 0.06
    safe_shot_bonus: float = 0.35
    safe_shot_limit: int = 6
    dangerous_shot_penalty: float = -0.25
    stagnation_frames: int = 180
    duel_stagnation: float = -0.015
    ffa_stagnation: float = -0.010


class SeatRewardTracker:
    """Track game rewards, a bounded approach potential, and inactivity.

    The specified raw potential difference telescopes over undiscounted loops.
    At gamma=0.995 the discounted sum of those differences need not vanish.
    Safe aimed shots pay for at most six shots, with no survival or blind-shot
    bonus. Stagnation charges every inactive frame after the grace period.
    An idle duel with a 3,600-frame limit discounts to about -1.217 at this
    gamma. Its -0.015 rate after 180 frames cannot by itself reach -2.0.

    A multi-frame command exposes aggregate events and its starting aim cues.
    Use single-frame commands for exact within-command shaping and discounting.
    """

    def __init__(self, n_players, config=None):
        self.n_players = n_players
        self.config = config if config is not None else RewardConfig()

    def reset(self, info):
        self.previous = info.copy()
        self.best_bfs = info["min_enemy_bfs"] if info["min_enemy_bfs"] >= 0 else float("inf")
        self.stagnation_steps = 0
        self.safe_shots = 0
        self.self_killed = False
        self.settled = False

    def update(self, info):
        config = self.config
        duel = self.n_players == 2
        previous = self.previous
        shots = info["shots_this_step"]
        kills = info["kills_this_step"]
        self.self_killed |= info["self_kill_this_step"]
        reward = kills * (config.duel_kill if duel else config.ffa_kill)

        bfs_before, bfs = previous["min_enemy_bfs"], info["min_enemy_bfs"]
        if previous["seat_alive"] and info["seat_alive"] and min(bfs_before, bfs) >= 0:
            reward += config.bfs_potential_scale * (bfs_before - bfs)
        if shots and previous["muzzle_hits_self"]:
            reward += shots * config.dangerous_shot_penalty
        elif shots and previous["muzzle_hits_enemy"]:
            rewarded = min(shots, config.safe_shot_limit - self.safe_shots)
            self.safe_shots += rewarded
            reward += rewarded * config.safe_shot_bonus

        new_best = 0 <= bfs < self.best_bfs and info["seat_alive"]
        if new_best:
            self.best_bfs = bfs
        if shots or kills or new_best:
            self.stagnation_steps = 0
        elif previous["seat_alive"] and info["seat_alive"]:
            previously_charged = max(0, self.stagnation_steps - config.stagnation_frames)
            self.stagnation_steps += info["round_frames"] - previous["round_frames"]
            charged = max(0, self.stagnation_steps - config.stagnation_frames) - previously_charged
            reward += charged * (config.duel_stagnation if duel else config.ffa_stagnation)

        if not duel and info["self_kill_this_step"]:
            reward += config.ffa_self_kill
        eliminated = not info["seat_alive"] and not info["countdown_active"]
        if not self.settled and (info["round_ended"] or eliminated):
            reward += self._settlement(info, duel)
            self.settled = True
        elif not duel and info["all_dead_draw"] and not previous["round_ended"]:
            reward += config.ffa_all_dead_adjustment
        self.previous = info.copy()
        return float(reward)

    def _settlement(self, info, duel):
        config = self.config
        if duel:
            if info["all_dead_draw"]:
                return config.duel_all_dead + (config.duel_all_dead_self_kill if self.self_killed else 0.0)
            if info["timeout_draw"]:
                return config.duel_timeout
            if info["seat_won"]:
                return config.duel_win
            return config.duel_self_kill if self.self_killed else config.duel_loss
        if info["timeout_survivor"]:
            return config.ffa_timeout
        rank = info["seat_rank"]
        reward = config.ffa_rank_scale * (1.0 - 2.0 * (rank - 1.0) / (self.n_players - 1.0))
        if info["seat_won"]:
            reward += config.ffa_win_bonus
        if info["all_dead_draw"]:
            reward += config.ffa_all_dead_adjustment
        return reward
