"""Live arena evaluator for UniversalTankNet V1 using TT2SubprocVecEnv on unseen seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
import multiprocessing
from pathlib import Path
import time
from typing import Any

import numpy as np

from .env_unified import AVAILABLE_BOTS, TT2UnifiedEnv
from .holdout_env import HOLDOUT_BOTS, TT2HoldoutUnifiedEnv
from .recovery_policy import RECOVERY_CONTROLS, control_shot
from .vec_env import TT2SubprocVecEnv

UNSEEN_BUILTIN_OPPONENTS = ("gpt02", "ppos", "smart", "aggro")
ACTION_ASSISTS = {
    "bc_physics": "physics", "bc_duel_hybrid": "duel_hybrid", "duel_planner_control": "duel_planner",
    "bc_crowd_hybrid": "crowd_hybrid", "crowd_planner_control": "crowd_planner",
    "bc_crowd_survival": "crowd_survival",
}
ALL_OPPONENTS = tuple(b for b in AVAILABLE_BOTS if b != "idle")
MODES = (2, 4, 6, 9)

BACKUPS = Path(__file__).resolve().parents[1] / "tt2_rl" / "backups"
BC_V1_MODEL_PATH = BACKUPS / "bc_v1" / "runs_bc_v1" / "best_bc_model.zip"
GEN1_PPO_MODEL_PATH = BACKUPS / "gen1_ppo_gpt62_2m" / "best_model" / "best_model.zip"


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _macro_mean(mode_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    vals = list(mode_rows.values())
    if not vals:
        return {}
    keys = (
        "win_rate",
        "draw_rate",
        "mean_rank",
        "rank_score_pct",
        "top3_rate",
        "kills_per_game",
        "self_kill_rate",
        "shots_per_game",
        "effective_fire_rate",
        "hit_efficiency",
        "mean_survival_frames",
    )
    return {k: round(float(np.mean([r[k] for r in vals])), 4) for k in keys}


def _evaluate_mode(
    model: Any,
    RecurrentStateManager: Any,
    torch: Any,
    F: Any,
    *,
    n_players: int,
    games: int,
    workers: int,
    base_seed: int,
    opponent_pool: tuple[str, ...],
    shoot_threshold: float | None,
    deterministic_move: bool,
    shoot_pos_weight: float,
    use_calibrated_logits: bool,
    use_holdout_env: bool,
    device: Any,
    shot_control: str | None = None,
    paired_episodes: bool = False,
    action_assist: str = "none",
) -> dict[str, Any]:
    actual_workers = min(workers, games)
    env_cls = TT2HoldoutUnifiedEnv if use_holdout_env else TT2UnifiedEnv
    factory = partial(
        env_cls, n_players=n_players, opponent_pool=opponent_pool, action_assist=action_assist,
    )
    vec = TT2SubprocVecEnv([factory] * actual_workers, start_method="spawn")
    completed: list[dict[str, Any]] = []
    log_pw = math.log(max(1e-6, float(shoot_pos_weight))) if use_calibrated_logits else 0.0

    try:
        obs = vec.reset(seed=base_seed)
        setups = vec.reset_infos.copy()
        episode_counts = [0] * actual_workers
        quotas = [games // actual_workers + (w < games % actual_workers) for w in range(actual_workers)]
        state_mgr = RecurrentStateManager(
            num_envs=actual_workers,
            max_seats=1,
            gru_hidden_size=model.config.gru_hidden_size,
            gru_num_layers=model.config.gru_num_layers,
            device=device,
        )
        ep_shots = np.zeros(actual_workers, dtype=np.int64)
        ep_kills = np.zeros(actual_workers, dtype=np.int64)
        ep_self_kills = np.zeros(actual_workers, dtype=np.int64)
        ep_alive_frames = np.zeros(actual_workers, dtype=np.int64)
        ep_round_frames = np.zeros(actual_workers, dtype=np.int64)

        with torch.inference_mode():
            while len(completed) < games:
                h = state_mgr.get_seat_batch(0)
                out = model.forward(obs, hidden_state=h)
                state_mgr.set_seat_batch(out.hidden_state, 0)

                r_lg, m_lg, s_lg = out.logits
                if deterministic_move:
                    rot = r_lg.argmax(dim=-1)
                    mov = m_lg.argmax(dim=-1)
                else:
                    rot = torch.multinomial(F.softmax(r_lg, dim=-1), 1).squeeze(-1)
                    mov = torch.multinomial(F.softmax(m_lg, dim=-1), 1).squeeze(-1)

                if shoot_threshold is None:
                    s_adj = s_lg.clone()
                    if log_pw != 0.0:
                        s_adj[..., 1] = s_adj[..., 1] - log_pw
                    shoot = torch.multinomial(F.softmax(s_adj, dim=-1), 1).squeeze(-1)
                else:
                    s_adj = s_lg.clone()
                    if log_pw != 0.0:
                        s_adj[..., 1] = s_adj[..., 1] - log_pw
                    shoot = (F.softmax(s_adj, dim=-1)[..., 1] >= float(shoot_threshold)).to(torch.long)

                actions = torch.stack((rot, mov, shoot), dim=-1).cpu().numpy()
                if shot_control is not None:
                    actions = control_shot(obs, actions, shot_control)
                obs, _, dones, infos = vec.step(actions)
                state_mgr.reset_envs(dones)

                for w in range(actual_workers):
                    if paired_episodes and episode_counts[w] >= quotas[w]:
                        continue
                    info = infos[w]
                    ep_shots[w] += int(info.get("shots_this_step", 0))
                    ep_kills[w] += int(info.get("kills_this_step", 0))
                    if info.get("self_kill_this_step", False):
                        ep_self_kills[w] += 1
                    if info.get("seat_alive", False) or info.get("died_this_step", False):
                        ep_alive_frames[w] = int(info.get("round_frames", ep_alive_frames[w] + 1))
                    ep_round_frames[w] = int(info.get("round_frames", ep_round_frames[w] + 1))

                    if dones[w] and len(completed) < games:
                        episode = {
                            "won": bool(info.get("seat_won", False)),
                            "draw": bool(info.get("timeout_draw", False) or info.get("all_dead_draw", False)),
                            "rank": float(info.get("seat_rank", n_players)),
                            "kills": int(ep_kills[w]),
                            "self_kills": int(ep_self_kills[w]),
                            "shots": int(ep_shots[w]),
                            "alive_frames": int(ep_alive_frames[w]),
                            "round_frames": int(ep_round_frames[w]),
                        }
                        if paired_episodes:
                            episode.update(
                                worker=w,
                                ordinal=episode_counts[w],
                                arena_seed=setups[w]["arena_seed"],
                                roles=setups[w]["seat_roles"],
                            )
                            setups[w] = vec.reset_infos[w]
                            episode_counts[w] += 1
                        completed.append(episode)
                        ep_shots[w] = 0
                        ep_kills[w] = 0
                        ep_self_kills[w] = 0
                        ep_alive_frames[w] = 0
                        ep_round_frames[w] = 0
    finally:
        vec.close()

    g = len(completed)
    total_shots = sum(r["shots"] for r in completed)
    total_kills = sum(r["kills"] for r in completed)
    total_alive_frames = sum(r["alive_frames"] for r in completed)
    # A surviving tank in a timed-out match has no official rank (wire value 0).
    # Count those rounds in the denominator and cap their ranking score at zero.
    mean_rank = float(np.mean([r["rank"] if r["rank"] > 0 else n_players for r in completed]))
    stats = {
        "players": n_players,
        "games": g,
        "wins": sum(1 for r in completed if r["won"]),
        "win_rate": round(sum(1 for r in completed if r["won"]) / max(1, g), 4),
        "draw_rate": round(sum(1 for r in completed if r["draw"]) / max(1, g), 4),
        "mean_rank": round(mean_rank, 4),
        "rank_score_pct": round((n_players - mean_rank) / (n_players - 1), 4),
        "top3_rate": round(sum(1 for r in completed if 0 < r["rank"] <= min(3, n_players)) / max(1, g), 4),
        "kills_per_game": round(total_kills / max(1, g), 4),
        "self_kill_rate": round(sum(r["self_kills"] for r in completed) / max(1, g), 4),
        "shots_per_game": round(total_shots / max(1, g), 2),
        "effective_fire_rate": round(total_shots / max(1, total_alive_frames), 5),
        "hit_efficiency": round(total_kills / max(1, total_shots), 4),
        "mean_survival_frames": round(total_alive_frames / max(1, g), 1),
    }
    if paired_episodes:
        stats["episodes"] = sorted(completed, key=lambda row: (row["worker"], row["ordinal"]))
    return stats


def _resolve_pool_spec(opponent_pool_name: str) -> tuple[tuple[str, ...], tuple[int, ...], bool]:
    if opponent_pool_name == "unseen_builtin":
        return UNSEEN_BUILTIN_OPPONENTS, (2, 4, 6, 9), False
    if opponent_pool_name == "novel_holdout":
        return HOLDOUT_BOTS, (2, 4, 6, 9), True
    if opponent_pool_name == "gpt62_duel":
        return ("gpt62",), (2,), False
    if opponent_pool_name == "gpt62_ffa":
        return ("gpt62",), (4, 6, 9), False
    if opponent_pool_name == "all":
        return ALL_OPPONENTS, (2, 4, 6, 9), False
    raise ValueError(f"Unknown opponent_pool_name {opponent_pool_name!r}")


def _extract_ckpt_calibration(payload: dict[str, Any]) -> tuple[float, float, float]:
    t_meta = payload.get("training_meta", {}) or {}
    metrics = t_meta.get("metrics", {}) or {}
    extra = payload.get("extra", {}) or {}
    run_cfg = extra.get("run_config", {}) or {}
    pos_weight = float(
        metrics.get("shoot_pos_weight_used_for_cal")
        or run_cfg.get("shoot_pos_weight")
        or 4.0
    )
    raw_tau = float((metrics.get("best_shoot_threshold") or {}).get("threshold") or 0.40)
    cal_tau_val = (metrics.get("best_cal_shoot_threshold") or {}).get("threshold")
    if cal_tau_val is not None:
        cal_tau = float(cal_tau_val)
    else:
        cal_tau = round(_sigmoid(_logit(raw_tau) - math.log(max(1e-6, pos_weight))), 3)
    return pos_weight, raw_tau, cal_tau


def _build_policy_specs(
    preset: str,
    *,
    cal_tau: float,
    raw_tau: float,
) -> list[tuple[str, float | None, bool, bool]]:
    if preset == "smoke":
        return [("det_cal_thresh", cal_tau, True, True)]
    if preset == "standard":
        return [
            ("det_cal_thresh", cal_tau, True, True),
            ("cal_stochastic", None, False, True),
        ]
    if preset == "recovery":
        return [
            (name, cal_tau, True, True)
            for name in ("det_cal_thresh", *RECOVERY_CONTROLS, *ACTION_ASSISTS)
        ]
    if preset == "sensitivity":
        low_tau = round(max(0.02, cal_tau * 0.75), 4)
        high_tau = round(min(0.95, cal_tau * 1.25), 4)
        return [
            ("det_cal_thresh", cal_tau, True, True),
            ("cal_stochastic", None, False, True),
            ("det_cal_low", low_tau, True, True),
            ("det_cal_high", high_tau, True, True),
            ("det_cal_stochastic", None, True, True),
        ]
    if preset == "pilot_compat":
        return [("stochastic", None, False, False), (f"threshold_{raw_tau:.2f}", raw_tau, False, False)]
    raise ValueError(f"Unknown policy_preset {preset!r}")


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    games_per_mode: int = 10,
    workers: int = 8,
    base_seed: int = 410_000,
    opponent_pool_name: str = "unseen_builtin",
    policy_preset: str = "standard",
    use_val_threshold: bool = True,
    policy_names: tuple[str, ...] | None = None,
    player_counts: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from .checkpoint import load_checkpoint
    from .net import RecurrentStateManager

    t0 = time.perf_counter()
    device = torch.device("cpu")
    model, payload = load_checkpoint(checkpoint_path, map_location=device)
    model.eval()

    pool, modes, use_holdout = _resolve_pool_spec(opponent_pool_name)
    if player_counts is not None and not set(player_counts).issubset(modes):
        raise ValueError("Selected player counts must be available in the opponent pool")
    selected_modes = modes if player_counts is None else tuple(n for n in modes if n in player_counts)
    pos_weight, raw_tau, cal_tau = _extract_ckpt_calibration(payload)
    if not use_val_threshold and policy_preset == "pilot_compat":
        policies = [("stochastic", None, False, False)]
    else:
        policies = _build_policy_specs(policy_preset, cal_tau=cal_tau, raw_tau=raw_tau)
    if policy_names is not None:
        if len(set(policy_names)) != len(policy_names) or set(policy_names) - {p[0] for p in policies}:
            raise ValueError("Each selected policy must be present once in the selected preset")
        policies = [policy for policy in policies if policy[0] in policy_names]
    paired_episodes = policy_preset == "recovery"

    results: dict[str, dict[str, Any]] = {}
    macro_summary: dict[str, dict[str, Any]] = {}
    for pname, tau, det_mv, use_cal in policies:
        results[pname] = {}
        for m_idx, n in enumerate(modes):
            if n not in selected_modes:
                continue
            row = _evaluate_mode(
                model,
                RecurrentStateManager,
                torch,
                F,
                n_players=n,
                games=games_per_mode,
                workers=workers,
                base_seed=base_seed + m_idx * 1000,
                opponent_pool=pool,
                shoot_threshold=tau,
                deterministic_move=det_mv,
                shoot_pos_weight=pos_weight,
                use_calibrated_logits=use_cal,
                use_holdout_env=use_holdout,
                device=device,
                shot_control=pname if pname in RECOVERY_CONTROLS else None,
                paired_episodes=paired_episodes,
                action_assist=ACTION_ASSISTS.get(pname, "none"),
            )
            results[pname][f"{n}p"] = row
            print(
                f"  [{opponent_pool_name}:{pname}] {n}p ({row['games']}g): win={row['win_rate']:.1%}, rank={row['mean_rank']:.2f}, "
                f"top3={row['top3_rate']:.1%}, kills={row['kills_per_game']:.2f}, shots={row['shots_per_game']:.1f}, "
                f"sk={row['self_kill_rate']:.3f}",
                flush=True,
            )
        macro_summary[pname] = _macro_mean(results[pname])

    return {
        "checkpoint": str(checkpoint_path),
        "opponent_pool_name": opponent_pool_name,
        "opponent_pool": list(pool),
        "modes_evaluated": list(selected_modes),
        "policy_preset": policy_preset,
        "shoot_pos_weight": pos_weight,
        "raw_tau_from_ckpt": raw_tau,
        "cal_tau_from_ckpt": cal_tau,
        "base_seed": base_seed,
        "games_per_mode": games_per_mode,
        "rank_accounting": "exclude_unranked",
        **({"worker_seed_pairing": True, "workers": workers} if paired_episodes else {}),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "policies": results,
        "macro_mean": macro_summary,
    }


def _v1_worker_batch(task: tuple[str, list[tuple[int, str]], bool]) -> list[dict[str, Any]]:
    import sys
    alpha_root = str(Path(__file__).resolve().parent.parent)
    if alpha_root not in sys.path:
        sys.path.insert(0, alpha_root)
    from stable_baselines3 import PPO
    from tt2_rl.tt2_env import TT2GymEnv

    model_path, ep_specs, deterministic = task
    model = PPO.load(model_path, device="cpu")
    env = TT2GymEnv(opponent="gpt62", frame_skip=1, max_round_frames=3600)
    rows: list[dict[str, Any]] = []
    try:
        for seed, opp in ep_specs:
            obs, info = env.reset(seed=seed, options={"opponent": opp})
            terminated = truncated = False
            shots = kills = self_kills = 0
            won = draw = False
            round_frames = 0
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, _rew, terminated, truncated, info = env.step(action)
                shots += int(info.get("fired", False))
                kills += int(info.get("killed_enemy_this_step", False))
                self_kills += int(info.get("self_kill", False))
                won = won or bool(info.get("won", False))
                draw = draw or bool(info.get("draw", False))
                round_frames = int(info.get("round_frames", round_frames + 1))
            rows.append({
                "won": won,
                "draw": draw,
                "rank": 1.0 if won else (1.5 if draw else 2.0),
                "kills": kills,
                "self_kills": 1 if self_kills > 0 else 0,
                "shots": shots,
                "alive_frames": round_frames,
            })
    finally:
        env.close()
    return rows


def eval_v1_baselines_1v1(
    *,
    games: int = 200,
    workers: int = 16,
    base_seed: int = 410_000,
) -> dict[str, Any]:
    """Evaluate read-only 1v1 BC v1 and Gen-1 PPO historical checkpoints on matched unseen seeds."""
    t0 = time.perf_counter()
    baselines = {
        "bc_v1": (BC_V1_MODEL_PATH, True),
        "gen1_ppo": (GEN1_PPO_MODEL_PATH, True),
    }
    suites = {
        "unseen_builtin": UNSEEN_BUILTIN_OPPONENTS,
        "gpt62_duel": ("gpt62",),
    }
    ctx = multiprocessing.get_context("spawn")
    out: dict[str, Any] = {"base_seed": base_seed, "games": games, "models": {}}

    for bname, (mpath, det) in baselines.items():
        if not mpath.is_file():
            raise FileNotFoundError(f"Historical baseline missing: {mpath}")
        out["models"][bname] = {"path": str(mpath), "deterministic": det, "suites": {}}
        for sname, pool in suites.items():
            ep_specs = [(base_seed + i, pool[i % len(pool)]) for i in range(games)]
            n_w = min(workers, games)
            chunks = [ep_specs[i::n_w] for i in range(n_w)]
            rows: list[dict[str, Any]] = []
            with ctx.Pool(processes=n_w) as pool_exec:
                for part in pool_exec.map(_v1_worker_batch, [(str(mpath), c, det) for c in chunks if c]):
                    rows.extend(part)
            g = len(rows)
            total_shots = sum(r["shots"] for r in rows)
            total_kills = sum(r["kills"] for r in rows)
            total_alive = sum(r["alive_frames"] for r in rows)
            mean_rank = float(np.mean([r["rank"] for r in rows]))
            row_stats = {
                "players": 2,
                "games": g,
                "wins": sum(1 for r in rows if r["won"]),
                "win_rate": round(sum(1 for r in rows if r["won"]) / max(1, g), 4),
                "draw_rate": round(sum(1 for r in rows if r["draw"]) / max(1, g), 4),
                "mean_rank": round(mean_rank, 4),
                "rank_score_pct": round((2.0 - mean_rank) / 1.0, 4),
                "kills_per_game": round(total_kills / max(1, g), 4),
                "self_kill_rate": round(sum(r["self_kills"] for r in rows) / max(1, g), 4),
                "shots_per_game": round(total_shots / max(1, g), 2),
                "effective_fire_rate": round(total_shots / max(1, total_alive), 5),
                "hit_efficiency": round(total_kills / max(1, total_shots), 4),
                "mean_survival_frames": round(total_alive / max(1, g), 1),
            }
            out["models"][bname]["suites"][sname] = row_stats
            print(
                f"  [1v1 baseline {bname} / {sname}] ({g}g): win={row_stats['win_rate']:.1%}, "
                f"kills={row_stats['kills_per_game']:.2f}, sk={row_stats['self_kill_rate']:.3f}",
                flush=True,
            )
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--games_per_mode", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--base_seed", type=int, default=410_000)
    parser.add_argument(
        "--opponent_pool",
        choices=("unseen_builtin", "novel_holdout", "gpt62_duel", "gpt62_ffa", "all"),
        default="unseen_builtin",
    )
    parser.add_argument(
        "--policy_preset",
        choices=("smoke", "standard", "sensitivity", "pilot_compat", "recovery"),
        default="standard",
    )
    parser.add_argument("--eval_v1_baselines", action="store_true")
    parser.add_argument("--policy", action="append", help="Limit the preset to the named policy. Repeat as needed.")
    parser.add_argument("--players", type=int, choices=MODES, action="append", help="Limit evaluation to these arena sizes.")
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args(argv)

    if args.eval_v1_baselines:
        res = eval_v1_baselines_1v1(
            games=args.games_per_mode,
            workers=args.workers,
            base_seed=args.base_seed,
        )
    else:
        if not args.checkpoint:
            parser.error("--checkpoint is required unless --eval_v1_baselines is set")
        res = evaluate_checkpoint(
            args.checkpoint,
            games_per_mode=args.games_per_mode,
            workers=args.workers,
            base_seed=args.base_seed,
            opponent_pool_name=args.opponent_pool,
            policy_preset=args.policy_preset,
            policy_names=tuple(args.policy) if args.policy else None,
            player_counts=tuple(args.players) if args.players else None,
        )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
