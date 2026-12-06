"""Raw PPO inference in the TT2 arena and on the frozen Phase 3 four-survivor branches."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tt2_universal"

from .ppo_league_env import ArenaPool, DEV_SEEDS, Match, MODES, TEACHERS, stack_obs
from .train_ppo_v1 import ANCHOR, ROOT, RUNS, digest, write_json

REPORT = ROOT / "reports" / "phase4_ppo_smoke"
FROZEN = ROOT / "reports" / "phase3_stage_branch_452550_replay" / "inputs.json"
FROZEN_SHA = "aebaf7c73db830214df30abe211917fdb3b730b7a53d45c0995d3a08da18c508"
POLICIES = ("deterministic", "stochastic", "det_move_stoch_shoot")
POOLS = ("unseen_builtin", "novel_holdout", "gpt62_duel", "gpt62_ffa", "known_dev")


def _actor_forward(model, obs, hidden_state=None, episode_starts=None):
    # A running trainer can import its dev evaluator after its own module was loaded.
    ego_summary, lead_shape, _ = model.encode_spatial(obs, return_attn=False)
    actor_latent, next_hidden = model._run_gru(ego_summary, lead_shape, hidden_state, episode_starts)
    flat_logits = model.actor_head(model.actor_mlp(actor_latent))
    if lead_shape == ():
        flat_logits = flat_logits.squeeze(0)
    return flat_logits.split(model.config.action_nvec, dim=-1), flat_logits, next_hidden


def _configure_precision(device, amp_bf16):
    import torch

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and amp_bf16 and torch.cuda.is_bf16_supported()
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    return use_bf16, amp_ctx


def pool_spec(name):
    from .env_unified import TT2MultiAgentSession

    if name == "novel_holdout":
        from .holdout_env import HOLDOUT_BOTS, TT2HoldoutSession
        return HOLDOUT_BOTS, MODES, TT2HoldoutSession
    if name == "gpt62_duel":
        return ("gpt62",), (2,), TT2MultiAgentSession
    if name == "gpt62_ffa":
        return ("gpt62",), (4, 6, 9), TT2MultiAgentSession
    if name == "known_dev":
        return TEACHERS, MODES, TT2MultiAgentSession
    if name == "unseen_builtin":
        return ("gpt02", "ppos", "smart", "aggro"), MODES, TT2MultiAgentSession
    raise ValueError(f"Unknown evaluation pool {name}")


def choose(logits, policy, generators):
    """Draw from the three unmodified head distributions, with one RNG stream per game."""
    import torch

    columns = []
    for j, head in enumerate(logits):
        if policy == "stochastic" or (policy == "det_move_stoch_shoot" and j == 2):
            cdf = head.softmax(-1).cumsum(-1)
            u = torch.as_tensor([r.random() for r in generators], device=head.device, dtype=head.dtype)
            columns.append((cdf < u[:, None]).sum(-1).clamp_max(head.shape[-1] - 1))
        else:
            columns.append(head.argmax(-1))
    return torch.stack(columns, -1).cpu().tolist()


def wilson(successes, trials):
    if not trials:
        return None
    z = 1.959963984540054
    p = successes / trials
    d = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / d
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / d
    return [max(0., center - half), min(1., center + half)]


RATE_FIELDS = {"win_rate": "win", "top3_rate": "top3", "self_kill_rate": "self_kill",
               "draw_rate": "draw", "timeout_rate": "timeout"}


def summarize(rows):
    n = len(rows)
    kills, shots = sum(r["kills"] for r in rows), sum(r["shots"] for r in rows)
    survival = sum(r["survival_frames"] for r in rows)
    counts = {k: sum(r[v] for r in rows) for k, v in RATE_FIELDS.items()}
    return {"games": n, "wins": counts["win_rate"], **{k: v / n for k, v in counts.items()},
            "mean_rank": sum(r["scored_rank"] for r in rows) / n,
            "rank_score_pct": sum(r["rank_score_pct"] for r in rows) / n,
            "kills_per_game": kills / n, "shots_per_game": shots / n,
            "hit_efficiency": kills / max(shots, 1), "effective_fire_rate": shots / max(survival, 1),
            "mean_survival_frames": survival / n,
            "wilson95": {**{k: wilson(v, n) for k, v in counts.items()},
                         "hit_efficiency": wilson(kills, shots) if kills <= shots else None}}


def evaluate(args, model):
    import torch

    use_bf16, amp_ctx = _configure_precision(next(model.parameters()).device, getattr(args, "amp_bf16", False))
    rivals, modes, session_type = pool_spec(args.opponent_pool)
    if args.opponent_pool == "known_dev" and (args.games_per_mode != 50 or not
            DEV_SEEDS[0] <= args.base_seed <= DEV_SEEDS[1] - 3000 - 49):
        raise ValueError("Development evaluation requires 50 games per mode inside 455000..459999")
    if args.games_per_mode > 1000:
        raise ValueError("The independent mode seed blocks hold at most 1000 games each")
    by_mode = {}
    completed = []
    workers = min(args.workers, args.games_per_mode)
    with ArenaPool(workers, session_type, full_round=True) as pool, torch.inference_mode():
        identities = pool.identities
        for n in modes:
            pending = deque()
            for game in range(args.games_per_mode):
                seed = args.base_seed + 1000 * MODES.index(n) + game
                rng = np.random.default_rng(seed)
                seat = int(rng.integers(n))
                roles = rng.choice(rivals, size=n - 1, replace=args.opponent_pool == "novel_holdout"
                                   or len(rivals) < n - 1).tolist()
                roles.insert(seat, "learner")
                pending.append(Match(seed, seat, tuple(roles)))
            matches, obs, generators = {}, {}, {}
            rows = []
            hidden = model.init_hidden(workers)

            def assign(free):
                new = {i: pending.popleft() for i in free if pending}
                matches.update(new)
                obs.update(pool.exchange("reset", new))
                for i, match in new.items():
                    hidden[:, i].zero_()
                    generators[i] = np.random.default_rng([match.seed, n, 742])

            assign(range(workers))
            while matches:
                ids = sorted(matches)
                batch = stack_obs([obs[i][matches[i].seat] for i in ids])
                with amp_ctx:
                    logits, _, next_hidden = _actor_forward(model, batch, hidden_state=hidden[:, ids])
                hidden[:, ids] = next_hidden.float()
                actions = choose([head.float() for head in logits], args.policy, [generators[i] for i in ids])
                replies = pool.exchange("step", {i: {matches[i].seat: a} for i, a in zip(ids, actions, strict=True)})
                free = []
                for i, (observed, _, row) in replies.items():
                    if row is None:
                        obs[i] = observed
                    else:
                        rows.append(row)
                        del matches[i]
                        free.append(i)
                assign(free)
            rows.sort(key=lambda x: x["seed"])
            completed.extend(rows)
            summary = summarize(rows)
            by_mode[f"{n}p"] = summary
            print(f"{n}p games={len(rows)} wins={summary['wins']} rank={summary['mean_rank']:.3f} "
                  f"top3={summary['top3_rate']:.3f} shots={summary['shots_per_game']:.2f}", flush=True)
    numeric = [k for k in next(iter(by_mode.values())) if k not in ("games", "wins", "wilson95")]
    macro = {k: float(np.mean([m[k] for m in by_mode.values()])) for k in numeric}
    # Equal-weight independent-mode intervals via MOVER using the per-mode Wilson bounds.
    macro_ci = {}
    for k in RATE_FIELDS:
        half_low = math.sqrt(sum((m[k] - m["wilson95"][k][0]) ** 2 for m in by_mode.values())) / len(modes)
        half_hi = math.sqrt(sum((m["wilson95"][k][1] - m[k]) ** 2 for m in by_mode.values())) / len(modes)
        macro_ci[k] = [max(0., macro[k] - half_low), min(1., macro[k] + half_hi)]
    return dict(opponent_pool=args.opponent_pool, opponents=rivals, base_seed=args.base_seed, amp_bf16=use_bf16,
                workers=identities, games_per_mode=args.games_per_mode, modes=by_mode, macro_mean=macro,
                macro_wilson_mover95=macro_ci, pooled_wilson95=summarize(completed)["wilson95"], episodes=completed,
                hit_efficiency_definition="opponent kills / shots fired; zero when no shot was fired",
                rank_accounting="unranked scores last, top3 uses positive official rank, ties keep fractional rank")


def _ppo_bridge(stock, prefix_flag):
    # The frozen bridge has two possible historical controllers and no raw suffix.
    # Extend this specific version in memory, retaining its original callbacks/RNG in the prefix.
    replacements = {
        "super.reset(seed, engineRoles, limit, flags);":
            f"super.reset(seed, engineRoles, limit, flags | {prefix_flag});",
        "const teacherChoice = teacher.act(me, state, helpers);": """
        if (state.roundFrames > switchAt) {
          this.actionAssist = null;
          this.frameActions[seat] = action(proposed);
          return proposed;
        }
        const teacherChoice = teacher.act(me, state, helpers);""",
    }
    for old, new in replacements.items():
        if stock.count(old) != 1:
            raise RuntimeError("Unrecognized frozen stage bridge")
        stock = stock.replace(old, new)
    return stock


def _ppo_branch(case, source, origin, model, policy, scratch, branch_script):
    import subprocess
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    from . import env_unified

    seat, cut = case["seat"], origin["first_four"]["frame"]
    capture = scratch / "ppo_capture.json"
    settings = {**os.environ, "TT2_BRANCH_SEAT": str(seat), "TT2_BRANCH_SWITCH_AT": str(cut),
                "TT2_BRANCH_SOURCE": source, "TT2_BRANCH_CAPTURE": str(capture)}

    def launch(_argv, **kwargs):
        return subprocess.Popen(["node", "-e", branch_script], cwd=ROOT, env=settings, **kwargs)

    # The stock session still owns its binary protocol, shutdown and child handles.
    with patch.object(env_unified, "subprocess", SimpleNamespace(Popen=launch, PIPE=subprocess.PIPE)):
        session = env_unified.TT2MultiAgentSession(max_round_frames=3600)
    roles = list(case["teacher_roles"])
    roles[seat] = "external"
    hidden = None
    requested, prefix_hidden = [], None
    rng = np.random.default_rng([case["seed"], case["players"], int(source == "p3e"), 742])
    with session, torch.inference_mode():
        obs, infos = session.reset(seed=case["seed"], n_players=case["players"], seat_roles=roles,
                                   fast_forward_mode="none", action_assist="none")
        while not session.round_ended and infos[seat]["seat_alive"]:
            frame = session.round_frames
            if frame == cut:
                prefix_hidden = hashlib.sha256(hidden.cpu().contiguous().numpy().tobytes()).hexdigest()
            out = model(obs[seat], hidden_state=hidden)
            hidden = out.hidden_state
            if frame < cut:
                # The frozen legacy shadow action is part of its RNG-exact historical prefix.
                action = origin["trace"][frame][2][1]
            else:
                rot, mov, shoot = choose([x.unsqueeze(0) for x in out.logits], policy, [rng])[0]
                action = [rot - 1, mov - 1, shoot]
                requested.append(action)
            obs, _, _, _, infos = session.step({seat: action})
        while not session.round_ended:
            session.step({}, substeps=255)
        last_frame = session.round_frames
    replay = json.loads(capture.read_text(encoding="utf8"))
    if (prefix_hidden is None or not requested or replay["terminal_frame"] != last_frame or
            replay["first_four"] != origin["first_four"] or replay["stage_state"] != origin["stage_state"] or
            replay["trace"][:cut] != origin["trace"][:cut]):
        raise RuntimeError(f"PPO prefix verification failed at {case['seed']} / {source}")
    for step, action in enumerate(requested, cut):
        _, applied, shadow = replay["trace"][step]
        if applied[seat] != action or shadow is not None:
            raise RuntimeError(f"PPO action was changed at {case['seed']} / {source} / {step + 1}")
    return {"win": replay["winner_seat"] == seat, "rank": replay["ranks"][seat],
            "ending": replay["ending"], "terminal_frame": last_frame, "prefix_gru_frames": cut,
            "prefix_hidden_sha256": prefix_hidden, "verified_raw_actions": len(requested)}


@contextmanager
def _scratch(root):
    import shutil
    import uuid

    root = root.resolve()
    directory = root / ("prefix_" + uuid.uuid4().hex)
    directory.mkdir()  # Inherit the report directory's Windows access rules.
    try:
        yield directory
    finally:
        if directory.resolve().parent != root:
            raise RuntimeError("Unexpected branch scratch path")
        shutil.rmtree(directory)


def evaluate_branches(args, model, scratch_root):
    import torch
    from . import env_unified, stage_branch
    from .checkpoint import load_checkpoint
    from .eval_bc_v2 import _extract_ckpt_calibration

    if digest(FROZEN) != FROZEN_SHA:
        raise RuntimeError("Frozen 452550 inputs changed")
    spec = json.loads(FROZEN.read_text(encoding="utf8"))
    for path in (ANCHOR, Path(stage_branch.__file__), stage_branch.BRIDGE):
        if digest(path) != spec["sources_sha256"][path.relative_to(ROOT.parent).as_posix()]:
            raise RuntimeError(f"Frozen original dependency changed: {path.name}")
    if len(spec["cases"]) != 24 or spec["sources"] != ["teacher", "p3e"] or spec["max_frames"] != 3600:
        raise ValueError("Unexpected frozen design")
    torch.use_deterministic_algorithms(True)
    legacy, payload = load_checkpoint(ANCHOR, map_location="cpu")
    weight, _, threshold = _extract_ckpt_calibration(payload)
    legacy_policy = (legacy.eval(), weight, threshold)
    raw_source = stage_branch.BRIDGE.read_text(encoding="utf8")
    script = _ppo_bridge(raw_source, env_unified._mode_flags("none", "crowd_survival"))
    cases, paired = [], []
    for case in spec["cases"]:
        for source in spec["sources"]:
            with _scratch(scratch_root) as scratch:
                def historical(label, at):
                    return stage_branch.open_result(scratch, FROZEN, case, source, label, at, True, legacy_policy)[0]

                origin = historical("origin", -1)
                status = stage_branch.reason(origin)
                row = {k: case[k] for k in ("players", "route", "seed", "seat")}
                row.update(source=source, eligibility=status)
                cases.append(row)
                if status != "eligible":
                    continue
                cut = origin["first_four"]["frame"]
                switched = historical("switch", cut)
                if (origin["trace"][:cut] != switched["trace"][:cut] or
                        origin["stage_state"] != switched["stage_state"] or origin["first_four"] != switched["first_four"]):
                    raise RuntimeError(f"Historical branch diverged at {case['seed']} / {source}")
                teacher, p3e = (origin, switched) if source == "teacher" else (switched, origin)
                row.update(frame=cut, alive=origin["first_four"]["alive"],
                           prefix_state_sha256=origin["trace"][cut - 1][0],
                           teacher_win=teacher["winner_seat"] == case["seat"],
                           p3e_win=p3e["winner_seat"] == case["seat"],
                           ppo=_ppo_branch(case, source, origin, model, args.policy, scratch, script))
                paired.append(row)
                print(f"PPO branch {len(paired)}: {case['players']}p {case['seed']} {source} "
                      f"frame={cut} win={int(row['ppo']['win'])}", flush=True)
    wins = {"gpt62": sum(r["teacher_win"] for r in paired), "p3e": sum(r["p3e_win"] for r in paired),
            "ppo": sum(r["ppo"]["win"] for r in paired)}
    n = len(paired)
    if (len(cases), n, wins["gpt62"], wins["p3e"]) != (48, 42, 31, 12):
        raise RuntimeError(f"Frozen cohort or historical baseline mismatch: {len(cases)}, {n}, {wins}")
    paired_counts = {}
    for name, field in (("gpt62", "teacher_win"), ("p3e", "p3e_win")):
        pairs = [(r["ppo"]["win"], r[field]) for r in paired]
        paired_counts[name] = {"both_win": pairs.count((True, True)), "ppo_only": pairs.count((True, False)),
                               "baseline_only": pairs.count((False, True)), "neither": pairs.count((False, False)),
                               "win_rate_delta": (wins["ppo"] - wins[name]) / n}
    return {"inputs_sha256": FROZEN_SHA, "original_games": len(cases), "eligible": n,
            "prefix_and_raw_action_checks_passed": True, "verified_historical_wins": {"gpt62": 31, "p3e": 12},
            "wins": wins, "win_rate": {k: v / n for k, v in wins.items()},
            "wilson95": {k: wilson(v, n) for k, v in wins.items()}, "paired": paired_counts, "cases": cases}


def main(argv=None):
    from .train_ppo_v1 import _add_amp_flag

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games_per_mode", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base_seed", type=int)
    parser.add_argument("--opponent_pool", choices=POOLS, default="unseen_builtin")
    parser.add_argument("--policy", choices=POLICIES, default="deterministic")
    parser.add_argument("--eval_stage_branch", action="store_true")
    parser.add_argument("--device", default="cpu")
    _add_amp_flag(parser, default=False)
    parser.add_argument("--out_json", type=Path)
    args = parser.parse_args(argv)
    if min(args.games_per_mode, args.workers) < 1:
        parser.error("Game and worker counts must be positive")
    if args.base_seed is None:
        args.base_seed = DEV_SEEDS[0] if args.opponent_pool == "known_dev" else 455800
    name = "stage_branch" if args.eval_stage_branch else args.opponent_pool
    target = (args.out_json or REPORT / f"{name}_{args.policy}.json").resolve()
    if not (target.is_relative_to(REPORT.resolve()) or target.is_relative_to(RUNS.resolve())) or target.suffix != ".json":
        parser.error("Write evaluation JSON inside reports/phase4_ppo_smoke or runs/ppo_v1")
    if args.eval_stage_branch and args.device != "cpu":
        parser.error("The frozen branch replay uses deterministic single-thread CPU inference")
    import torch
    from .checkpoint import load_checkpoint
    torch.set_num_threads(1)
    model, payload = load_checkpoint(args.checkpoint, map_location=args.device)
    if not payload["training_meta"]["stage"].startswith("ppo"):
        parser.error("Supply a calibrated PPO V1 checkpoint")
    model.eval().requires_grad_(False)
    target.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    report = evaluate_branches(args, model, target.parent) if args.eval_stage_branch else evaluate(args, model)
    report.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint),
                  checkpoint_update=payload["training_meta"]["extra"].get("update"), action_assist=None,
                  policy=args.policy, extra_shoot_bias=0., elapsed_seconds=time.perf_counter() - start)
    write_json(target, report)
    print(json.dumps({"output": str(target), "elapsed_seconds": report["elapsed_seconds"],
                      "wins": report.get("wins"), "macro_mean": report.get("macro_mean")}), flush=True)


if __name__ == "__main__":
    main()
