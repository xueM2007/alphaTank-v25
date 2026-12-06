"""Evaluate V2.5 bounce-aware UniversalTankNet checkpoints across pools and HTML 9p."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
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

from .env_v25 import HOLDOUT_BOTS_V25, TT2HoldoutSessionV25, TT2SessionV25
from .ppo_v25_env import ArenaPoolV25, BASE_TEACHERS, DEV_SEEDS, MatchV25, MODES, stack_obs

ROOT = Path(__file__).resolve().parent
RUNS_V25 = ROOT / "runs" / "ppo_v25"
REPORT_V25 = ROOT / "reports" / "phase5_v25"
HTML_9P_RIVALS = ("gpt62", "gpt15", "gpt13", "cppo2", "gpt08", "gpt02", "ppos", "smart")
POLICIES = ("deterministic", "stochastic", "det_move_stoch_shoot")
POOLS = ("unseen_builtin", "novel_holdout", "gpt62_duel", "gpt62_ffa", "known_dev", "html_9p")
RATE_FIELDS = {
    "win_rate": "win",
    "top3_rate": "top3",
    "self_kill_rate": "self_kill",
    "draw_rate": "draw",
    "timeout_rate": "timeout",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def _actor_forward(model, obs, hidden_state=None, episode_starts=None):
    ego_summary, lead_shape, _ = model.encode_spatial(obs, return_attn=False)
    actor_latent, next_hidden = model._run_gru(ego_summary, lead_shape, hidden_state, episode_starts)
    flat_logits = model.actor_head(model.actor_mlp(actor_latent))
    if lead_shape == ():
        flat_logits = flat_logits.squeeze(0)
    return flat_logits.split(model.config.action_nvec, dim=-1), flat_logits, next_hidden


def _add_amp_flag(parser, *, default):
    parser.add_argument("--amp_bf16", action=argparse.BooleanOptionalAction, default=default,
                        help="Use bfloat16 autocast on supported CUDA devices")
    parser.add_argument("--no_amp_bf16", dest="amp_bf16", action="store_false", default=argparse.SUPPRESS,
                        help="Disable bfloat16 autocast (alias for --no-amp_bf16)")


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
    if name == "novel_holdout":
        return HOLDOUT_BOTS_V25, MODES, TT2HoldoutSessionV25
    if name == "gpt62_duel":
        return ("gpt62",), (2,), TT2SessionV25
    if name == "gpt62_ffa":
        return ("gpt62",), (4, 6, 9), TT2SessionV25
    if name == "known_dev":
        return BASE_TEACHERS, MODES, TT2SessionV25
    if name == "unseen_builtin":
        return ("gpt02", "ppos", "smart", "aggro"), MODES, TT2SessionV25
    if name == "html_9p":
        return HTML_9P_RIVALS, (9,), TT2SessionV25
    raise ValueError(f"Unknown V2.5 evaluation pool {name}")


def choose(logits, policy, generators):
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
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize(rows):
    n = len(rows)
    kills, shots = sum(r["kills"] for r in rows), sum(r["shots"] for r in rows)
    survival = sum(r["survival_frames"] for r in rows)
    counts = {k: sum(r[v] for r in rows) for k, v in RATE_FIELDS.items()}
    return {
        "games": n,
        "wins": counts["win_rate"],
        **{k: v / n for k, v in counts.items()},
        "mean_rank": sum(r["scored_rank"] for r in rows) / n,
        "rank_score_pct": sum(r["rank_score_pct"] for r in rows) / n,
        "kills_per_game": kills / n,
        "shots_per_game": shots / n,
        "hit_efficiency": kills / max(shots, 1),
        "effective_fire_rate": shots / max(survival, 1),
        "mean_survival_frames": survival / n,
        "wilson95": {
            **{k: wilson(v, n) for k, v in counts.items()},
            "hit_efficiency": wilson(kills, shots) if kills <= shots else None,
        },
    }


def evaluate(args, model):
    import torch

    use_bf16, amp_ctx = _configure_precision(next(model.parameters()).device, getattr(args, "amp_bf16", False))
    rivals, modes, session_type = pool_spec(args.opponent_pool)
    if args.opponent_pool == "known_dev" and (
        args.games_per_mode != 50 or not DEV_SEEDS[0] <= args.base_seed <= DEV_SEEDS[1] - 3000 - 49
    ):
        raise ValueError("Development evaluation requires 50 games per mode inside 455000..459999")
    if args.games_per_mode > 1000:
        raise ValueError("The independent mode seed blocks hold at most 1000 games each")
    by_mode = {}
    completed = []
    workers = min(args.workers, args.games_per_mode)
    with ArenaPoolV25(workers, session_type, full_round=True) as pool, torch.inference_mode():
        identities = pool.identities
        for n in modes:
            pending = deque()
            for game in range(args.games_per_mode):
                seed = args.base_seed + 1000 * MODES.index(n) + game
                rng = np.random.default_rng(seed)
                seat = int(rng.integers(n))
                if args.opponent_pool == "html_9p":
                    roles = list(HTML_9P_RIVALS)
                else:
                    roles = rng.choice(
                        rivals,
                        size=n - 1,
                        replace=args.opponent_pool == "novel_holdout" or len(rivals) < n - 1,
                    ).tolist()
                roles.insert(seat, "learner")
                pending.append(MatchV25(seed, seat, tuple(roles)))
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
            print(
                f"{n}p games={len(rows)} wins={summary['wins']} rank={summary['mean_rank']:.3f} "
                f"top3={summary['top3_rate']:.3f} sk={summary['self_kill_rate']:.3f} shots={summary['shots_per_game']:.2f}",
                flush=True,
            )
    numeric = [k for k in next(iter(by_mode.values())) if k not in ("games", "wins", "wilson95")]
    macro = {k: float(np.mean([m[k] for m in by_mode.values()])) for k in numeric}
    macro_ci = {}
    for k in RATE_FIELDS:
        half_low = math.sqrt(sum((m[k] - m["wilson95"][k][0]) ** 2 for m in by_mode.values())) / len(modes)
        half_hi = math.sqrt(sum((m["wilson95"][k][1] - m[k]) ** 2 for m in by_mode.values())) / len(modes)
        macro_ci[k] = [max(0.0, macro[k] - half_low), min(1.0, macro[k] + half_hi)]
    return dict(
        opponent_pool=args.opponent_pool,
        opponents=list(rivals),
        base_seed=args.base_seed,
        amp_bf16=use_bf16,
        workers=identities,
        games_per_mode=args.games_per_mode,
        modes=by_mode,
        macro_mean=macro,
        macro_wilson_mover95=macro_ci,
        pooled_wilson95=summarize(completed)["wilson95"],
        episodes=completed,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games_per_mode", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base_seed", type=int)
    parser.add_argument("--opponent_pool", choices=POOLS, default="unseen_builtin")
    parser.add_argument("--policy", choices=POLICIES, default="deterministic")
    parser.add_argument("--device", default="cpu")
    _add_amp_flag(parser, default=False)
    parser.add_argument("--out_json", type=Path)
    args = parser.parse_args(argv)
    if min(args.games_per_mode, args.workers) < 1:
        parser.error("Game and worker counts must be positive")
    if args.base_seed is None:
        args.base_seed = DEV_SEEDS[0] if args.opponent_pool == "known_dev" else 455800
    target = (args.out_json or REPORT_V25 / f"{args.opponent_pool}_{args.policy}.json").resolve()
    if not (target.is_relative_to(REPORT_V25.resolve()) or target.is_relative_to(RUNS_V25.resolve())) or target.suffix != ".json":
        parser.error("Write V2.5 evaluation JSON inside reports/phase5_v25 or runs/ppo_v25")

    import torch
    from .checkpoint_v25 import load_checkpoint_v25

    torch.set_num_threads(1)
    model, payload = load_checkpoint_v25(args.checkpoint, map_location=args.device)
    model.eval().requires_grad_(False)
    target.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    report = evaluate(args, model)
    report.update(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=digest(args.checkpoint),
        checkpoint_update=payload["training_meta"]["extra"].get("update"),
        obs_version="v2.5",
        action_assist=None,
        policy=args.policy,
        elapsed_seconds=time.perf_counter() - start,
    )
    write_json(target, report)
    print(
        json.dumps({"output": str(target), "elapsed_seconds": report["elapsed_seconds"],
                    "wins": {k: v["wins"] for k, v in report["modes"].items()}, "macro_mean": report["macro_mean"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
