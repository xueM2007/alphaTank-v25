"""Recurrent PPO with a calibrated BC prior, curriculum and a frozen PFSP league."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tt2_universal"

from .ppo_league_env import ArenaPool, BC_MEMBER, DEV_SEEDS, LeagueEnv, MODES, OpponentMix, SHAPING_PROFILES, TEACHERS, stack_obs

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "ppo_v1"
ANCHOR = ROOT / "runs" / "bc_v2" / "exp_final_seed202" / "best_bc_v2.pt"
HEADS = ("rot", "mov", "shoot")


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


def initialize(args, device, explicit_options=()):
    import torch
    from .checkpoint import load_checkpoint

    model, payload = load_checkpoint(args.resume_ppo or args.init_checkpoint, map_location=device)
    if tuple(model.config.action_nvec) != (3, 3, 2) or model.actor_head.bias.numel() != 8:
        raise ValueError("The shoot calibration requires the V1 (3,3,2) action layout")
    meta = payload["training_meta"]
    if args.resume_ppo:
        if meta["stage"] != "ppo_v1" or payload["optimizer_state_dict"] is None:
            raise ValueError("--resume_ppo requires a complete PPO V1 trainer checkpoint")
        state = meta["extra"]
        # Resolve checkpoint options before constructing the optimizer or applying an LR override.
        saved_options = state.get("args", {})
        control_options = {"run_name", "resume_ppo", "init_checkpoint", "verify_prior", "device"}
        for name in saved_options.keys() - control_options - set(explicit_options):
            setattr(args, name, saved_options[name])
        ref = copy.deepcopy(model)
        ref.load_state_dict(state["ref_state_dict"])
    else:
        if meta["stage"].startswith("ppo"):
            raise ValueError("Use --resume_ppo for a PPO checkpoint")
        if not math.isfinite(args.init_prior_weight) or args.init_prior_weight <= 0:
            raise ValueError("--init_prior_weight must be finite and positive")
        with torch.no_grad():
            model.actor_head.bias[7].sub_(math.log(args.init_prior_weight))
        ref = copy.deepcopy(model)
        state = {}
    ref.eval().requires_grad_(False)
    ref.gru.flatten_parameters()
    fused = device.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5, fused=fused)
    if args.resume_ppo:
        saved = payload["optimizer_state_dict"]
        # load_state_dict uses the saved groups to choose the device and dtype of Adam's step.
        groups = [dict(group, fused=fused) for group in saved["param_groups"]]
        if fused:
            for group in groups:
                group["foreach"] = False
        optimizer.load_state_dict({**saved, "param_groups": groups})
        if "learning_rate" in explicit_options or getattr(args, "learning_rate_end", None) is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
    return model, ref, optimizer, state


def verify_prior(args, explicit_options=()):
    import torch
    from .checkpoint import load_checkpoint

    cpu = torch.device("cpu")
    original, _ = load_checkpoint(args.init_checkpoint, map_location=cpu)
    fresh = copy.copy(args)
    fresh.resume_ppo = None
    model, ref, _, _ = initialize(fresh, cpu)
    with torch.no_grad():
        latent = torch.randn(257, original.actor_head.in_features, generator=torch.Generator().manual_seed(103))
        old = original.actor_head(latent)
        expected = old[..., 6:].clone()
        expected[..., 1] -= math.log(args.init_prior_weight)
        calibrated = model.actor_head(latent)
        err = (calibrated[..., 6:].softmax(-1) - expected.softmax(-1)).abs().max().item()
        assert err < 1e-6 and torch.equal(old[..., :6], calibrated[..., :6])
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters(), strict=True))
        result = {"bias_index": 7, "probability_max_abs_error": err,
                  "other_logits_bitwise_equal": True, "frozen_reference": not any(p.requires_grad for p in ref.parameters())}
        if args.resume_ppo:
            restored, restored_ref, opt, _ = initialize(args, cpu, explicit_options)
            payload = torch.load(args.resume_ppo, map_location=cpu, weights_only=False)
            assert all(torch.equal(v, payload["model_state_dict"][k]) for k, v in restored.state_dict().items())
            assert all(torch.equal(v, ref.state_dict()[k]) for k, v in restored_ref.state_dict().items())
            saved = payload["optimizer_state_dict"]
            loaded = opt.state_dict()
            expected_groups = [dict(g, fused=False) for g in saved["param_groups"]]
            if "learning_rate" in explicit_options or getattr(args, "learning_rate_end", None) is not None:
                for group in expected_groups:
                    group["lr"] = args.learning_rate
            assert loaded["param_groups"] == expected_groups
            assert loaded["state"].keys() == saved["state"].keys()
            for p, entry in saved["state"].items():
                for k, v in entry.items():
                    assert torch.equal(loaded["state"][p][k], v) if torch.is_tensor(v) else loaded["state"][p][k] == v
            result.update(resume_weights_bitwise_equal=True, resume_reference_equal=True,
                          restored_optimizer_slots=len(loaded["state"]))
    print(json.dumps(result), flush=True)


class History:
    def __init__(self, state):
        self.modes = {n: deque(state.get("modes", {}).get(str(n), ()), maxlen=100) for n in MODES}
        self.opponents = defaultdict(lambda: deque(maxlen=100))
        for name, values in state.get("opponents", {}).items():
            self.opponents[name].extend(values)

    def add(self, row):
        self.modes[row["players"]].append(row)
        # FFA attribution is match-level: each distinct opponent gets one sample.
        for name in set(row["lineup"]) - {"learner"}:
            self.opponents[name].append((row["win"], row["rank_score_pct"]))

    def opponent(self, name):
        values = self.opponents.get(name, ())
        if not values:
            return {"games": 0, "win_rate": None, "rank_score_pct": None}
        win, rank = np.mean(values, axis=0)
        return {"games": len(values), "win_rate": float(win), "rank_score_pct": float(rank)}

    def pfsp(self, name):
        history = self.opponents.get(name, ())
        # Two pseudo-matches at 50% temper the first few observations.
        strength = (1.0 + sum((w + r) * .5 for w, r in history)) / (2 + len(history))
        return .1 + (1 - strength) ** 1.5

    def summaries(self):
        fields = {"win_rate": "win", "top3_rate": "top3", "self_kill_rate": "self_kill",
                  "kills_per_game": "kills", "shots_per_game": "shots", "rank_score_pct": "rank_score_pct",
                  "timeout_rate": "timeout_survivor"}
        return {f"{n}p": {"games": len(rows), **{
            k: float(np.mean([r[v] for r in rows])) if rows else None for k, v in fields.items()
        }} for n, rows in self.modes.items()}

    def state(self):
        return {"modes": {str(k): list(v) for k, v in self.modes.items()},
                "opponents": {k: list(v) for k, v in self.opponents.items()}}


def schedule(args, update, members, history, rng=None):
    if update <= args.curriculum_updates:
        fraction = (update - 1) / max(1, args.curriculum_updates - 1)
        easy, hard = (5, 3, 2, 1, .5), (1, 1, 2, 3, 4)
        teachers = {name: (1 - fraction) * a + fraction * b
                    for name, a, b in zip(TEACHERS, easy, hard, strict=True)}
        snapshots = {BC_MEMBER: 1.0}
        stage = "4A"
    else:
        teachers = {name: history.pfsp(name) for name in TEACHERS}
        snapshots = {name: history.pfsp(name) for name in members}
        limit = getattr(args, "active_league_models", 0)
        if 0 < limit < len(snapshots):
            if rng is None:
                rng = np.random.default_rng(update)
            weights = np.asarray(list(snapshots.values()), dtype=np.float64)
            chosen = rng.choice(members, size=limit, replace=False, p=weights / weights.sum())
            snapshots = {name: snapshots[name] for name in chosen.tolist()}
        stage = "4B"
    mix = OpponentMix(teachers, snapshots, args.self_play_prob, args.max_sp_seats)
    return mix, {"stage": stage, "teacher_weights": teachers, "snapshot_weights": snapshots}


class FrozenLeague:
    def __init__(self, ref, directory, num_envs, device, members=()):
        from .net import RecurrentStateManager

        self.ref, self.directory, self.device = ref, directory, device
        self.models = {BC_MEMBER: ref}
        self._finishing = {}
        self.manager = RecurrentStateManager(num_envs, 9, ref.config.gru_hidden_size,
                                             ref.config.gru_num_layers, device)
        self.ref_hidden = ref.init_hidden(num_envs)
        self.sync_members(members)

    def _load(self, member, device):
        import torch
        from .checkpoint import load_checkpoint

        with torch.inference_mode(False):
            net, _ = load_checkpoint(self.directory / f"{member}.pt", map_location=device)
            net.eval().requires_grad_(False)
            net.gru.flatten_parameters()
            return net

    @staticmethod
    def _snapshot_groups(env):
        groups = defaultdict(list)
        for i, match in env.matches.items():
            for seat in match.snapshot_seats:
                if seat in env.obs[i]:
                    groups[match.lineup[seat]].append((i, seat))
        return groups

    def sync_members(self, members, env=None):
        from .net import RecurrentStateManager

        keep = set(members) | {BC_MEMBER}
        # An existing match can outlive FIFO eviction. Its remaining seats finish on
        # CPU with their current GRU state, keeping the resident GPU pool bounded.
        groups = self._snapshot_groups(env) if env is not None else {}
        finishing = groups.keys() - keep
        self._finishing = {m: v for m, v in self._finishing.items() if m in finishing}
        for member in finishing - self._finishing.keys():
            net = self.models.pop(member, None)
            net = self._load(member, "cpu") if net is None else net.cpu()
            manager = RecurrentStateManager(self.manager.num_envs, 9, net.config.gru_hidden_size,
                                            net.config.gru_num_layers, "cpu")
            ids, seats = zip(*groups[member])
            manager.set(ids, seats, self.manager.get(ids, seats))
            self._finishing[member] = net, manager
        for member in self.models.keys() - keep:
            self.models.pop(member)

    def forward(self, env, amp_ctx):
        import torch

        groups = self._snapshot_groups(env)
        actions, sampled, slots = defaultdict(dict), [], []
        with torch.inference_mode(), amp_ctx:
            # Keep the historical BC-first sampling order for the device RNG.
            for member in dict.fromkeys((BC_MEMBER, *groups)):
                pairs = groups.get(member)
                if not pairs:
                    continue
                if member in self._finishing:
                    model, manager = self._finishing[member]
                else:
                    if member not in self.models:
                        self.models[member] = self._load(member, self.device)
                    model, manager = self.models[member], self.manager
                ids, seats = zip(*pairs)
                batch = stack_obs([env.obs[i][s] for i, s in pairs])
                logits, flat, next_hidden = _actor_forward(model, batch, hidden_state=manager.get(ids, seats))
                manager.set(ids, seats, next_hidden.float())
                if manager is not self.manager:
                    logits = flat.to(self.device, non_blocking=True).split(model.config.action_nvec, dim=-1)
                sampled.append(torch.stack([torch.multinomial(lg.float().softmax(-1), 1).squeeze(-1)
                                            for lg in logits], dim=-1))
                slots.extend(pairs)
            if sampled:
                for (i, seat), act in zip(slots, torch.cat(sampled, dim=0).cpu().tolist(), strict=True):
                    actions[i][seat] = act
        return actions, sum(map(len, groups.values()))

    def compute_ref_logits(self, obs_seq, starts_seq, amp_ctx):
        import torch

        with torch.inference_mode(), amp_ctx:
            _, ref_flat, next_h = _actor_forward(self.ref, obs_seq, hidden_state=self.ref_hidden,
                                                 episode_starts=starts_seq)
            self.ref_hidden = next_h.float().contiguous()
        # PPO may save this tensor for backward. Clone outside inference mode.
        with torch.inference_mode(False):
            return ref_flat.float().clone()


def collect(args, model, league, env, hidden, starts, history, amp_ctx=None):
    import torch

    amp_ctx = nullcontext() if amp_ctx is None else amp_ctx
    data = defaultdict(list)
    observations = defaultdict(list)
    episodes = []
    with torch.no_grad():
        for t in range(args.rollout_steps):
            obs = env.learner_obs()
            tensors = {k: torch.as_tensor(v, device=hidden.device) for k, v in obs.items()}
            for k, v in tensors.items():
                observations[k].append(v)
            if t % args.seq_len == 0:
                data["hidden"].append(hidden.detach())
            starts_t = torch.as_tensor(starts, dtype=torch.bool, device=hidden.device)
            opponents, seat_steps = league.forward(env, amp_ctx)
            with amp_ctx:
                act, logp, _, value, hidden = model.act(tensors, hidden_state=hidden, episode_starts=starts_t)
            hidden = hidden.float()
            rewards, dones, rows = env.step(act.cpu().tolist(), opponents)
            for row in rows:
                history.add(row)
            episodes.extend(rows)
            for key, val in (("actions", act), ("logp", logp.float()), ("values", value.float()), ("starts", starts_t)):
                data[key].append(val)
            for key, val in (("rewards", rewards), ("dones", dones)):
                data[key].append(torch.as_tensor(val, device=hidden.device))
            data["sp"].append(seat_steps)
            if dones.any():
                league.manager.reset_envs(dones)
            starts = dones
        with amp_ctx:
            bootstrap = model(env.learner_obs(), hidden_state=hidden, episode_starts=starts).value.float()
    sp = sum(data.pop("sp"))
    roll = {k: torch.stack(v) for k, v in data.items()}
    roll["obs"] = {k: torch.stack(v) for k, v in observations.items()}
    roll["ref_logits"] = league.compute_ref_logits(roll["obs"], roll["starts"], amp_ctx)
    adv = torch.empty_like(roll["rewards"])
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(args.rollout_steps)):
        live = (~roll["dones"][t]).float()
        delta = roll["rewards"][t] + args.gamma * live * bootstrap - roll["values"][t]
        carry = delta + args.gamma * args.gae_lambda * live * carry
        adv[t], bootstrap = carry, roll["values"][t]
    roll["returns"] = adv + roll["values"]
    roll["advantages"] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return roll, hidden, starts, episodes, sp


def optimize(args, model, optimizer, roll, warmup, coef, rng, amp_ctx=None):
    import torch

    amp_ctx = nullcontext() if amp_ctx is None else amp_ctx
    model.requires_grad_(not warmup)
    model.critic.requires_grad_(True)
    tmax, nenv = roll["logp"].shape
    device = roll["logp"].device
    by_length = defaultdict(list)
    for t in range(0, tmax, args.seq_len):
        by_length[min(args.seq_len, tmax - t)].extend((t, i) for i in range(nenv))
    # evaluate_actions does one full forward. Capture the same logits for headwise KL/entropy.
    emitted = []
    hook = model.actor_head.register_forward_hook(lambda _m, _args, out: emitted.append(out))
    sums, count = defaultdict(float), 0
    try:
        for _ in range(args.epochs):
            batches = []
            for length, chunks in by_length.items():
                shuffled = rng.permutation(chunks)
                batches.extend((length, shuffled[i:i + args.minibatch_sequences])
                               for i in range(0, len(chunks), args.minibatch_sequences))
            for idx in rng.permutation(len(batches)):
                length, chunks = batches[idx]
                t0, env = torch.as_tensor(chunks.T.copy(), device=device).unbind()
                ts = t0 + torch.arange(length, device=device)[:, None]
                h0 = roll["hidden"][t0 // args.seq_len, :, env, :].transpose(0, 1).contiguous()
                obs = {k: v[ts, env] for k, v in roll["obs"].items()}
                with amp_ctx:
                    logp, entropy, value, _ = model.evaluate_actions(obs, roll["actions"][ts, env], h0,
                                                                     roll["starts"][ts, env])
                logp, entropy, value = logp.float(), entropy.float(), value.float()
                current = emitted.pop().float().split(model.config.action_nvec, dim=-1)
                ref = roll["ref_logits"][ts, env].float().split(model.config.action_nvec, dim=-1)
                lp = [x.log_softmax(-1) for x in current]
                ref_lp = [x.log_softmax(-1) for x in ref]
                kls = [(q.exp() * (q - p)).sum(-1).mean() for p, q in zip(lp, ref_lp, strict=True)]
                ent = [-(p.exp() * p).sum(-1).mean() for p in lp]
                log_ratio = logp - roll["logp"][ts, env]
                ratio = log_ratio.exp()
                advantage = roll["advantages"][ts, env]
                pg = -torch.minimum(ratio * advantage,
                                    ratio.clamp(1 - args.clip, 1 + args.clip) * advantage).mean()
                old, target = roll["values"][ts, env], roll["returns"][ts, env]
                clipped = old + (value - old).clamp(-args.value_clip, args.value_clip)
                vf = .5 * torch.maximum((value - target).square(), (clipped - target).square()).mean()
                kl_rot, kl_mov, kl_shoot = kls
                kl = kl_rot + kl_mov + kl_shoot
                kl_weighted = kl_rot + kl_mov + args.shoot_kl_mult * kl_shoot
                ent_rot, ent_mov, ent_shoot = ent
                loss = args.value_coef * vf
                if not warmup:
                    loss = (loss + pg - args.entropy_coef * (ent_rot + ent_mov)
                            - args.shoot_entropy_coef * ent_shoot + coef * kl_weighted)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                optimizer.step()
                metrics = dict(loss=loss, policy_loss=pg, value_loss=vf, grad_norm=norm,
                               kl=kl, kl_weighted=kl_weighted, entropy=entropy.mean(),
                               shoot_prob=lp[2][..., 1].exp().mean(), approx_kl=((ratio - 1) - log_ratio).mean(),
                               clip_fraction=((ratio - 1).abs() > args.clip).float().mean())
                metrics.update({f"kl_{h}": v for h, v in zip(HEADS, kls, strict=True)})
                metrics.update({f"entropy_{h}": v for h, v in zip(HEADS, ent, strict=True)})
                values = torch.stack([v.detach() for v in metrics.values()]).cpu().tolist()
                weight = length * len(chunks)
                for k, v in zip(metrics, values, strict=True):
                    if not math.isfinite(v):
                        raise FloatingPointError(f"Nonfinite PPO metric {k}")
                    sums[k] += v * weight
                count += weight
    finally:
        hook.remove()
    variance = roll["returns"].var(unbiased=False).item()
    errvar = (roll["returns"] - roll["values"]).var(unbiased=False).item()
    return {**{k: v / count for k, v in sums.items()}, "explained_var": 1 - errvar / variance if variance else 0.,
            "return_variance": variance, "mean_reward": roll["rewards"].mean().item()}


def run_dev_eval(model, checkpoint, update, workers, target, dev_max_sk_target=None, *, train_metrics=None):
    import torch
    from . import eval_ppo_v1

    args = SimpleNamespace(opponent_pool="known_dev", base_seed=DEV_SEEDS[0], games_per_mode=50,
                           policy="deterministic", workers=workers, device=str(next(model.parameters()).device))
    start = time.perf_counter()
    was_training = model.training
    try:
        model.eval()
        # Inference mode leaves the critic warmup's per-parameter freeze flags intact.
        with torch.inference_mode():
            report = eval_ppo_v1.evaluate(args, model)
    finally:
        model.train(was_training)
    raw_macro = report["macro_mean"]["rank_score_pct"]
    max_sk = max(m["self_kill_rate"] for m in report["modes"].values())
    score = raw_macro
    selection = {}
    if dev_max_sk_target is not None:
        score = raw_macro - 2.0 * max(0.0, max_sk - dev_max_sk_target)
        selection = dict(selection_raw_macro=raw_macro, dev_max_sk=max_sk, selection_score=score)
        if train_metrics is not None:
            train_metrics.update(selection)
    report.update(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint),
                  checkpoint_update=update, action_assist=None, policy=args.policy,
                  extra_shoot_bias=0., elapsed_seconds=time.perf_counter() - start, **selection)
    write_json(target, report)
    print(json.dumps({"output": str(target), "elapsed_seconds": report["elapsed_seconds"],
                      "wins": report.get("wins"), "macro_mean": report["macro_mean"], **selection}), flush=True)
    return score


def train(args, explicit_options):
    import shutil
    import torch
    from .checkpoint import save_checkpoint
    from .eval_ppo_v1 import _configure_precision

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    update_rng = np.random.default_rng(args.seed + 1)
    directory = (RUNS / args.run_name).resolve()
    if (Path(args.run_name).is_absolute() or ".." in Path(args.run_name).parts
            or directory == RUNS.resolve() or not directory.is_relative_to(RUNS.resolve())):
        raise ValueError("--run_name must identify a run inside runs/ppo_v1")
    latest, best = directory / "latest_ppo_v1.pt", directory / "best_ppo_v1.pt"
    logfile = directory / "train_metrics.jsonl"
    pool_dir = directory / "league_pool"
    model, ref, optimizer, prev = initialize(args, device, explicit_options)
    if args.resume_ppo:
        _validate_args(args)
    use_bf16, amp_ctx = _configure_precision(device, args.amp_bf16)
    begin = prev.get("update", 0)
    schedule_options = {"learning_rate", "learning_rate_end", "kl_coef", "kl_coef_end"}
    schedule_begin = begin if args.resume_ppo and schedule_options.intersection(explicit_options) else 0
    if args.total_updates <= begin:
        raise ValueError("--total_updates must exceed the checkpoint's update number")
    if latest.exists() or logfile.exists():
        if not args.resume_ppo or args.resume_ppo.resolve() != latest:
            raise FileExistsError(f"Run already exists. Resume its latest checkpoint or use a fresh run name: {directory}")
        with logfile.open(encoding="utf8") as stream:
            last = next((line for line in reversed(stream.readlines()) if line.strip()), None)
        if not last or json.loads(last)["update"] != begin:
            raise ValueError("Metrics and checkpoint differ. Resume into a fresh run directory to preserve both.")
    if args.curriculum_updates is None:
        args.curriculum_updates = prev.get("curriculum_updates", min(30, max(1, args.total_updates // 3)))
    history = History(prev.get("history", {}))
    members = list(prev.get("members", [BC_MEMBER]))
    pool_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_ppo:
        source_dir = args.resume_ppo.resolve().parent
        if source_dir != directory:
            for name in members:
                shutil.copyfile(source_dir / "league_pool" / f"{name}.pt", pool_dir / f"{name}.pt")
            if (source_dir / "best_ppo_v1.pt").exists() and args.resume_ppo.resolve() == source_dir / "latest_ppo_v1.pt":
                shutil.copyfile(source_dir / "best_ppo_v1.pt", best)
        rng.bit_generator.state = prev["env_rng"]
        update_rng.bit_generator.state = prev["update_rng"]
        torch.set_rng_state(prev["cpu_rng"].cpu())
        if device.type == "cuda" and prev["cuda_rng"] is not None:
            torch.cuda.set_rng_state(prev["cuda_rng"].cpu(), device)
    else:
        save_checkpoint(pool_dir / f"{BC_MEMBER}.pt", ref, stage="ppo_calibrated_reference",
                        extra={"prior_weight": args.init_prior_weight})
    ref_cpu = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    prior_weight = prev.get("prior_weight", args.init_prior_weight)
    best_source, best_score = prev.get("best_source"), prev.get("best_score")
    if (best_source == "dev_macro_sk_penalized"
            and prev.get("args", {}).get("dev_max_sk_target") != args.dev_max_sk_target):
        best_source, best_score = None, None
    if not best.exists():
        best_source, best_score = None, None
    step, num_episodes = prev.get("steps", 0), prev.get("episodes", 0)
    mix, cfg = schedule(args, begin + 1, members, history, update_rng)
    started_at = time.perf_counter()
    with ArenaPool(args.num_envs, shaping_profile=args.shaping_profile) as pool:
        print(json.dumps({"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                          "workers": pool.identities, "resume_update": begin, "action_assist": None}), flush=True)
        env = LeagueEnv(pool, rng, args.mode_weights, mix)
        league = FrozenLeague(ref, pool_dir, args.num_envs, device, members)
        hidden = model.init_hidden(args.num_envs)
        starts = np.ones(args.num_envs, dtype=bool)
        for update in range(begin + 1, args.total_updates + 1):
            now = time.perf_counter()
            if update != begin + 1:
                mix, cfg = schedule(args, update, members, history, update_rng)
                env.set_opponent_mix(mix)
            warm = (update <= args.critic_warmup_updates
                    or (args.resume_ppo is not None and update <= begin + args.resume_critic_warmup))
            roll, hidden, starts, episodes, sp = collect(args, model, league, env, hidden, starts, history, amp_ctx)
            fraction = (update - schedule_begin - 1) / max(1, args.total_updates - schedule_begin - 1)
            coef = args.kl_coef_end + (args.kl_coef - args.kl_coef_end) * (1 - fraction)
            if args.learning_rate_end is not None:
                current_lr = args.learning_rate + (args.learning_rate_end - args.learning_rate) * fraction
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
            else:
                current_lr = optimizer.param_groups[0]["lr"]
            metrics = optimize(args, model, optimizer, roll, warm, coef, update_rng, amp_ctx)
            step += args.num_envs * args.rollout_steps
            num_episodes += len(episodes)
            dev_due = args.eval_interval > 0 and update % args.eval_interval == 0
            snapshot_id = None
            if (update % args.snapshot_interval == 0 or update == args.total_updates
                    or update == args.critic_warmup_updates + 1 or dev_due):
                snapshot_id = f"ppo_{update:08d}"
                save_checkpoint(pool_dir / f"{snapshot_id}.pt", model, stage="ppo_league_member",
                                global_step=step, extra={"update": update})
                members = [BC_MEMBER, *([m for m in members if m != BC_MEMBER] + [snapshot_id])[-args.pool_size:]]
                league.sync_members(members, env)
            summaries = history.summaries()
            source, score = None, None
            if dev_due:
                report = directory / "dev_eval" / f"update_{update:08d}.json"
                score = run_dev_eval(model, pool_dir / f"{snapshot_id}.pt", update, args.eval_workers, report,
                                     args.dev_max_sk_target, train_metrics=metrics)
                source = "dev_macro_rank_score" if args.dev_max_sk_target is None else "dev_macro_sk_penalized"
            elif not args.eval_interval:
                available = [s["rank_score_pct"] for s in summaries.values() if s["games"]]
                if len(available) == sum(w > 0 for w in args.mode_weights):
                    score, source = float(np.mean(available)), "training_rolling_macro_rank_score"
            improved = score is not None and (best_source != source or best_score is None or score > best_score)
            if improved:
                best_source, best_score = source, score
            save_best = improved or not best.exists()
            started, env.started = env.started, []
            elapsed = time.perf_counter() - now
            record = dict(update=update, steps=step, total_episodes=num_episodes, warmup=warm,
                          action_assist=None, amp_bf16=use_bf16, kl_coef=coef, lr=float(current_lr),
                          entropy_coef=args.entropy_coef, shoot_entropy_coef=args.shoot_entropy_coef, shoot_kl_mult=args.shoot_kl_mult,
                          shaping_profile=args.shaping_profile, sps=args.num_envs * args.rollout_steps / elapsed,
                          seconds=elapsed, modes=summaries, config=cfg, snapshot_saved=snapshot_id,
                          snapshot_seat_steps=sp, episodes=episodes, started_matches=started,
                          opponents={k: history.opponent(k) for k in (*TEACHERS, *members)},
                          selection_source=best_source or "provisional", best_score=best_score, **metrics)
            extra = dict(update=update, steps=step, episodes=num_episodes, members=members,
                         prior_weight=prior_weight, ref_state_dict=ref_cpu, history=history.state(),
                         best_source=best_source, best_score=best_score, curriculum_updates=args.curriculum_updates,
                         env_rng=rng.bit_generator.state, update_rng=update_rng.bit_generator.state,
                         cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                         args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         resume_episode_boundary=True)
            save_args = dict(optimizer=optimizer, stage="ppo_v1", global_step=step, episode_count=num_episodes,
                             seed=args.seed, metrics={**metrics, "update": update, "selection": best_source}, extra=extra)
            line = json.dumps(record, allow_nan=False)
            with logfile.open("a", encoding="utf8") as stream:
                stream.write(line + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            save_checkpoint(latest, model, **save_args)
            if save_best:
                save_checkpoint(best, model, **save_args)
            print(json.dumps({k: record[k] for k in ("update", "steps", "warmup", "sps", "mean_reward", "explained_var",
                              "loss", "kl", "kl_weighted", "kl_rot", "kl_mov", "kl_shoot", "entropy", "entropy_rot", "entropy_mov",
                              "entropy_shoot", "shoot_prob", "snapshot_seat_steps", "modes")}, allow_nan=False), flush=True)
    paths = sorted([latest, best, logfile, *pool_dir.glob("*.pt"), *(directory / "dev_eval").glob("*.json")])
    manifest = {"algorithm": "sha256", "files": {p.relative_to(directory).as_posix(): digest(p) for p in paths}}
    write_json(directory / "MANIFEST_SHA256.json", manifest)
    print(json.dumps({"steps": step, "episodes": num_episodes, "elapsed_seconds": time.perf_counter() - started_at,
                      "manifest_entries": len(paths), "run": str(directory)}), flush=True)


def _validate_args(args):
    if min(args.num_envs, args.rollout_steps, args.seq_len, args.total_updates, args.snapshot_interval,
           args.pool_size, args.eval_workers, args.epochs, args.minibatch_sequences) < 1:
        raise ValueError("Counts, lengths and snapshot interval must be positive")
    if min(args.eval_interval, args.critic_warmup_updates, args.resume_critic_warmup,
           args.curriculum_updates or 0, args.active_league_models) < 0:
        raise ValueError("Intervals, warmup lengths and the active league model count must be nonnegative")
    if args.learning_rate_end is not None and not 0 < args.learning_rate_end < math.inf:
        raise ValueError("--learning_rate_end must be finite and positive")
    if args.dev_max_sk_target is not None and not 0 <= args.dev_max_sk_target <= 1:
        raise ValueError("--dev_max_sk_target must be between 0 and 1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run_name", default="v1")
    parser.add_argument("--init_checkpoint", type=Path, default=ANCHOR)
    parser.add_argument("--resume_ppo", type=Path)
    parser.add_argument("--init_prior_weight", type=float, default=6.)
    parser.add_argument("--verify_prior", action="store_true")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--rollout_steps", type=int, default=256)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--total_updates", type=int, default=1000)
    parser.add_argument("--critic_warmup_updates", type=int, default=6)
    parser.add_argument("--resume_critic_warmup", type=int, default=0,
                        help="Critic-only updates at the start of a resumed run")
    parser.add_argument("--curriculum_updates", type=int)
    parser.add_argument("--self_play_prob", type=float, default=.25)
    parser.add_argument("--max_sp_seats", type=int, default=3)
    parser.add_argument("--mode_weights", type=float, nargs=4, default=(1, 1, 1, 1), metavar=("2P", "4P", "6P", "9P"))
    parser.add_argument("--snapshot_interval", type=int, default=25)
    parser.add_argument("--pool_size", type=int, default=12)
    parser.add_argument("--active_league_models", type=int, default=0,
                        help="Maximum PFSP snapshots sampled per 4B update (0 uses the whole league)")
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--eval_workers", type=int, default=8)
    parser.add_argument("--dev_max_sk_target", type=float, default=None,
                        help="Penalize dev selection when any mode's self-kill rate exceeds this target")
    parser.add_argument("--shaping_profile", choices=SHAPING_PROFILES, default="default")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatch_sequences", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=.996)
    parser.add_argument("--gae_lambda", type=float, default=.95)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--value_clip", type=float, default=.2)
    parser.add_argument("--value_coef", type=float, default=.5)
    parser.add_argument("--entropy_coef", type=float, default=.01)
    parser.add_argument("--shoot_entropy_coef", type=float, default=0.0)
    parser.add_argument("--shoot_kl_mult", type=float, default=3.0)
    parser.add_argument("--kl_coef", type=float, default=.4)
    parser.add_argument("--kl_coef_end", type=float, default=.05)
    parser.add_argument("--learning_rate", type=float, default=.0001)
    parser.add_argument("--learning_rate_end", type=float, default=None,
                        help="Final learning rate for linear annealing (default: constant)")
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--device", default="cuda")
    _add_amp_flag(parser, default=True)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    import torch
    torch.set_num_threads(1)
    explicit_options = {arg.split("=", 1)[0][2:].removeprefix("no_").removeprefix("no-")
                        for arg in argv if arg.startswith("--")}
    if args.verify_prior:
        verify_prior(args, explicit_options)
    else:
        train(args, explicit_options)


if __name__ == "__main__":
    main()
