"""Checkpoint serialization and V1->V2.5 zero-initialized surgery for UniversalTankNet V2.5."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from .checkpoint import load_checkpoint as load_checkpoint_v1
from .net import UniversalTankConfig, UniversalTankNet
from .obs_v25 import (
    BULLET_FEAT_DIM,
    CONTEXT_DIM,
    ENEMY_FEAT_DIM,
    MAP_DIM,
    MAX_BULLETS,
    MAX_ENEMIES,
    OBS_V25_SPEC,
    SELF_DIM,
)

CHECKPOINT_V25_SCHEMA = "tt2_universal_ckpt_v25"


def _make_v25_config() -> UniversalTankConfig:
    return UniversalTankConfig(
        self_dim=SELF_DIM,
        context_dim=CONTEXT_DIM,
        lidar_dim=16,
        wall_dim=MAP_DIM - 16,
        enemy_feat_dim=ENEMY_FEAT_DIM,
        max_enemies=MAX_ENEMIES,
        bullet_feat_dim=BULLET_FEAT_DIM,
        max_bullets=MAX_BULLETS,
        max_players=9,
        d_model=128,
        n_heads=4,
        gru_hidden_size=256,
        gru_num_layers=1,
        action_nvec=(3, 3, 2),
        use_enemy_self_attn=True,
    )


def save_checkpoint_v25(
    path: str | os.PathLike[str],
    model: UniversalTankNet,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    stage: str = "ppo_v25",
    global_step: int = 0,
    episode_count: int = 0,
    seed: int = 0,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save a V2.5 UniversalTankNet checkpoint."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_V25_SCHEMA,
        "created_at_unix": float(time.time()),
        "obs_spec": dict(OBS_V25_SPEC),
        "config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "training_meta": {
            "stage": str(stage),
            "global_step": int(global_step),
            "episode_count": int(episode_count),
            "seed": int(seed),
            "metrics": dict(metrics or {}),
            "extra": dict(extra or {}),
        },
    }
    tmp_path = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def load_checkpoint_v25(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    model: UniversalTankNet | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    strict: bool = True,
) -> tuple[UniversalTankNet, dict[str, Any]]:
    """Load and validate a V2.5 UniversalTankNet checkpoint."""
    if optimizer is not None and model is None:
        raise ValueError(
            "Pass the bound `model` when restoring `optimizer` in load_checkpoint_v25(), "
            "or load optimizer_state_dict after constructing the optimizer from the returned model."
        )

    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    schema = payload.get("schema_version")
    if schema != CHECKPOINT_V25_SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema {schema!r}; expected {CHECKPOINT_V25_SCHEMA!r}")

    obs_spec = payload.get("obs_spec")
    if obs_spec != OBS_V25_SPEC:
        raise ValueError(f"Incompatible V2.5 checkpoint obs_spec: {obs_spec!r} != {OBS_V25_SPEC!r}")

    cfg_dict = dict(payload["config"])
    if "action_nvec" in cfg_dict:
        cfg_dict["action_nvec"] = tuple(int(v) for v in cfg_dict["action_nvec"])
    config = UniversalTankConfig(**cfg_dict)

    if model is None:
        model = UniversalTankNet(config).to(map_location)
    elif model.config != config:
        raise ValueError(f"Provided model config {model.config} != checkpoint config {config}")

    model.load_state_dict(payload["model_state_dict"], strict=strict)

    if optimizer is not None:
        opt_state = payload.get("optimizer_state_dict")
        if opt_state is None:
            raise ValueError(f"Checkpoint {ckpt_path} does not contain optimizer_state_dict")
        optimizer.load_state_dict(opt_state)

    return model, payload


def upgrade_v1_to_v25(
    v1_ckpt_path: str | os.PathLike[str],
    map_location: str | torch.device = "cpu",
) -> tuple[UniversalTankNet, dict[str, Any]]:
    """Expand a V1 (self=16, bullet=11) model into V2.5 (self=26, bullet=16) with zero-init new inputs."""
    old_model, payload = load_checkpoint_v1(v1_ckpt_path, map_location=map_location)
    if old_model.config.self_dim != 16 or old_model.config.bullet_feat_dim != 11:
        raise ValueError(
            f"Expected V1 dimensions (self=16, bullet=11), got "
            f"(self={old_model.config.self_dim}, bullet={old_model.config.bullet_feat_dim})"
        )

    cfg = _make_v25_config()
    new_model = UniversalTankNet(cfg).to(map_location)

    old_sd = old_model.state_dict()
    new_sd = {}
    with torch.no_grad():
        for name, old_t in old_sd.items():
            if name in ("self_map_encoder.self_ctx_net.0.weight", "critic.global_tank_proj.0.weight"):
                # Old layout: [self_0..15 (16), context_0..7 (8)] = 24.
                # New layout: [self_0..15 (16), self_16..25 (10 zeros), context_0..7 (8)] = 34.
                expanded = torch.zeros(old_t.shape[0], 34, dtype=old_t.dtype, device=old_t.device)
                expanded[:, :16] = old_t[:, :16]
                expanded[:, 26:34] = old_t[:, 16:24]
                new_sd[name] = expanded
            elif name == "bullet_encoder.net.0.weight":
                # Old layout: 11 features. New layout: 16 features ([11..15] zeros).
                expanded = torch.zeros(old_t.shape[0], 16, dtype=old_t.dtype, device=old_t.device)
                expanded[:, :11] = old_t
                new_sd[name] = expanded
            else:
                new_sd[name] = old_t.clone()

    new_model.load_state_dict(new_sd, strict=True)
    return new_model, payload
