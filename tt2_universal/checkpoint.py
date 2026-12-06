"""Unified checkpoint serialization for UniversalTankNet (BC v2, Recurrent PPO, MAPPO)."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Mapping

import torch

from .net import UniversalTankConfig, UniversalTankNet
from .obs_v2 import (
    BULLET_FEAT_DIM,
    CONTEXT_DIM,
    ENEMY_FEAT_DIM,
    MAP_DIM,
    MAX_BULLETS,
    MAX_ENEMIES,
    OBS_V2_FLAT_DIM,
    SELF_DIM,
)

CHECKPOINT_SCHEMA_VERSION = "tt2_universal_ckpt_v1"

OBS_V2_SPEC: dict[str, Any] = {
    "obs_version": "v2",
    "self_dim": SELF_DIM,
    "context_dim": CONTEXT_DIM,
    "map_dim": MAP_DIM,
    "enemy_feat_dim": ENEMY_FEAT_DIM,
    "max_enemies": MAX_ENEMIES,
    "bullet_feat_dim": BULLET_FEAT_DIM,
    "max_bullets": MAX_BULLETS,
    "obs_v2_flat_dim": OBS_V2_FLAT_DIM,
    "action_nvec": [3, 3, 2],
}


def save_checkpoint(
    path: str | os.PathLike[str],
    model: UniversalTankNet,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    stage: str = "init",
    global_step: int = 0,
    episode_count: int = 0,
    seed: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save UniversalTankNet weights, config, optimizer state, and training metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")

    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "arch_name": "UniversalTankNetV1",
        "obs_spec": dict(OBS_V2_SPEC),
        "config": model.config.to_dict(),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "training_meta": {
            "stage": str(stage),
            "global_step": int(global_step),
            "episode_count": int(episode_count),
            "seed": None if seed is None else int(seed),
            "saved_at_unix": time.time(),
            "metrics": dict(metrics) if metrics is not None else {},
            "extra": dict(extra) if extra is not None else {},
        },
    }

    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def load_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    model: UniversalTankNet | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    strict: bool = True,
) -> tuple[UniversalTankNet, dict[str, Any]]:
    """Load and validate a UniversalTankNet checkpoint onto `map_location`.

    When restoring an `optimizer`, either pass the bound `model` in-place or
    construct the optimizer from the returned model and call
    `optimizer.load_state_dict(payload["optimizer_state_dict"])`.
    """
    if optimizer is not None and model is None:
        raise ValueError(
            "Pass the bound `model` when restoring `optimizer` in load_checkpoint(), "
            "or load optimizer_state_dict after constructing the optimizer from the returned model."
        )

    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    schema = payload.get("schema_version")
    if schema != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema {schema!r}; expected {CHECKPOINT_SCHEMA_VERSION!r}")

    obs_spec = payload.get("obs_spec")
    if obs_spec != OBS_V2_SPEC:
        raise ValueError(f"Incompatible checkpoint obs_spec: {obs_spec!r} != {OBS_V2_SPEC!r}")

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
