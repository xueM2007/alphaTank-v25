"""Unified Tank Trouble 2 training environments and neural architecture."""

from .env_unified import AVAILABLE_BOTS, TT2MultiAgentSession, TT2UnifiedEnv
from .obs_v2 import make_obs_v2_space, unpack_seat_packet
from .rewards import RewardConfig, SeatRewardTracker
from .vec_env import TT2SubprocVecEnv

_NET_EXPORTS = {
    "ForwardOutput",
    "RecurrentStateManager",
    "UniversalTankConfig",
    "UniversalTankNet",
    "count_parameters_by_module",
    "pack_global_state",
}
_CKPT_EXPORTS = {
    "CHECKPOINT_SCHEMA_VERSION",
    "OBS_V2_SPEC",
    "load_checkpoint",
    "save_checkpoint",
}


def __getattr__(name: str):
    if name in _NET_EXPORTS:
        from . import net

        return getattr(net, name)
    if name in _CKPT_EXPORTS:
        from . import checkpoint

        return getattr(checkpoint, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AVAILABLE_BOTS",
    "TT2MultiAgentSession",
    "TT2UnifiedEnv",
    "TT2SubprocVecEnv",
    "make_obs_v2_space",
    "unpack_seat_packet",
    "RewardConfig",
    "SeatRewardTracker",
    "UniversalTankConfig",
    "UniversalTankNet",
    "ForwardOutput",
    "RecurrentStateManager",
    "pack_global_state",
    "count_parameters_by_module",
    "CHECKPOINT_SCHEMA_VERSION",
    "OBS_V2_SPEC",
    "save_checkpoint",
    "load_checkpoint",
]
