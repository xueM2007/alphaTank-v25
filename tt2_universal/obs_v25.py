"""Observation V2.5 wire layout with bounce-aware perception shared with bridge_v25.js."""

from gymnasium import spaces
import numpy as np

MAX_ENEMIES = 8
MAX_BULLETS = 48
SELF_DIM = 26
CONTEXT_DIM = 8
MAP_DIM = 109
ENEMY_FEAT_DIM = 18
BULLET_FEAT_DIM = 16
META_DIM = 20
OBS_V25_FLAT_DIM = (
    SELF_DIM
    + CONTEXT_DIM
    + MAP_DIM
    + MAX_ENEMIES * ENEMY_FEAT_DIM
    + MAX_ENEMIES
    + MAX_BULLETS * BULLET_FEAT_DIM
    + MAX_BULLETS
)  # 26 + 8 + 109 + 144 + 8 + 768 + 48 = 1111
HEADER_DIM = 4

OBS_V25_SPEC = {
    "obs_version": "v2.5",
    "self_dim": SELF_DIM,
    "context_dim": CONTEXT_DIM,
    "map_dim": MAP_DIM,
    "enemy_feat_dim": ENEMY_FEAT_DIM,
    "max_enemies": MAX_ENEMIES,
    "bullet_feat_dim": BULLET_FEAT_DIM,
    "max_bullets": MAX_BULLETS,
    "obs_v25_flat_dim": OBS_V25_FLAT_DIM,
    "action_nvec": [3, 3, 2],
}

_OBS_FIELDS = (
    ("self", (SELF_DIM,), -2.0, 2.0),
    ("context", (CONTEXT_DIM,), -2.0, 2.0),
    ("map", (MAP_DIM,), -2.0, 2.0),
    ("enemies", (MAX_ENEMIES, ENEMY_FEAT_DIM), -2.0, 2.0),
    ("enemy_mask", (MAX_ENEMIES,), 0.0, 1.0),
    ("bullets", (MAX_BULLETS, BULLET_FEAT_DIM), -2.0, 2.0),
    ("bullet_mask", (MAX_BULLETS,), 0.0, 1.0),
)

_META_FIELDS = (
    ("round_ended", bool),
    ("timeout_draw", bool),
    ("all_dead_draw", bool),
    ("seat_won", bool),
    ("seat_alive", bool),
    ("died_this_step", bool),
    ("self_kill_this_step", bool),
    ("killed_by_enemy_this_step", bool),
    ("kills_this_step", int),
    ("shots_this_step", int),
    ("seat_rank", float),
    ("min_enemy_bfs", int),
    ("min_enemy_dist", float),
    ("round_frames", int),
    ("alive_count", int),
    ("muzzle_hits_enemy", bool),
    ("muzzle_hits_self", bool),
    ("truncated_bullets", int),
    ("truncated_enemies", int),
    ("same_frame_deaths", int),
)


def make_obs_v25_space():
    return spaces.Dict({
        name: spaces.Box(low, high, shape=shape, dtype=np.float32)
        for name, shape, low, high in _OBS_FIELDS
    })


def _unpack_meta(values):
    info = {name: convert(value) for (name, convert), value in zip(_META_FIELDS, values)}
    info["timeout_survivor"] = info["timeout_draw"] and info["seat_alive"]
    return info


def unpack_seat_packet_v25(seat_floats):
    """Return independent writable observations and scalar metadata for one V2.5 seat."""
    packet = np.asarray(seat_floats, dtype=np.float32)
    if packet.shape != (META_DIM + OBS_V25_FLAT_DIM,):
        raise ValueError(f"Invalid V2.5 seat packet shape {packet.shape}")
    info = _unpack_meta(packet[:META_DIM])
    body = packet[META_DIM:].copy()
    obs = {}
    offset = 0
    for name, shape, _, _ in _OBS_FIELDS:
        length = shape[0] if len(shape) == 1 else shape[0] * shape[1]
        obs[name] = body[offset : offset + length].reshape(shape)
        offset += length
    info["countdown_active"] = bool(obs["context"][5])
    return obs, info
