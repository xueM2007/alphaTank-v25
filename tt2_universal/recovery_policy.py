"""Optional inference controls for the BC v2 recovery experiments."""

import numpy as np


ANGLE_HOLD = 1
STAY_STILL = 1
COOLDOWN = 8
CLIP_USED = 9
ALIVE = 10
MUZZLE_HITS_ENEMY = 11
MUZZLE_HITS_SELF = 12
MUZZLE_ENEMY_DISTANCE = 13
MUZZLE_ENEMY_BOUNCES = 14
LAST_COOLDOWN_FRAME = 1 / 18 + 1e-6
MUZZLE_RANGE = 550
GUARDED = "bc_guarded"
AIMED = "bc_aimed"
RECOVERY_CONTROLS = (GUARDED, AIMED)


def control_shot(
    observations: dict[str, np.ndarray], actions: np.ndarray, control: str,
) -> np.ndarray:
    """Reuse the exposed muzzle cues without changing the model or wire format."""
    self_obs = observations["self"]
    ready = (
        (self_obs[:, ALIVE] > 0.5)
        & (self_obs[:, COOLDOWN] <= LAST_COOLDOWN_FRAME)
        & (self_obs[:, CLIP_USED] < 1.0)
    )
    safe = ready & (self_obs[:, MUZZLE_HITS_SELF] < 0.5)
    output = actions.copy()
    if control == GUARDED:
        output[:, 2] = safe & (actions[:, 2] == 1)
    elif control == AIMED:
        aimed = (
            safe & (self_obs[:, MUZZLE_HITS_ENEMY] > 0.5)
            & (self_obs[:, MUZZLE_ENEMY_DISTANCE] <= 245 / MUZZLE_RANGE)
            & (self_obs[:, MUZZLE_ENEMY_BOUNCES] <= 0.5)
        )
        output[:, 2] = aimed
        # Rotation and movement precede the shot in the arena engine.
        output[aimed, 0] = ANGLE_HOLD
        output[aimed, 1] = STAY_STILL
    else:
        raise ValueError(f"Unknown firing control: {control}")
    return output
