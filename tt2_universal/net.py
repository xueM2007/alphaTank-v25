"""Unified neural network architecture (UniversalTankNet V1) for Tank Trouble 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .obs_v2 import (
    BULLET_FEAT_DIM,
    CONTEXT_DIM,
    ENEMY_FEAT_DIM,
    MAP_DIM,
    MAX_BULLETS,
    MAX_ENEMIES,
    SELF_DIM,
)


@dataclass(frozen=True)
class UniversalTankConfig:
    """Configuration for UniversalTankNet V1."""

    self_dim: int = SELF_DIM
    context_dim: int = CONTEXT_DIM
    lidar_dim: int = 16
    wall_dim: int = MAP_DIM - 16
    enemy_feat_dim: int = ENEMY_FEAT_DIM
    max_enemies: int = MAX_ENEMIES
    bullet_feat_dim: int = BULLET_FEAT_DIM
    max_bullets: int = MAX_BULLETS
    max_players: int = 9
    d_model: int = 128
    n_heads: int = 4
    gru_hidden_size: int = 256
    gru_num_layers: int = 1
    action_nvec: tuple[int, int, int] = (3, 3, 2)
    use_enemy_self_attn: bool = True

    def __post_init__(self) -> None:
        if self.lidar_dim + self.wall_dim != MAP_DIM:
            raise ValueError(f"Expected lidar_dim + wall_dim == {MAP_DIM}, got {self.lidar_dim + self.wall_dim}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        object.__setattr__(self, "action_nvec", tuple(int(v) for v in self.action_nvec))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action_nvec"] = list(self.action_nvec)
        return data


@dataclass
class ForwardOutput:
    """Structured output returned by UniversalTankNet.forward()."""

    logits: tuple[Tensor, Tensor, Tensor]
    flat_logits: Tensor
    value: Tensor
    hidden_state: Tensor
    actor_latent: Tensor
    ego_summary: Tensor
    aux: dict[str, Tensor] | None = None


def _mlp_block(in_dim: int, hidden_dims: Sequence[int], activation: type[nn.Module] = nn.SiLU) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for dim in hidden_dims:
        layers.append(nn.Linear(cur, dim))
        layers.append(nn.LayerNorm(dim))
        layers.append(activation())
        cur = dim
    return nn.Sequential(*layers)


def _init_linear(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MaskedMultiHeadAttention(nn.Module):
    """Permutation-invariant masked attention that never produces NaN on all-masked keys."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.empty_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.empty_token, mean=0.0, std=0.02)

    def forward(
        self,
        query: Tensor,
        key_value: Tensor,
        key_mask: Tensor,
        *,
        return_weights: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Attend from `query` (..., Q, D) over `key_value` (..., N, D) with `key_mask` (..., N)."""
        n_keys = key_value.shape[-2]
        if n_keys == 0:
            out = self.empty_token.expand(*query.shape[:-2], query.shape[-2], self.d_model).clone()
            weights = query.new_zeros(*query.shape[:-2], query.shape[-2], 0) if return_weights else None
            return out, weights

        lead_shape = query.shape[:-2]
        q_len = query.shape[-2]

        q = self.q_proj(query).view(*lead_shape, q_len, self.n_heads, self.head_dim).transpose(-3, -2)
        k = self.k_proj(key_value).view(*lead_shape, n_keys, self.n_heads, self.head_dim).transpose(-3, -2)
        v = self.v_proj(key_value).view(*lead_shape, n_keys, self.n_heads, self.head_dim).transpose(-3, -2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (..., H, Q, N)

        valid = (key_mask > 0.5).unsqueeze(-2).unsqueeze(-2)  # (..., 1, 1, N)
        has_any = valid.any(dim=-1, keepdim=True)  # (..., 1, 1, 1)
        safe_mask = valid.clone()
        safe_mask[..., 0:1] = safe_mask[..., 0:1] | (~has_any)

        masked_logits = logits.masked_fill(~safe_mask, -1e9)
        raw_weights = torch.softmax(masked_logits, dim=-1)
        weights = raw_weights * valid.to(raw_weights.dtype)

        ctx = torch.matmul(weights, v)  # (..., H, Q, head_dim)
        ctx = ctx.transpose(-3, -2).contiguous().view(*lead_shape, q_len, self.d_model)
        out = self.out_proj(ctx)

        has_any_flat = (key_mask > 0.5).any(dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)
        out = torch.where(has_any_flat, out, self.empty_token.expand_as(out))

        attn_summary = weights.mean(dim=-3) if return_weights else None
        return out, attn_summary


class SelfMapEncoder(nn.Module):
    """Encodes ego self-state, match context, lidar rays, and maze wall topology."""

    def __init__(self, cfg: UniversalTankConfig) -> None:
        super().__init__()
        self.lidar_dim = cfg.lidar_dim
        self.self_ctx_net = _mlp_block(cfg.self_dim + cfg.context_dim, (cfg.d_model, cfg.d_model))
        self.lidar_net = _mlp_block(cfg.lidar_dim, (64,))
        self.wall_net = _mlp_block(cfg.wall_dim, (96,))
        self.map_fuse = _mlp_block(64 + 96, (cfg.d_model,))
        self.ego_fuse = _mlp_block(2 * cfg.d_model, (cfg.d_model,))

    def forward(self, self_obs: Tensor, context_obs: Tensor, map_obs: Tensor) -> Tensor:
        self_ctx = self.self_ctx_net(torch.cat((self_obs, context_obs), dim=-1))
        lidar = self.lidar_net(map_obs[..., : self.lidar_dim])
        walls = self.wall_net(map_obs[..., self.lidar_dim :])
        map_emb = self.map_fuse(torch.cat((lidar, walls), dim=-1))
        return self.ego_fuse(torch.cat((self_ctx, map_emb), dim=-1))


class EntityEncoder(nn.Module):
    """Shared per-entity MLP encoder that zeroes out invalid/masked entity slots."""

    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = _mlp_block(in_dim, (d_model, d_model))

    def forward(self, entities: Tensor, mask: Tensor) -> Tensor:
        valid = (mask > 0.5).unsqueeze(-1).to(entities.dtype)
        clean = entities * valid
        return self.net(clean) * valid


class EnemyRelationBlock(nn.Module):
    """Permutation-equivariant self-attention + FFN over enemy tokens."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MaskedMultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        valid = (mask > 0.5).unsqueeze(-1).to(tokens.dtype)
        normed = self.norm1(tokens) * valid
        attn_out, _ = self.self_attn(normed, normed, mask)
        tokens = (tokens + attn_out) * valid
        tokens = (tokens + self.ffn(self.norm2(tokens))) * valid
        return tokens


class CentralizedCritic(nn.Module):
    """CTDE value head using actor latent, ego summary, and optional multi-agent global state."""

    def __init__(self, cfg: UniversalTankConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.gru_hidden_size = cfg.gru_hidden_size
        self.global_tank_dim = cfg.self_dim + cfg.context_dim

        self.query_proj = _mlp_block(cfg.gru_hidden_size, (cfg.d_model,))
        self.peer_proj = _mlp_block(cfg.gru_hidden_size, (cfg.d_model,))
        self.peer_attn = MaskedMultiHeadAttention(cfg.d_model, cfg.n_heads)

        self.global_tank_proj = _mlp_block(self.global_tank_dim, (cfg.d_model,))
        self.global_tank_attn = MaskedMultiHeadAttention(cfg.d_model, cfg.n_heads)

        value_in_dim = cfg.gru_hidden_size + 5 * cfg.d_model
        self.value_mlp = _mlp_block(value_in_dim, (256, 128))
        self.value_head = nn.Linear(128, 1)
        _init_linear(self.value_head, gain=1.0)

    def forward(
        self,
        actor_latent: Tensor,
        ego_summary: Tensor,
        critic_state: Mapping[str, Tensor] | None = None,
        *,
        return_weights: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        query = self.query_proj(actor_latent).unsqueeze(-2)  # (..., 1, d_model)
        lead_shape = actor_latent.shape[:-1]
        device, dtype = actor_latent.device, actor_latent.dtype
        aux: dict[str, Tensor] | None = {} if return_weights else None

        peer_latents = critic_state.get("peer_latents") if critic_state is not None else None
        peer_mask = critic_state.get("peer_mask") if critic_state is not None else None
        if peer_latents is not None and peer_mask is not None:
            p_mask = peer_mask.to(device=device, dtype=dtype)
            p_valid = (p_mask > 0.5).unsqueeze(-1).to(dtype)
            p_emb = self.peer_proj(peer_latents.to(device=device, dtype=dtype) * p_valid) * p_valid
            peer_ctx, peer_w = self.peer_attn(query, p_emb, p_mask, return_weights=return_weights)
            peer_ctx = peer_ctx.squeeze(-2)
            if aux is not None and peer_w is not None:
                aux["peer_attn"] = peer_w.squeeze(-2)
        else:
            peer_ctx = self.peer_attn.empty_token.squeeze(-2).expand(*lead_shape, self.d_model)

        global_tanks = critic_state.get("global_tanks") if critic_state is not None else None
        global_tank_mask = critic_state.get("global_tank_mask") if critic_state is not None else None
        if global_tanks is not None and global_tank_mask is not None:
            g_mask = global_tank_mask.to(device=device, dtype=dtype)
            g_valid = (g_mask > 0.5).unsqueeze(-1).to(dtype)
            g_emb = self.global_tank_proj(global_tanks.to(device=device, dtype=dtype) * g_valid) * g_valid
            global_ctx, g_w = self.global_tank_attn(query, g_emb, g_mask, return_weights=return_weights)
            global_ctx = global_ctx.squeeze(-2)
            if aux is not None and g_w is not None:
                aux["global_tank_attn"] = g_w.squeeze(-2)
        else:
            global_ctx = self.global_tank_attn.empty_token.squeeze(-2).expand(*lead_shape, self.d_model)

        feats = torch.cat((actor_latent, ego_summary, peer_ctx, global_ctx), dim=-1)
        value = self.value_head(self.value_mlp(feats)).squeeze(-1)
        return value, aux


class UniversalTankNet(nn.Module):
    """Unified Attention + GRU Actor-Critic network for 1v1 and 4/6/9-player Tank Trouble 2."""

    def __init__(self, config: UniversalTankConfig | None = None) -> None:
        super().__init__()
        self.config = config or UniversalTankConfig()
        cfg = self.config

        self.self_map_encoder = SelfMapEncoder(cfg)

        self.enemy_encoder = EntityEncoder(cfg.enemy_feat_dim, cfg.d_model)
        self.enemy_rel = EnemyRelationBlock(cfg.d_model, cfg.n_heads) if cfg.use_enemy_self_attn else None
        self.enemy_q_norm = nn.LayerNorm(cfg.d_model)
        self.enemy_kv_norm = nn.LayerNorm(cfg.d_model)
        self.enemy_cross_attn = MaskedMultiHeadAttention(cfg.d_model, cfg.n_heads)

        self.bullet_encoder = EntityEncoder(cfg.bullet_feat_dim, cfg.d_model)
        self.bullet_q_norm = nn.LayerNorm(cfg.d_model)
        self.bullet_kv_norm = nn.LayerNorm(cfg.d_model)
        self.bullet_cross_attn = MaskedMultiHeadAttention(cfg.d_model, cfg.n_heads)

        self.gru_in_proj = _mlp_block(3 * cfg.d_model, (cfg.gru_hidden_size,))
        self.gru = nn.GRU(
            input_size=cfg.gru_hidden_size,
            hidden_size=cfg.gru_hidden_size,
            num_layers=cfg.gru_num_layers,
            batch_first=False,
        )

        self.actor_mlp = _mlp_block(cfg.gru_hidden_size, (cfg.d_model,))
        self.actor_head = nn.Linear(cfg.d_model, sum(cfg.action_nvec))
        _init_linear(self.actor_head, gain=0.01)

        self.critic = CentralizedCritic(cfg)

    def init_hidden(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        param = next(self.parameters())
        return torch.zeros(
            self.config.gru_num_layers,
            batch_size,
            self.config.gru_hidden_size,
            device=param.device if device is None else device,
            dtype=param.dtype if dtype is None else dtype,
        )

    def _prepare_obs(self, obs: Mapping[str, Any]) -> tuple[dict[str, Tensor], tuple[int, ...]]:
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        self_t = torch.as_tensor(obs["self"], device=device, dtype=dtype)
        rank = self_t.ndim
        if rank == 1:
            lead_shape: tuple[int, ...] = ()
        elif rank == 2:
            lead_shape = (self_t.shape[0],)
        elif rank == 3:
            lead_shape = (self_t.shape[0], self_t.shape[1])
        else:
            raise ValueError(f"Expected obs['self'] rank in {{1, 2, 3}}, got shape {tuple(self_t.shape)}")

        prepared = {
            "self": self_t,
            "context": torch.as_tensor(obs["context"], device=device, dtype=dtype),
            "map": torch.as_tensor(obs["map"], device=device, dtype=dtype),
            "enemies": torch.as_tensor(obs["enemies"], device=device, dtype=dtype),
            "enemy_mask": torch.as_tensor(obs["enemy_mask"], device=device, dtype=dtype),
            "bullets": torch.as_tensor(obs["bullets"], device=device, dtype=dtype),
            "bullet_mask": torch.as_tensor(obs["bullet_mask"], device=device, dtype=dtype),
        }
        return prepared, lead_shape

    def encode_spatial(
        self,
        obs: Mapping[str, Any],
        *,
        return_attn: bool = False,
    ) -> tuple[Tensor, tuple[int, ...], dict[str, Tensor] | None]:
        prepared, lead_shape = self._prepare_obs(obs)
        if lead_shape == ():
            prepared = {k: v.unsqueeze(0) for k, v in prepared.items()}

        ego_embed = self.self_map_encoder(prepared["self"], prepared["context"], prepared["map"])

        enemy_tokens = self.enemy_encoder(prepared["enemies"], prepared["enemy_mask"])
        if self.enemy_rel is not None:
            enemy_tokens = self.enemy_rel(enemy_tokens, prepared["enemy_mask"])
        enemy_valid = (prepared["enemy_mask"] > 0.5).unsqueeze(-1).to(enemy_tokens.dtype)
        enemy_out, enemy_w = self.enemy_cross_attn(
            self.enemy_q_norm(ego_embed).unsqueeze(-2),
            self.enemy_kv_norm(enemy_tokens) * enemy_valid,
            prepared["enemy_mask"],
            return_weights=return_attn,
        )
        enemy_ctx = ego_embed + enemy_out.squeeze(-2)

        bullet_tokens = self.bullet_encoder(prepared["bullets"], prepared["bullet_mask"])
        bullet_valid = (prepared["bullet_mask"] > 0.5).unsqueeze(-1).to(bullet_tokens.dtype)
        bullet_out, bullet_w = self.bullet_cross_attn(
            self.bullet_q_norm(ego_embed).unsqueeze(-2),
            self.bullet_kv_norm(bullet_tokens) * bullet_valid,
            prepared["bullet_mask"],
            return_weights=return_attn,
        )
        bullet_ctx = ego_embed + bullet_out.squeeze(-2)

        ego_summary = torch.cat((ego_embed, enemy_ctx, bullet_ctx), dim=-1)
        aux: dict[str, Tensor] | None = None
        if return_attn:
            aux = {}
            if enemy_w is not None:
                aux["enemy_attn"] = enemy_w.squeeze(-2).squeeze(0) if lead_shape == () else enemy_w.squeeze(-2)
            if bullet_w is not None:
                aux["bullet_attn"] = bullet_w.squeeze(-2).squeeze(0) if lead_shape == () else bullet_w.squeeze(-2)
        return ego_summary, lead_shape, aux

    def _run_gru(
        self,
        ego_summary: Tensor,
        lead_shape: tuple[int, ...],
        hidden_state: Tensor | None,
        episode_starts: Tensor | np.ndarray | Sequence[Any] | None,
    ) -> tuple[Tensor, Tensor]:
        gru_in = self.gru_in_proj(ego_summary)
        if lead_shape == () or len(lead_shape) == 1:
            seq_x = gru_in.unsqueeze(0)  # (1, B, H)
            batch_size = 1 if lead_shape == () else lead_shape[0]
        else:
            seq_x = gru_in  # (T, B, H)
            batch_size = lead_shape[1]

        t_steps = seq_x.shape[0]
        if hidden_state is None:
            h = self.init_hidden(batch_size, device=seq_x.device, dtype=seq_x.dtype)
        else:
            h = hidden_state.to(device=seq_x.device, dtype=seq_x.dtype)
            if h.ndim == 2:
                h = h.unsqueeze(1)

        if episode_starts is None:
            resets = None
        else:
            resets = torch.as_tensor(episode_starts, device=seq_x.device, dtype=seq_x.dtype)
            if resets.ndim == 0:
                resets = resets.view(1, 1)
            elif resets.ndim == 1:
                if lead_shape == () or len(lead_shape) == 1:
                    resets = resets.unsqueeze(0)  # (1, B)
                else:
                    resets = resets.unsqueeze(1).expand(t_steps, batch_size)
            elif resets.shape != (t_steps, batch_size):
                raise ValueError(
                    f"Expected episode_starts shape {(t_steps, batch_size)}, got {tuple(resets.shape)}"
                )

        if resets is None or not bool((resets > 0.5).any().item()):
            seq_out, next_h = self.gru(seq_x, h)
        else:
            reset_rows = (resets > 0.5).any(dim=1).nonzero(as_tuple=False).flatten().tolist()
            chunks: list[Tensor] = []
            cursor = 0
            for t_idx in reset_rows:
                if t_idx > cursor:
                    chunk_out, h = self.gru(seq_x[cursor:t_idx], h)
                    chunks.append(chunk_out)
                keep = (1.0 - (resets[t_idx] > 0.5).to(h.dtype)).view(1, batch_size, 1)
                h = h * keep
                cursor = t_idx
            if cursor < t_steps:
                chunk_out, h = self.gru(seq_x[cursor:t_steps], h)
                chunks.append(chunk_out)
            seq_out = torch.cat(chunks, dim=0)
            next_h = h

        if lead_shape == () or len(lead_shape) == 1:
            latent = seq_out.squeeze(0)
        else:
            latent = seq_out
        return latent, next_h

    def forward(
        self,
        obs: Mapping[str, Any],
        hidden_state: Tensor | None = None,
        episode_starts: Tensor | np.ndarray | Sequence[Any] | None = None,
        critic_state: Mapping[str, Tensor] | None = None,
        *,
        return_attn: bool = False,
    ) -> ForwardOutput:
        ego_summary, lead_shape, aux = self.encode_spatial(obs, return_attn=return_attn)
        actor_latent, next_hidden = self._run_gru(ego_summary, lead_shape, hidden_state, episode_starts)

        flat_logits = self.actor_head(self.actor_mlp(actor_latent))
        logits = tuple(torch.split(flat_logits, self.config.action_nvec, dim=-1))

        value, critic_aux = self.critic(
            actor_latent,
            ego_summary,
            critic_state=critic_state,
            return_weights=return_attn,
        )

        if lead_shape == ():
            ego_summary_out = ego_summary.squeeze(0)
            actor_latent_out = actor_latent.squeeze(0)
            flat_logits_out = flat_logits.squeeze(0)
            logits_out = (logits[0].squeeze(0), logits[1].squeeze(0), logits[2].squeeze(0))
            value_out = value.squeeze(0)
        else:
            ego_summary_out = ego_summary
            actor_latent_out = actor_latent
            flat_logits_out = flat_logits
            logits_out = (logits[0], logits[1], logits[2])
            value_out = value

        if critic_aux is not None:
            aux = {} if aux is None else aux
            for key, val in critic_aux.items():
                aux[key] = val.squeeze(0) if lead_shape == () else val

        return ForwardOutput(
            logits=logits_out,
            flat_logits=flat_logits_out,
            value=value_out,
            hidden_state=next_hidden,
            actor_latent=actor_latent_out,
            ego_summary=ego_summary_out,
            aux=aux,
        )

    def act(
        self,
        obs: Mapping[str, Any],
        hidden_state: Tensor | None = None,
        episode_starts: Tensor | np.ndarray | Sequence[Any] | None = None,
        deterministic: bool = False,
        critic_state: Mapping[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        out = self.forward(obs, hidden_state=hidden_state, episode_starts=episode_starts, critic_state=critic_state)
        acts: list[Tensor] = []
        log_prob = out.value.new_zeros(out.value.shape)
        entropy = out.value.new_zeros(out.value.shape)
        for head_logits in out.logits:
            lp = F.log_softmax(head_logits, dim=-1)
            probs = lp.exp()
            if deterministic:
                act = head_logits.argmax(dim=-1)
            else:
                act = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(probs.shape[:-1])
            acts.append(act)
            log_prob = log_prob + lp.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            entropy = entropy - (probs * lp).sum(dim=-1)
        actions = torch.stack(acts, dim=-1)
        return actions, log_prob, entropy, out.value, out.hidden_state

    def evaluate_actions(
        self,
        obs: Mapping[str, Any],
        actions: Tensor | np.ndarray,
        hidden_state: Tensor | None = None,
        episode_starts: Tensor | np.ndarray | Sequence[Any] | None = None,
        critic_state: Mapping[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        out = self.forward(obs, hidden_state=hidden_state, episode_starts=episode_starts, critic_state=critic_state)
        act_t = torch.as_tensor(actions, device=out.flat_logits.device, dtype=torch.long)
        log_prob = out.value.new_zeros(out.value.shape)
        entropy = out.value.new_zeros(out.value.shape)
        for idx, head_logits in enumerate(out.logits):
            lp = F.log_softmax(head_logits, dim=-1)
            probs = lp.exp()
            act = act_t[..., idx]
            log_prob = log_prob + lp.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            entropy = entropy - (probs * lp).sum(dim=-1)
        return log_prob, entropy, out.value, out.hidden_state

    def evaluate_centralized_values(
        self,
        actor_latents: Tensor,
        ego_summaries: Tensor,
        seat_mask: Tensor,
        global_tanks: Tensor | None = None,
        global_tank_mask: Tensor | None = None,
    ) -> Tensor:
        """Vectorized CTDE critic evaluation across K seats with leave-self-out peer attention."""
        if actor_latents.ndim < 2:
            raise ValueError(f"Expected actor_latents with at least (K, H), got {tuple(actor_latents.shape)}")
        lead_shape = actor_latents.shape[:-2]
        k_seats = actor_latents.shape[-2]
        device, dtype = actor_latents.device, actor_latents.dtype

        batch_flat = int(np.prod(lead_shape)) if lead_shape else 1
        a_flat = actor_latents.reshape(batch_flat, k_seats, -1)
        e_flat = ego_summaries.reshape(batch_flat, k_seats, -1)
        m_flat = seat_mask.reshape(batch_flat, k_seats).to(device=device, dtype=dtype)

        eye_off_diag = 1.0 - torch.eye(k_seats, device=device, dtype=dtype).unsqueeze(0)  # (1, K, K)
        peer_latents = a_flat.unsqueeze(1).expand(batch_flat, k_seats, k_seats, -1)
        peer_mask = m_flat.unsqueeze(1) * eye_off_diag  # (batch_flat, K, K)

        critic_state: dict[str, Tensor] = {
            "peer_latents": peer_latents,
            "peer_mask": peer_mask,
        }
        if global_tanks is not None and global_tank_mask is not None:
            g_tanks = global_tanks.reshape(batch_flat, global_tanks.shape[-2], -1).unsqueeze(1).expand(
                batch_flat, k_seats, global_tanks.shape[-2], -1
            )
            g_mask = global_tank_mask.reshape(batch_flat, global_tank_mask.shape[-1]).unsqueeze(1).expand(
                batch_flat, k_seats, global_tank_mask.shape[-1]
            )
            critic_state["global_tanks"] = g_tanks
            critic_state["global_tank_mask"] = g_mask

        values, _ = self.critic(a_flat, e_flat, critic_state=critic_state)
        return values.reshape(*lead_shape, k_seats)


class RecurrentStateManager:
    """Maintains independent GRU hidden states indexed by (env_id, seat_id)."""

    def __init__(
        self,
        num_envs: int,
        max_seats: int = 9,
        gru_hidden_size: int = 256,
        gru_num_layers: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_envs = int(num_envs)
        self.max_seats = int(max_seats)
        self.gru_hidden_size = int(gru_hidden_size)
        self.gru_num_layers = int(gru_num_layers)
        self.device = torch.device(device)
        self.dtype = dtype
        self.states = torch.zeros(
            self.gru_num_layers,
            self.num_envs,
            self.max_seats,
            self.gru_hidden_size,
            device=self.device,
            dtype=self.dtype,
        )

    def get(self, env_ids: Sequence[int] | Tensor, seat_ids: Sequence[int] | Tensor) -> Tensor:
        env_idx = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        seat_idx = torch.as_tensor(seat_ids, device=self.device, dtype=torch.long)
        return self.states[:, env_idx, seat_idx, :].clone()

    def get_seat_batch(self, seat_id: int = 0) -> Tensor:
        """Zero-allocation slice view clone for vectorized single-seat rollouts across all envs."""
        return self.states[:, :, int(seat_id), :].clone()

    def set_seat_batch(self, hidden: Tensor, seat_id: int = 0) -> None:
        """Write vectorized hidden state across all envs for a single seat without H2D index copies."""
        self.states[:, :, int(seat_id), :] = hidden.detach().to(device=self.device, dtype=self.dtype)

    def set(
        self,
        env_ids: Sequence[int] | Tensor,
        seat_ids: Sequence[int] | Tensor,
        hidden: Tensor,
    ) -> None:
        env_idx = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        seat_idx = torch.as_tensor(seat_ids, device=self.device, dtype=torch.long)
        self.states[:, env_idx, seat_idx, :] = hidden.detach().to(device=self.device, dtype=self.dtype)

    def reset_slot(self, env_id: int, seat_id: int) -> None:
        self.states[:, int(env_id), int(seat_id), :].zero_()

    def reset_env(self, env_id: int) -> None:
        self.states[:, int(env_id), :, :].zero_()

    def reset_envs(self, done_mask: Sequence[bool] | np.ndarray | Tensor) -> None:
        mask = torch.as_tensor(done_mask, device=self.device, dtype=torch.bool)
        if mask.shape != (self.num_envs,):
            raise ValueError(f"Expected done_mask shape ({self.num_envs},), got {tuple(mask.shape)}")
        if bool(mask.any().item()):
            self.states[:, mask, :, :] = 0.0

    def reset_all(self) -> None:
        self.states.zero_()


def pack_global_state(
    seat_obs_map: Mapping[int, Mapping[str, Any]],
    max_players: int = 9,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Pack per-seat `self + context` observations into `(max_players, 24)` global state."""
    target_device = torch.device("cpu") if device is None else torch.device(device)
    tanks = torch.zeros(max_players, SELF_DIM + CONTEXT_DIM, device=target_device, dtype=dtype)
    mask = torch.zeros(max_players, device=target_device, dtype=dtype)
    for seat, obs in seat_obs_map.items():
        idx = int(seat)
        if not 0 <= idx < max_players:
            raise ValueError(f"Seat index {idx} out of range [0, {max_players})")
        s_t = torch.as_tensor(obs["self"], device=target_device, dtype=dtype)
        c_t = torch.as_tensor(obs["context"], device=target_device, dtype=dtype)
        tanks[idx] = torch.cat((s_t, c_t), dim=-1)
        mask[idx] = 1.0
    return {"global_tanks": tanks, "global_tank_mask": mask}


def count_parameters_by_module(model: UniversalTankNet) -> dict[str, int]:
    """Return trainable parameter counts broken down by top-level UniversalTankNet module."""
    buckets = {
        "self_map_encoder": model.self_map_encoder,
        "enemy_branch": nn.ModuleList(
            [m for m in (model.enemy_encoder, model.enemy_rel, model.enemy_q_norm, model.enemy_kv_norm, model.enemy_cross_attn) if m is not None]
        ),
        "bullet_branch": nn.ModuleList(
            [model.bullet_encoder, model.bullet_q_norm, model.bullet_kv_norm, model.bullet_cross_attn]
        ),
        "gru_backbone": nn.ModuleList([model.gru_in_proj, model.gru]),
        "actor_head": nn.ModuleList([model.actor_mlp, model.actor_head]),
        "centralized_critic": model.critic,
    }
    counts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in buckets.items()}
    counts["total"] = sum(p.numel() for p in model.parameters())
    return counts
