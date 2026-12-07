"""DINO-WM: VideoTransformer world model for the pendulum safety filter.

Adapted from CMU-IntentLab/latent-safety (dino branch, Nakamura et al.).
Key architectural insight: mean pooling happens AFTER the transformer, not before.
The transformer processes full 256-token patch grids across a 3-frame history with
a causal mask, learning dynamics-aware features. Only then are tokens mean-pooled
for downstream tasks (margin, actor, critic).

Architecture (pendulum-specific):
  Input:  3 frames x 256 DINO patches x 384-d + 16-d action embedding = 400-d per token
  Transformer: 4 layers, 6 heads, 1536 FFN, causal mask (block-lower-triangular)
  token_head:   400 -> 384 (predict next-frame DINO tokens)
  failure_head: 400 -> 1   (mean-pooled over patches -> safety margin)
  Observation:  mean-pool last frame's 256 output tokens -> 400-d vector

Optional additions (2026-12-06), both read back from a checkpoint by load_wm():
  action_encoder="mlp": (a + A_MAX) / (2 A_MAX) in [0, 1] (paper: min-max) -> Linear(1,128) -> ReLU -> Linear(128, ac) -> LayerNorm. The original "linear"
      encoder (Linear(1,16) + LayerNorm on the raw torque) loses the magnitude: LayerNorm of w*a + b saturates,
      so |a| >= ~3 all embed alike. The paper's encoder (7-d input) puts LayerNorm after the first layer too;
      with a 1-d input that is the same defect, so here it only comes last.
  state_dim > 0: proprioception, like the paper's 8-d robot state. The pendulum's (theta) or (theta, omega), as an
      IMU measures them, is embedded and concatenated to every token; state_head predicts the next state
      (as a residual, mean-pooled over patches). Torque changes omega by ~0.07 rad/s per frame at 30 Hz, but
      theta by only ~0.001 rad, far below what an 84x84 image shows, so without this channel the model can
      hardly learn what the action does.
"""
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F
import numpy as np

DINO_DIM = 384
NUM_PATCHES = 256
HISTORY_FRAMES = 3
A_MAX = 10.0
STATE_SCALE = (0.4, 2.5)        # proprio normalisation: theta / FAIL_ANGLE, omega / typical max speed


def proprio(theta, omega, state_dim):
    """Proprio state array (..., state_dim) from theta and omega arrays: 1 -> (theta), 2 -> (theta, omega)."""
    cols = [theta, omega][:state_dim]
    return np.stack([np.asarray(c, dtype=np.float32) for c in cols], -1)


# ---------------------------------------------------------------------------
# Transformer building blocks (following the paper's dino_models.py)
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1, 1, dim))
        self.b = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        var = torch.var(x, dim=-1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=-1, keepdim=True)
        return (x - mean) / (var + self.eps).sqrt() * self.g + self.b


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads=6, dim_head=64, dropout=0.0,
                 num_frames=HISTORY_FRAMES, patches_per_frame=NUM_PATCHES):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(dropout)
        mask = self._create_causal_mask(num_frames, patches_per_frame)
        self.register_buffer("mask", mask)

    @staticmethod
    def _create_causal_mask(num_frames, patches_per_frame):
        total = num_frames * patches_per_frame
        mask = torch.zeros(total, total)
        for i in range(num_frames):
            s, e = i * patches_per_frame, (i + 1) * patches_per_frame
            mask[s:e, s:e] = 1          # attend within own frame
            if i > 0:
                mask[s:e, :s] = 1       # attend to all previous frames
        return mask

    def forward(self, x):
        B, N, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(B, N, self.heads, -1).transpose(1, 2) for t in qkv]
        # Fused kernel; identical math to softmax(q k^T * scale, masked) @ v with dropout on the weights.
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self.mask[:N, :N].bool(),
            dropout_p=self.dropout.p if self.training else 0.0, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, N, -1)
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0,
                 num_frames=HISTORY_FRAMES):
        super().__init__()
        self.attn = MultiHeadAttention(dim, heads, dim_head, dropout, num_frames)
        self.ff = FeedForward(dim, mlp_dim, dropout)
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# PendulumVideoTransformer
# ---------------------------------------------------------------------------

class PendulumVideoTransformer(nn.Module):
    """Token-level world model for the inverted pendulum.

    Single camera, 1-d action, no privileged robot state.
    Per-token dim = DINO_DIM + action_embed_dim.
    """

    def __init__(self, action_embed_dim=16, depth=4, heads=6, dim_head=64,
                 mlp_dim=1536, dropout=0.1, margin_bound=2.0,
                 num_frames=HISTORY_FRAMES, action_encoder="linear",
                 state_dim=0, state_embed_dim=16):
        super().__init__()
        self.num_frames = num_frames
        self.margin_bound = margin_bound
        self.action_encoder_type = action_encoder
        self.grad_checkpoint = False     # recompute block activations in backward (multi-step training)
        self.state_dim = state_dim
        total_dim = DINO_DIM + action_embed_dim + (state_embed_dim if state_dim else 0)
        self.total_dim = total_dim

        if action_encoder == "linear":
            self.action_encoder = nn.Sequential(
                nn.Linear(1, action_embed_dim),
                nn.LayerNorm(action_embed_dim),
            )
        elif action_encoder == "mlp":
            self.action_encoder = nn.Sequential(
                nn.Linear(1, 128),
                nn.ReLU(),
                nn.Linear(128, action_embed_dim),
                nn.LayerNorm(action_embed_dim),
            )
        else:
            raise ValueError(action_encoder)

        if state_dim:
            self.register_buffer("state_scale", torch.tensor(STATE_SCALE[:state_dim]), persistent=False)
            self.state_encoder = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.ReLU(),
                nn.Linear(128, state_embed_dim),
            )
            self.state_head = nn.Sequential(
                LayerNorm(total_dim),
                nn.Linear(total_dim, total_dim),
                nn.ReLU(),
                nn.Linear(total_dim, state_dim),
            )

        self.pos_embedding = nn.Parameter(torch.randn(1, NUM_PATCHES, total_dim) * 0.02)
        self.temp_embedding = nn.Parameter(torch.randn(1, num_frames, total_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

        self.transformer = nn.ModuleList([
            TransformerBlock(total_dim, heads, dim_head, mlp_dim, dropout, num_frames)
            for _ in range(depth)
        ])

        self.token_head = nn.Sequential(
            LayerNorm(total_dim),
            nn.Linear(total_dim, total_dim),
            nn.ReLU(),
            nn.Linear(total_dim, DINO_DIM),
        )

        self.failure_head = nn.Sequential(
            LayerNorm(total_dim),
            nn.Linear(total_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward_features(self, tokens_hist, actions, states=None):
        """Run the transformer on a token history.

        Args:
            tokens_hist: (B, F, 256, 384) DINO patch tokens for F history frames
            actions:     (B, F) actions applied at each frame
            states:      (B, F, state_dim) proprio state at each frame (raw units); required iff state_dim > 0

        Returns:
            (B, F, 256, total_dim) transformer output features
        """
        B, F, P, D = tokens_hist.shape

        a_in = (actions + A_MAX) / (2 * A_MAX) if self.action_encoder_type == "mlp" else actions   # mlp: [0, 1], as the paper
        ac_emb = self.action_encoder(a_in.unsqueeze(-1))   # (B, F, action_embed_dim)
        parts = [tokens_hist, ac_emb.unsqueeze(2).expand(-1, -1, P, -1)]
        if self.state_dim:
            assert states is not None, "this world model needs proprio states"
            st_emb = self.state_encoder(states.float() / self.state_scale)
            parts.append(st_emb.unsqueeze(2).expand(-1, -1, P, -1))

        x = torch.cat(parts, dim=-1)                         # (B, F, 256, total_dim)
        x = x + self.pos_embedding                            # spatial
        x = x + self.temp_embedding[:, :F].unsqueeze(2)       # temporal

        x = x.reshape(B, F * P, self.total_dim)               # (B, F*256, total_dim)
        x = self.dropout(x)

        for block in self.transformer:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = x.reshape(B, F, P, self.total_dim)                # (B, F, 256, total_dim)
        return x

    def predict_next_tokens(self, features):
        """Predict next-frame DINO tokens from last-frame output features.

        Args:
            features: (B, F, 256, total_dim) from forward_features

        Returns:
            (B, 256, 384) predicted DINO tokens for the next frame
        """
        last_frame = features[:, -1]                           # (B, 256, total_dim)
        return self.token_head(last_frame)                     # (B, 256, 384)

    def predict_next_state(self, features, states):
        """Next proprio state (B, state_dim), raw units: current state + mean-pooled residual from state_head."""
        delta = self.state_head(features[:, -1]).mean(dim=1)          # (B, state_dim), normalised units
        return states[:, -1] + delta.float() * self.state_scale

    def failure_pred(self, features):
        """Safety margin from last-frame features, mean-pooled over patches.

        Args:
            features: (B, F, 256, total_dim) from forward_features

        Returns:
            (B,) safety margin, bounded by margin_bound * tanh
        """
        last_frame = features[:, -1]                           # (B, 256, total_dim)
        per_patch = self.failure_head(last_frame)              # (B, 256, 1)
        raw = per_patch.mean(dim=1).squeeze(-1)                # (B,)
        return self.margin_bound * torch.tanh(raw / self.margin_bound)

    def observation(self, features):
        """Mean-pooled last-frame transformer output — the RL observation.

        Args:
            features: (B, F, 256, total_dim) from forward_features

        Returns:
            (B, total_dim) observation vector
        """
        return features[:, -1].mean(dim=1)                     # (B, total_dim)

    def forward(self, tokens_hist, actions, states=None):
        """Full forward: predict next tokens + failure margin.

        Returns:
            pred_tokens: (B, 256, 384)
            margin:      (B,)
            obs:         (B, total_dim)
        """
        features = self.forward_features(tokens_hist, actions, states)
        pred_tokens = self.predict_next_tokens(features)
        margin = self.failure_pred(features)
        obs = self.observation(features)
        return pred_tokens, margin, obs


# ---------------------------------------------------------------------------
# Action/frame convention (shared by margin, value, imagination and the filter)
# ---------------------------------------------------------------------------
# The world model is trained with slot i of the action window = the action applied AT frame i, so
# tokens of frames k-2..k with actions (a_{k-2}, a_{k-1}, a_k) predict frame k+1.
# The RL state at frame k must not contain a_k (that is the action being chosen), so it is the
# observation of frames k-2..k with the past actions (a_{k-2}, a_{k-1}) and a fixed 0 in the newest slot.
# Q(state_k, a) then means "apply a at frame k".

def state_obs(model, tokens_hist, prev_actions, states=None):
    """RL state at the newest frame. tokens_hist (B, 3, 256, 384); prev_actions (B, 2);
    states (B, 3, state_dim) or None -> (B, total_dim)."""
    acts = torch.cat([prev_actions, prev_actions.new_zeros(len(prev_actions), 1)], dim=1)
    return model.observation(model.forward_features(tokens_hist, acts, states))


def predict_next(model, tokens_hist, prev_actions, action, states=None):
    """Apply `action` (B,) at the newest frame. -> (next tokens (B, 256, 384), next state (B, state_dim) or None)."""
    acts = torch.cat([prev_actions, action.reshape(-1, 1)], dim=1)
    feats = model.forward_features(tokens_hist, acts, states)
    nxt_state = model.predict_next_state(feats, states) if model.state_dim else None
    return model.predict_next_tokens(feats), nxt_state


def load_wm(path, device="cpu"):
    """Load a PendulumVideoTransformer checkpoint, reading its architecture from the weights."""
    sd = torch.load(path, weights_only=True, map_location="cpu")
    mlp_enc = "action_encoder.2.weight" in sd
    ac_dim = sd["action_encoder.3.weight" if mlp_enc else "action_encoder.1.weight"].shape[0]
    state_dim = sd["state_encoder.0.weight"].shape[1] if "state_encoder.0.weight" in sd else 0
    state_embed = sd["state_encoder.2.weight"].shape[0] if state_dim else 16
    depth = len({k.split(".")[1] for k in sd if k.startswith("transformer.")})
    qkv = sd["transformer.0.attn.to_qkv.weight"].shape[0]
    model = PendulumVideoTransformer(
        action_embed_dim=ac_dim, depth=depth, heads=qkv // (3 * 64), dim_head=64,
        mlp_dim=sd["transformer.0.ff.net.0.weight"].shape[0], num_frames=sd["temp_embedding"].shape[1],
        action_encoder="mlp" if mlp_enc else "linear", state_dim=state_dim, state_embed_dim=state_embed)
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def episode_states(model, ep_tokens, ep_actions, device, batch_size=32, ep_proprio=None):
    """RL states for frames k = 2 .. len-1 of one recorded episode.

    ep_tokens (T+1, 256, 384) array, ep_actions (T,) array (ep_actions[k] applied at frame k),
    ep_proprio (T+1, state_dim) array (needed iff model.state_dim > 0).
    Returns (T-1, total_dim) on CPU; row j is the state at frame j + HISTORY_FRAMES - 1.
    """
    W = HISTORY_FRAMES
    out = []
    for k0 in range(W - 1, len(ep_tokens), batch_size):
        ks = range(k0, min(k0 + batch_size, len(ep_tokens)))
        tok = torch.from_numpy(np.stack([ep_tokens[k - W + 1:k + 1] for k in ks])).to(device, torch.float32)
        prev = torch.from_numpy(np.stack([ep_actions[k - W + 1:k] for k in ks])).to(device, torch.float32)
        st = (torch.from_numpy(np.stack([ep_proprio[k - W + 1:k + 1] for k in ks])).to(device, torch.float32)
              if model.state_dim else None)
        out.append(state_obs(model, tok, prev, st).cpu())
    return torch.cat(out)


# ---------------------------------------------------------------------------
# DINOWMEnv — imagination environment for RL value training
# ---------------------------------------------------------------------------

class DINOWMRollouts:
    """Imagination rollouts using a frozen PendulumVideoTransformer.

    self.w is the current RL state (n_envs, 1, obs_dim), built with state_obs (see the convention
    above). step(a) applies a at the newest frame and returns ((w, a, l, w2), fail_rate), where
    l = margin(w) and w2 is the state at the predicted next frame.

    Args:
        model:         frozen PendulumVideoTransformer
        margin_fn:     callable(obs) -> (n_envs,) safety margin
        start_tokens:  (N_pool, HISTORY_FRAMES, 256, 384) real frames k-2..k
        start_actions: (N_pool, HISTORY_FRAMES - 1) real actions a_{k-2}, a_{k-1}
        start_states:  (N_pool, HISTORY_FRAMES, state_dim) real proprio of frames k-2..k, or None
        n_envs:        number of parallel imagination environments
        horizon:       steps before auto-reset
        device:        torch device
        amp:           run the frozen transformer under bf16 autocast (CUDA only); outputs are cast back to fp32
    """

    def __init__(self, model, margin_fn, start_tokens, start_actions,
                 n_envs, horizon, device, amp=False, start_states=None):
        self.model = model
        self.amp = bool(amp) and torch.device(device).type == "cuda"
        self.margin_fn = margin_fn
        self.start_tokens = start_tokens
        self.start_actions = start_actions
        self.start_states = start_states
        self.n_envs = n_envs
        self.horizon = horizon
        self.device = device

        self.token_hist = torch.zeros(
            n_envs, HISTORY_FRAMES, NUM_PATCHES, DINO_DIM, device=device)
        self.prev_actions = torch.zeros(n_envs, HISTORY_FRAMES - 1, device=device)
        self.state_hist = (torch.zeros(n_envs, HISTORY_FRAMES, model.state_dim, device=device)
                           if model.state_dim else None)
        self.t = torch.zeros(n_envs, dtype=torch.long, device=device)

        self._reset_envs(torch.ones(n_envs, dtype=torch.bool, device=device))
        self.w = self._compute_obs().unsqueeze(1)  # (n_envs, 1, obs_dim)

    def _reset_envs(self, mask):
        n = mask.sum().item()
        if n == 0:
            return
        idx = torch.randint(len(self.start_tokens), (n,))
        self.token_hist[mask] = self.start_tokens[idx].to(self.device, self.token_hist.dtype)  # cache is fp16
        self.prev_actions[mask] = self.start_actions[idx].to(self.device, self.prev_actions.dtype)
        if self.state_hist is not None:
            self.state_hist[mask] = self.start_states[idx].to(self.device, self.state_hist.dtype)
        self.t[mask] = 0

    @torch.no_grad()
    def _compute_obs(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return state_obs(self.model, self.token_hist, self.prev_actions, self.state_hist).float()

    @torch.no_grad()
    def step(self, actions):
        """Step all envs. actions (n_envs, 1). Returns ((w, a, l, w2), fail_rate)."""
        l = self.margin_fn(self.w[:, -1])
        a = actions.reshape(-1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            pred_tokens, pred_state = predict_next(self.model, self.token_hist, self.prev_actions, a, self.state_hist)
            pred_tokens = pred_tokens.float()
        if self.state_hist is not None:
            self.state_hist = torch.cat([self.state_hist[:, 1:], pred_state.float().unsqueeze(1)], dim=1)
        self.token_hist = torch.cat([self.token_hist[:, 1:], pred_tokens.unsqueeze(1)], dim=1)
        self.prev_actions = torch.cat([self.prev_actions[:, 1:], a.unsqueeze(1)], dim=1)

        w2 = self._compute_obs().unsqueeze(1)
        transition = (self.w.clone(), actions, l, w2)

        self.t += 1
        reset = (l < 0) | (self.t >= self.horizon)
        self.w = w2.clone()

        if reset.any():
            self._reset_envs(reset)
            new_obs = self._compute_obs()
            self.w[reset] = new_obs[reset].unsqueeze(1)

        return transition, float((l < 0).float().mean())
