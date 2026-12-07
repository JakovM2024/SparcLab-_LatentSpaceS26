"""Safety critic Q(z, a) and safety actor pi_safe(z).

For the DINO-WM pipeline, the RL state is a single 400-d mean-pooled transformer output (window=1).
"""
import torch
import torch.nn as nn
from enviornment import Environment

A_MAX = float(Environment().action_space.high[0])


ARCHS = ("small", "paper")


def mlp(in_dim: int, out_dim: int, hidden: int = 256, arch: str = "small") -> nn.Sequential:
    """small: 2 hidden layers, SiLU (runs before 2026-12-05).
    paper: 3 hidden layers, LayerNorm + ReLU (LatentCBF actor/critic, [512]x3)."""
    if arch == "small":
        return nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
    assert arch == "paper", arch
    layers, d = [], in_dim
    for _ in range(3):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, out_dim))


def infer_arch(state: dict, prefix: str):
    """(arch, hidden) of the mlp stored under `prefix` (e.g. 'net.' or 'q1.') in a state dict."""
    hidden = state[f"{prefix}0.weight"].shape[0]
    arch = "paper" if f"{prefix}1.weight" in state else "small"   # index 1 is LayerNorm only in 'paper'
    return arch, hidden


class Actor(nn.Module):
    """pi_safe(z) -> action in [-A_MAX, A_MAX], shape (B, 1)."""
    def __init__(self, latent_size: int = 400, window: int = 1, hidden: int = 256, a_max: float = A_MAX,
                 arch: str = "small"):
        super().__init__()
        self.a_max = a_max
        self.net = mlp(latent_size * window, 1, hidden, arch)

    def forward(self, z_window: torch.Tensor) -> torch.Tensor:
        return self.a_max * torch.tanh(self.net(z_window.flatten(1)))


class Critic(nn.Module):
    """Safety critic Q(z, a): how safe it is to take a now and act safely after.

    n_heads = 1 (default, as in the LatentCBF paper): a single Q network.
    n_heads = 2: TD3 twin critics; the target uses the min of the two heads.
    """
    def __init__(self, latent_size: int = 400, window: int = 1, hidden: int = 256,
                 a_max: float = A_MAX, n_heads: int = 1, arch: str = "small"):
        super().__init__()
        assert n_heads in (1, 2)
        self.a_max = a_max
        self.n_heads = n_heads
        self.q1 = mlp(latent_size * window + 1, 1, hidden, arch)
        if n_heads == 2:
            self.q2 = mlp(latent_size * window + 1, 1, hidden, arch)

    def forward(self, z_window: torch.Tensor, action: torch.Tensor):
        """Returns a tuple with one Q estimate per head."""
        x = torch.cat([z_window.flatten(1), action / self.a_max], dim=-1)
        if self.n_heads == 1:
            return (self.q1(x).squeeze(-1),)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, z_window: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Q itself for one head, the min over heads for two."""
        qs = self.forward(z_window, action)
        return qs[0] if len(qs) == 1 else torch.min(*qs)


def load_critic(path: str, latent_size: int = 400, device="cpu", window: int = 1) -> Critic:
    """Load a critic checkpoint, inferring heads, architecture and width from its keys."""
    state = torch.load(path, weights_only=True, map_location=device)
    n_heads = 2 if any(k.startswith("q2.") for k in state) else 1
    arch, hidden = infer_arch(state, "q1.")
    critic = Critic(latent_size, window=window, hidden=hidden, n_heads=n_heads, arch=arch)
    critic.load_state_dict(state)
    return critic.to(device).eval()


def load_actor(path: str, latent_size: int = 400, device="cpu", window: int = 1) -> Actor:
    """Load an actor checkpoint, inferring architecture and width from its keys."""
    state = torch.load(path, weights_only=True, map_location=device)
    arch, hidden = infer_arch(state, "net.")
    actor = Actor(latent_size, window=window, hidden=hidden, arch=arch)
    actor.load_state_dict(state)
    return actor.to(device).eval()


def safety_value(actor: Actor, critic: Critic, z_window: torch.Tensor) -> torch.Tensor:
    """V(z) = Q(z, pi_safe(z)). V >= 0: safe under the safety policy; V < 0: doomed."""
    return critic.q_min(z_window, actor(z_window))
