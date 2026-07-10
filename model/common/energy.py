import torch
import torch.nn as nn
from torch.nn import functional as F


class EnergyBlock(nn.Module):
    def __init__(self, dim, noise_dim, expand=2):
        super().__init__()
        hidden = int(dim * expand)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.ada = nn.Linear(noise_dim, dim * 3, bias=True)

        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, eps):
        params = self.ada(eps)
        shift, scale, gate = params.chunk(3, dim=-1)
        h = self.norm(x)
        h = h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = self.fc1(h)
        h = F.silu(h)
        h = self.fc2(h)
        h = h * (1 + gate.unsqueeze(1))
        return x + h


class EnergyMLP(nn.Module):
    def __init__(self, token_dim=512, output_dim=7, noise_dim=64, depth=3, expand=2):
        super().__init__()
        self.noise_dim = noise_dim
        self.blocks = nn.ModuleList([
            EnergyBlock(token_dim, noise_dim, expand) for _ in range(depth)
        ])
        self.out = nn.Linear(token_dim, output_dim)

    def forward(self, z, eps=None, sample_twice=True):
        """
        z:     (B, H, token_dim)  或  (B, token_dim)
        eps:   若 None 则内部采样
        sample_twice: 训练时 True，返回 (a1, a2)；推理时 False，返回 a
        """
        single_token = z.dim() == 2
        if single_token:
            z = z.unsqueeze(1)  # (B, 1, D)
        B, H, D = z.shape

        # 采样噪声
        device = z.device
        if eps is None:
            eps = torch.empty(B, self.noise_dim, device=device).uniform_(-0.5, 0.5)

        # 可选：训练时两次独立噪声
        if sample_twice:
            eps1, eps2 = eps, torch.empty_like(eps).uniform_(-0.5, 0.5)
            z1 = self._run_blocks(z, eps1)  # (B, H, D)
            z2 = self._run_blocks(z, eps2)
            a1 = self.out(z1)  # (B, H, output_dim)
            a2 = self.out(z2)
            return a1, a2
        else:
            z = self._run_blocks(z, eps)
            return self.out(z)  # (B, H, output_dim)

    def _run_blocks(self, z, eps):
        for blk in self.blocks:
            z = blk(z, eps)
        return z


# ------------------ 使用示例 ------------------
if __name__ == "__main__":
    B, H, D = 4, 16, 512
    model = EnergyMLP(token_dim=D, output_dim=7, noise_dim=64, depth=3)

    # 训练模式：一次拿两个动作
    z = torch.randn(B, H, D)
    a1, a2 = model(z, sample_twice=True)
    print("train:", a1.shape, a2.shape)  # [B, H, 7] * 2

    # 推理模式：单步采样
    z_single = torch.randn(B, H, D)  # 单 token 也支持
    a = model(z_single, sample_twice=False)
    print("infer:", a.shape)  # [B, 1, 7] 或 [B, 7]
