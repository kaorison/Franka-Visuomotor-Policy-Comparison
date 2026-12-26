from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    """将特征图 (B, C, H, W) 投影为 C 个 2D 空间期望坐标 (B, 2C)，极大提升视觉操作定位精度。"""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature.shape
        attn = F.softmax(feature.reshape(b, c, h * w), dim=-1)
        exp_x = torch.sum(attn * self.pos_x, dim=-1)
        exp_y = torch.sum(attn * self.pos_y, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class VisionBackbone(nn.Module):
    """轻量高效 CNN + SpatialSoftmax，输入 (B, 3, 96, 96)，输出 64 维空间特征。"""

    def __init__(self, out_channels: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.Mish(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.Mish(),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.Mish(),
        )
        # 96 -> 48 -> 24 -> 12
        self.spatial_softmax = SpatialSoftmax(12, 12)
        self.out_dim = out_channels * 2

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.conv(img)
        return self.spatial_softmax(feat)


class VisuomotorConditionEncoder(nn.Module):
    """融合最近 obs_horizon 帧 RGB 图像、本体状态与语言指令 ID，输出统一条件向量。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        state_dim: int = 4,
        num_tasks: int = 2,
        cond_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.vision = VisionBackbone(out_channels=32)
        self.task_emb = nn.Embedding(num_tasks, 16)
        in_dim = obs_horizon * (self.vision.out_dim + state_dim) + 16
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
            nn.Mish(),
        )

    def forward(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        # images: (B, T_o, 3, H, W), states: (B, T_o, state_dim), task_ids: (B,)
        b, t_o, c, h, w = images.shape
        vis = self.vision(images.reshape(b * t_o, c, h, w)).reshape(b, t_o, -1)
        fused = torch.cat([vis, states], dim=-1).reshape(b, -1)
        t_feat = self.task_emb(task_ids)
        return self.proj(torch.cat([fused, t_feat], dim=-1))


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock1D(nn.Module):
    """带 FiLM 条件调制的 1D 时序残差块（Diffusion Policy & Flow Matching 核心积木）。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.res_conv = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.gn1(self.conv1(x)))
        scale, bias = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = F.mish(self.gn2(self.conv2(h)))
        return h + self.res_conv(x)


class ConditionalTemporalNet(nn.Module):
    """轻量 1D Temporal U-Net（输入噪声/插值动作序列 (B, T_p, A) + 时间 t + 条件 cond）。"""

    def __init__(
        self,
        action_dim: int = 4,
        cond_dim: int = 256,
        time_dim: int = 64,
        base_ch: int = 128,
    ) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.Mish(),
            nn.Linear(time_dim * 2, time_dim),
        )
        total_cond = cond_dim + time_dim
        self.in_block = FiLMResBlock1D(action_dim, base_ch, total_cond)
        self.down_block = FiLMResBlock1D(base_ch, base_ch * 2, total_cond)
        self.mid_block = FiLMResBlock1D(base_ch * 2, base_ch * 2, total_cond)
        self.up_block = FiLMResBlock1D(base_ch * 2 + base_ch, base_ch, total_cond)
        self.out_conv = nn.Sequential(
            nn.Conv1d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.Mish(),
            nn.Conv1d(base_ch, action_dim, kernel_size=1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        # x_seq: (B, T_p, A) -> (B, A, T_p)
        c = torch.cat([cond, self.time_mlp(t)], dim=-1)
        x = x_seq.transpose(1, 2)
        h1 = self.in_block(x, c)
        h_down = F.avg_pool1d(h1, kernel_size=2)
        h2 = self.down_block(h_down, c)
        h_mid = self.mid_block(h2, c)
        h_up = F.interpolate(h_mid, size=h1.shape[-1], mode="nearest")
        h_out = self.up_block(torch.cat([h_up, h1], dim=1), c)
        return self.out_conv(h_out).transpose(1, 2)


class BCPolicy(nn.Module):
    """基线策略 1：Behavior Cloning (MLP + Action Chunking)。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        state_dim: int = 4,
        action_dim: int = 4,
        cond_dim: int = 256,
    ) -> None:
        super().__init__()
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.encoder = VisuomotorConditionEncoder(obs_horizon, state_dim, 2, cond_dim)
        self.head = nn.Sequential(
            nn.Linear(cond_dim, 256),
            nn.Mish(),
            nn.Linear(256, 256),
            nn.Mish(),
            nn.Linear(256, pred_horizon * action_dim),
        )

    def compute_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.encoder(images, states, task_ids)
        pred = self.head(cond).reshape(-1, self.pred_horizon, self.action_dim)
        return F.mse_loss(pred, actions)

    @torch.no_grad()
    def sample(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.encoder(images, states, task_ids)
        return self.head(cond).reshape(-1, self.pred_horizon, self.action_dim).clamp(-1.0, 1.0)


class DiffusionPolicy(nn.Module):
    """策略 2：Visuomotor Diffusion Policy（DDPM 训练 + 10 步 DDIM 推理）。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        state_dim: int = 4,
        action_dim: int = 4,
        cond_dim: int = 256,
        num_train_steps: int = 100,
        num_infer_steps: int = 10,
    ) -> None:
        super().__init__()
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.num_train_steps = num_train_steps
        self.num_infer_steps = num_infer_steps

        self.encoder = VisuomotorConditionEncoder(obs_horizon, state_dim, 2, cond_dim)
        self.net = ConditionalTemporalNet(action_dim=action_dim, cond_dim=cond_dim)

        # 稳定的 Linear Beta Schedule（100 步末端的 alphas_cumprod ≈ 0.017，兼顾纯噪声先验与数值稳定）
        betas = torch.linspace(1e-4, 0.08, num_train_steps)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", abar)
        self.register_buffer("sqrt_abar", torch.sqrt(abar))
        self.register_buffer("sqrt_one_minus_abar", torch.sqrt(1.0 - abar))

    def compute_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """采用 v-prediction (v = sqrt(abar)*eps - sqrt(1-abar)*x0)，零除零风险且迫使网络充分利用视觉条件。"""
        b = actions.shape[0]
        cond = self.encoder(images, states, task_ids)
        t = torch.randint(0, self.num_train_steps, (b,), device=actions.device)
        noise = torch.randn_like(actions)
        s1 = self.sqrt_abar[t].view(b, 1, 1)
        s2 = self.sqrt_one_minus_abar[t].view(b, 1, 1)
        x_noisy = s1 * actions + s2 * noise
        target_v = s1 * noise - s2 * actions
        pred_v = self.net(x_noisy, t, cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        b = images.shape[0]
        device = images.device
        cond = self.encoder(images, states, task_ids)
        x = torch.randn((b, self.pred_horizon, self.action_dim), device=device)

        # 标准 DDIM 10-step 确定性采样（基于 v-prediction，全程无除零）
        ts = torch.linspace(self.num_train_steps - 1, 0, self.num_infer_steps, device=device).long()
        for i in range(len(ts)):
            t_cur = ts[i]
            t_batch = torch.full((b,), int(t_cur.item()), device=device, dtype=torch.long)
            v_pred = self.net(x, t_batch, cond)
            s1 = self.sqrt_abar[t_cur]
            s2 = self.sqrt_one_minus_abar[t_cur]
            x0_pred = (s1 * x - s2 * v_pred).clamp(-1.0, 1.0)
            if i == len(ts) - 1:
                x = x0_pred
            else:
                eps_pred = s2 * x + s1 * v_pred
                abar_prev = self.alphas_cumprod[ts[i + 1]]
                x = torch.sqrt(abar_prev) * x0_pred + torch.sqrt(1.0 - abar_prev) * eps_pred
        return x.clamp(-1.0, 1.0)


class FlowMatchingPolicy(nn.Module):
    """策略 3：Visuomotor Flow Matching Policy（π0 同款 Rectified Flow 直线速度场 + 10 步 ODE）。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        state_dim: int = 4,
        action_dim: int = 4,
        cond_dim: int = 256,
        num_infer_steps: int = 10,
    ) -> None:
        super().__init__()
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.num_infer_steps = num_infer_steps
        self.encoder = VisuomotorConditionEncoder(obs_horizon, state_dim, 2, cond_dim)
        self.net = ConditionalTemporalNet(action_dim=action_dim, cond_dim=cond_dim)

    def compute_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        b = actions.shape[0]
        cond = self.encoder(images, states, task_ids)
        t = torch.rand((b,), device=actions.device)
        x0 = torch.randn_like(actions)
        t_view = t.view(b, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * actions
        target_v = actions - x0
        # 缩放时间到 [0, 100] 以复用正弦位置编码尺度
        pred_v = self.net(x_t, t * 100.0, cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        b = images.shape[0]
        device = images.device
        cond = self.encoder(images, states, task_ids)
        x = torch.randn((b, self.pred_horizon, self.action_dim), device=device)
        dt = 1.0 / self.num_infer_steps
        for step in range(self.num_infer_steps):
            t_val = step * dt
            t_batch = torch.full((b,), t_val * 100.0, device=device)
            v = self.net(x, t_batch, cond)
            x = x + dt * v
        return x.clamp(-1.0, 1.0)
