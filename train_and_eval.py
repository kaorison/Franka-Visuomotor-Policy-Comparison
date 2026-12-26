from __future__ import annotations

import argparse
import copy
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from franka_env import FrankaPickPlaceEnv, TASK_TEXTS
from models import BCPolicy, DiffusionPolicy, FlowMatchingPolicy


class Normalizer:
    """将状态和动作严格线性归一化到 [-1, 1]。"""

    def __init__(self, vmin: np.ndarray, vmax: np.ndarray) -> None:
        self.vmin = vmin.astype(np.float32)
        self.vmax = vmax.astype(np.float32)
        self.scale = np.maximum(self.vmax - self.vmin, 1e-6)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return 2.0 * (x - self.vmin) / self.scale - 1.0

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * (x + 1.0) * self.scale + self.vmin

    def state_dict(self) -> dict[str, list[float]]:
        return {"vmin": self.vmin.tolist(), "vmax": self.vmax.tolist()}

    @classmethod
    def from_state_dict(cls, d: dict[str, list[float]]) -> "Normalizer":
        return cls(np.asarray(d["vmin"], dtype=np.float32), np.asarray(d["vmax"], dtype=np.float32))


class FrankaChunkDataset(Dataset):
    """将示范轨迹切分为 (obs_horizon=2, pred_horizon=16) 的视觉-动作块样本。"""

    def __init__(
        self,
        npz_path: Path,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        augment: bool = True,
    ) -> None:
        data = np.load(npz_path)
        self.images = data["images"]  # (N, H, W, 3) uint8
        self.states_raw = data["states"].astype(np.float32)
        self.actions_raw = data["actions"].astype(np.float32)
        self.task_ids = data["task_ids"].astype(np.int64)
        self.episode_ends = data["episode_ends"].astype(np.int64)

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.augment = augment

        self.state_norm = Normalizer(self.states_raw.min(axis=0), self.states_raw.max(axis=0))
        self.action_norm = Normalizer(self.actions_raw.min(axis=0), self.actions_raw.max(axis=0))
        self.states = self.state_norm.normalize(self.states_raw)
        self.actions = self.action_norm.normalize(self.actions_raw)

        self.indices: list[tuple[int, int, int]] = []
        ep_start = 0
        for ep_end in self.episode_ends:
            ep_end_i = int(ep_end)
            for t in range(ep_start, ep_end_i):
                self.indices.append((ep_start, ep_end_i, t))
            ep_start = ep_end_i

    def __len__(self) -> int:
        return len(self.indices)

    def _augment_images(self, imgs: torch.Tensor) -> torch.Tensor:
        # imgs: (T_o, 3, H, W) in [0, 1] -> 轻度随机平移(±2px) + 轻度亮度微调(不破坏红蓝颜色)
        shift_x = int(torch.randint(-2, 3, (1,)).item())
        shift_y = int(torch.randint(-2, 3, (1,)).item())
        if shift_x != 0 or shift_y != 0:
            imgs = torch.roll(imgs, shifts=(shift_y, shift_x), dims=(-2, -1))
        brightness = 1.0 + float(torch.empty(1).uniform_(-0.06, 0.06).item())
        return (imgs * brightness).clamp(0.0, 1.0)

    def __getitem__(self, idx: int):
        ep_start, ep_end, t = self.indices[idx]

        # 取 [t - obs_horizon + 1 .. t]，越界用 ep_start 补齐
        obs_idxs = [max(ep_start, t - self.obs_horizon + 1 + i) for i in range(self.obs_horizon)]
        # 取 [t .. t + pred_horizon - 1]，越界用 ep_end - 1 补齐
        act_idxs = [min(ep_end - 1, t + i) for i in range(self.pred_horizon)]

        imgs_np = self.images[obs_idxs]  # (T_o, H, W, 3)
        imgs = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            imgs = self._augment_images(imgs)

        states = torch.from_numpy(self.states[obs_idxs])
        actions = torch.from_numpy(self.actions[act_idxs])
        task_id = torch.tensor(self.task_ids[t], dtype=torch.long)
        return imgs, states, task_id, actions


def build_policy(policy_type: str, obs_horizon: int = 2, pred_horizon: int = 16) -> nn.Module:
    if policy_type == "bc_mlp":
        return BCPolicy(obs_horizon=obs_horizon, pred_horizon=pred_horizon)
    if policy_type == "diffusion":
        return DiffusionPolicy(obs_horizon=obs_horizon, pred_horizon=pred_horizon)
    if policy_type == "flow_matching":
        return FlowMatchingPolicy(obs_horizon=obs_horizon, pred_horizon=pred_horizon)
    raise ValueError(f"Unknown policy_type: {policy_type}")


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_single_policy(
    policy_type: str,
    dataset: FrankaChunkDataset,
    device: torch.device,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 3e-4,
    save_dir: Path | None = None,
) -> tuple[nn.Module, list[float], float]:
    torch.manual_seed(42)
    np.random.seed(42)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = build_policy(policy_type, dataset.obs_horizon, dataset.pred_horizon).to(device)
    ema_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    loss_history: list[float] = []
    t0 = time.time()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for imgs, states, task_ids, actions in loader:
            imgs = imgs.to(device, non_blocking=True)
            states = states.to(device, non_blocking=True)
            task_ids = task_ids.to(device, non_blocking=True)
            actions = actions.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model.compute_loss(imgs, states, task_ids, actions)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_model, model, decay=0.992)

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        loss_history.append(avg_loss)
        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"[{policy_type:13s}] Epoch {epoch:3d}/{epochs} | "
                f"loss={avg_loss:.5f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    train_secs = time.time() - t0
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "policy_type": policy_type,
            "obs_horizon": dataset.obs_horizon,
            "pred_horizon": dataset.pred_horizon,
            "state_dict": ema_model.state_dict(),
            "state_norm": dataset.state_norm.state_dict(),
            "action_norm": dataset.action_norm.state_dict(),
            "loss_history": loss_history,
            "train_secs": train_secs,
        }
        torch.save(ckpt, save_dir / f"{policy_type}.pt")

    return ema_model, loss_history, train_secs


@torch.no_grad()
def evaluate_policy(
    policy: nn.Module,
    state_norm: Normalizer,
    action_norm: Normalizer,
    device: torch.device,
    num_episodes: int = 40,
    obs_horizon: int = 2,
    exec_horizon: int = 8,
    base_seed: int = 10000,
) -> dict[str, Any]:
    policy.eval()
    env = FrankaPickPlaceEnv(img_size=96, max_steps=110)

    red_succ = 0
    blue_succ = 0
    red_total = 0
    blue_total = 0
    succ_steps: list[int] = []
    infer_ms_list: list[float] = []

    for i in range(num_episodes):
        task_id = i % 2
        if task_id == 0:
            red_total += 1
        else:
            blue_total += 1

        obs = env.reset(task_id=task_id, seed=base_seed + i, render=True)
        img_hist: deque[np.ndarray] = deque([obs["image"]] * obs_horizon, maxlen=obs_horizon)
        state_hist: deque[np.ndarray] = deque(
            [state_norm.normalize(obs["state"])] * obs_horizon, maxlen=obs_horizon
        )

        done = False
        info = {"is_success": False, "step": 0}
        while not done:
            imgs_t = (
                torch.from_numpy(np.stack(list(img_hist), axis=0))
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .float()
                .to(device)
                / 255.0
            )
            states_t = (
                torch.from_numpy(np.stack(list(state_hist), axis=0))
                .unsqueeze(0)
                .float()
                .to(device)
            )
            task_t = torch.tensor([task_id], dtype=torch.long, device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf = time.perf_counter()
            act_chunk_norm = policy.sample(imgs_t, states_t, task_t)[0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms_list.append((time.perf_counter() - t_inf) * 1000.0)

            act_chunk = action_norm.unnormalize(act_chunk_norm)

            for step_act in act_chunk[:exec_horizon]:
                obs, done, info = env.step(step_act, render=True)
                img_hist.append(obs["image"])
                state_hist.append(state_norm.normalize(obs["state"]))
                if done:
                    break

        if info["is_success"]:
            succ_steps.append(int(info["step"]))
            if task_id == 0:
                red_succ += 1
            else:
                blue_succ += 1

    env.close()
    total_succ = red_succ + blue_succ
    return {
        "total_success_rate": round(100.0 * total_succ / max(1, num_episodes), 1),
        "red_success_rate": round(100.0 * red_succ / max(1, red_total), 1),
        "blue_success_rate": round(100.0 * blue_succ / max(1, blue_total), 1),
        "total_success": total_succ,
        "num_episodes": num_episodes,
        "avg_success_steps": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "avg_infer_ms": round(float(np.mean(infer_ms_list)), 2),
    }


@torch.no_grad()
def record_dual_task_gif(
    policy: nn.Module,
    policy_label: str,
    state_norm: Normalizer,
    action_norm: Normalizer,
    device: torch.device,
    out_gif: Path,
    obs_horizon: int = 2,
    exec_horizon: int = 8,
) -> None:
    """录制一段高清双任务演示 GIF（先执行抓红方块，再执行抓蓝方块，顶部带语言指令标题）。"""
    policy.eval()
    env = FrankaPickPlaceEnv(img_size=96, max_steps=110)
    all_frames: list[Image.Image] = []

    for task_id in (0, 1):
        chosen_frames: list[Image.Image] = []
        for attempt in range(10):
            obs = env.reset(task_id=task_id, seed=20260 + task_id * 100 + attempt, render=True)
            img_hist: deque[np.ndarray] = deque([obs["image"]] * obs_horizon, maxlen=obs_horizon)
            state_hist: deque[np.ndarray] = deque(
                [state_norm.normalize(obs["state"])] * obs_horizon, maxlen=obs_horizon
            )
            ep_frames: list[Image.Image] = []
            done = False
            info = {"is_success": False}

            def grab_frame(status_text: str) -> Image.Image:
                rgb = env.render_rgb(width=440, height=340)
                banner_h = 34
                canvas = Image.new("RGB", (440, 340 + banner_h), (24, 30, 42))
                canvas.paste(Image.fromarray(rgb), (0, banner_h))
                draw = ImageDraw.Draw(canvas)
                dot_color = (235, 64, 52) if task_id == 0 else (52, 130, 235)
                draw.ellipse((12, 10, 26, 24), fill=dot_color)
                draw.text(
                    (34, 10),
                    f"[{policy_label}] Cmd: {TASK_TEXTS[task_id]} {status_text}",
                    fill=(245, 248, 255),
                )
                return canvas

            ep_frames.append(grab_frame(""))
            while not done:
                imgs_t = (
                    torch.from_numpy(np.stack(list(img_hist), axis=0))
                    .permute(0, 3, 1, 2)
                    .unsqueeze(0)
                    .float()
                    .to(device)
                    / 255.0
                )
                states_t = (
                    torch.from_numpy(np.stack(list(state_hist), axis=0))
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )
                task_t = torch.tensor([task_id], dtype=torch.long, device=device)
                act_chunk = action_norm.unnormalize(
                    policy.sample(imgs_t, states_t, task_t)[0].cpu().numpy()
                )
                for step_act in act_chunk[:exec_horizon]:
                    obs, done, info = env.step(step_act, render=True)
                    img_hist.append(obs["image"])
                    state_hist.append(state_norm.normalize(obs["state"]))
                    ep_frames.append(grab_frame("[SUCCESS]" if info["is_success"] else ""))
                    if done:
                        break

            if info["is_success"]:
                # 停顿 12 帧展示最终稳稳放好的状态
                ep_frames.extend([ep_frames[-1]] * 12)
                chosen_frames = ep_frames
                print(f"[GIF] task={task_id} succeeded on attempt {attempt+1} ({len(ep_frames)} frames)")
                break
        if chosen_frames:
            all_frames.extend(chosen_frames)

    env.close()
    if not all_frames:
        return

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # 隔帧采样保持流畅且文件体积在 2~3MB 内
    sampled = all_frames[::2]
    sampled[0].save(
        out_gif,
        save_all=True,
        append_images=sampled[1:],
        duration=65,
        loop=0,
        optimize=True,
    )
    print(f"GIF 已保存: {out_gif} ({out_gif.stat().st_size / 1024:.0f} KB, {len(sampled)} frames)")


def plot_benchmark_summary(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    order = ["bc_mlp", "diffusion", "flow_matching"]
    names = {
        "bc_mlp": "BC (MLP)",
        "diffusion": "Diffusion Policy\n(DDIM-10)",
        "flow_matching": "Flow Matching\n(π0-style, ODE-10)",
    }
    colors = {"bc_mlp": "#64748b", "diffusion": "#2563eb", "flow_matching": "#0d9488"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # 左图：归一化训练 Loss 曲线（对数纵轴，清晰展示三算法收敛）
    for key in order:
        if key not in results:
            continue
        hist = results[key]["loss_history"]
        xs = np.arange(1, len(hist) + 1)
        ax1.plot(xs, hist, label=names[key].replace("\n", " "), color=colors[key], linewidth=2.1)
    ax1.set_yscale("log")
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Training Loss (log scale)")
    ax1.set_title("Training Loss Convergence (240 Visuomotor Demos)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.8)

    # 右图：40 局未见初始位置评测成功率对比（总 / 红 / 蓝）
    x = np.arange(len(order))
    w = 0.25
    tot_vals = [results[k]["eval"]["total_success_rate"] for k in order]
    red_vals = [results[k]["eval"]["red_success_rate"] for k in order]
    blu_vals = [results[k]["eval"]["blue_success_rate"] for k in order]

    b1 = ax2.bar(x - w, tot_vals, width=w, label="Overall (40 eps)", color="#1e293b")
    b2 = ax2.bar(x, red_vals, width=w, label="Red Cube (20 eps)", color="#dc2626", alpha=0.85)
    b3 = ax2.bar(x + w, blu_vals, width=w, label="Blue Cube (20 eps)", color="#2563eb", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.5,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([names[k] for k in order], fontsize=9)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("7-DOF Franka Visuomotor Evaluation (RGB 96x96 + Language)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"对比图表已保存: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练并对比 BC / Diffusion Policy / Flow Matching")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=40)
    args = parser.parse_args()

    root = Path(__file__).parent
    data_path = root / "data" / "franka_demos.npz"
    ckpt_dir = root / "checkpoints"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    dataset = FrankaChunkDataset(data_path, obs_horizon=2, pred_horizon=16, augment=True)
    print(f"加载数据集完成: {len(dataset)} 个训练切片 (obs_horizon=2, pred_horizon=16)")

    results: dict[str, Any] = {}
    trained_models: dict[str, nn.Module] = {}

    for ptype in ("bc_mlp", "diffusion", "flow_matching"):
        print(f"\n================ 开始训练: {ptype} ================", flush=True)
        model, loss_hist, train_secs = train_single_policy(
            policy_type=ptype,
            dataset=dataset,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_dir=ckpt_dir,
        )
        print(f"正在评测 {ptype} ({args.eval_episodes} 局未见测试场景)...", flush=True)
        eval_stats = evaluate_policy(
            policy=model,
            state_norm=dataset.state_norm,
            action_norm=dataset.action_norm,
            device=device,
            num_episodes=args.eval_episodes,
        )
        print(f"[{ptype}] 评测结果: {eval_stats}", flush=True)
        trained_models[ptype] = model
        results[ptype] = {
            "train_secs": round(train_secs, 1),
            "final_loss": round(loss_hist[-1], 6),
            "loss_history": loss_hist,
            "eval": eval_stats,
        }

    # 保存结果 JSON 与对比图
    summary_json = {
        k: {kk: vv for kk, vv in v.items() if kk != "loss_history"}
        for k, v in results.items()
    }
    (res_dir / "benchmark_results.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_benchmark_summary(results, res_dir / "policy_comparison.png")

    # 选出成功率最高的生成式策略（优先 flow_matching / diffusion）录制高清双任务 GIF
    best_gen = max(
        ("flow_matching", "diffusion"),
        key=lambda k: results[k]["eval"]["total_success_rate"],
    )
    label = "Flow Matching" if best_gen == "flow_matching" else "Diffusion Policy"
    record_dual_task_gif(
        policy=trained_models[best_gen],
        policy_label=label,
        state_norm=dataset.state_norm,
        action_norm=dataset.action_norm,
        device=device,
        out_gif=res_dir / "franka_visuomotor_demo.gif",
    )
    print("\nALL_DONE")


if __name__ == "__main__":
    main()
