from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco.viewer
import numpy as np
import torch

from franka_env import FrankaPickPlaceEnv, TASK_TEXTS
from train_and_eval import Normalizer, build_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="7-DOF Franka Panda 视觉策略 3D 演示")
    parser.add_argument(
        "--policy",
        type=str,
        choices=["flow_matching", "diffusion", "bc_mlp"],
        default="flow_matching",
    )
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--task", type=int, choices=[0, 1], default=None, help="0=红方块, 1=蓝方块, 不填交替")
    parser.add_argument("--exec-horizon", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).parent
    ckpt_path = root / "checkpoints" / f"{args.policy}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}，请先运行 train_and_eval.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_h = int(ckpt["obs_horizon"])
    pred_h = int(ckpt["pred_horizon"])

    policy = build_policy(args.policy, obs_horizon=obs_h, pred_horizon=pred_h).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    state_norm = Normalizer.from_state_dict(ckpt["state_norm"])
    action_norm = Normalizer.from_state_dict(ckpt["action_norm"])

    env = FrankaPickPlaceEnv(img_size=96, max_steps=110)
    succ = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for ep in range(args.episodes):
            task_id = (ep % 2) if args.task is None else args.task
            obs = env.reset(task_id=task_id, seed=30000 + ep, render=True)
            img_hist: deque[np.ndarray] = deque([obs["image"]] * obs_h, maxlen=obs_h)
            state_hist: deque[np.ndarray] = deque(
                [state_norm.normalize(obs["state"])] * obs_h, maxlen=obs_h
            )
            viewer.sync()
            print(f"\n[Demo {ep+1}/{args.episodes}] Policy={args.policy} | Cmd: {TASK_TEXTS[task_id]}")

            done = False
            info = {"is_success": False, "step": 0}
            while not done and viewer.is_running():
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
                with torch.no_grad():
                    act_chunk = action_norm.unnormalize(
                        policy.sample(imgs_t, states_t, task_t)[0].cpu().numpy()
                    )

                for step_act in act_chunk[: args.exec_horizon]:
                    obs, done, info = env.step(step_act, render=True)
                    img_hist.append(obs["image"])
                    state_hist.append(state_norm.normalize(obs["state"]))
                    viewer.sync()
                    time.sleep(0.03)
                    if done or not viewer.is_running():
                        break

            succ += int(info["is_success"])
            print(f"  -> 结果: {'成功' if info['is_success'] else '未完成'} (步数={info['step']})")
            time.sleep(0.6)

    print(f"\n演示汇总: {succ}/{args.episodes} 成功")
    env.close()


if __name__ == "__main__":
    main()
