from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from franka_env import FrankaPickPlaceEnv, ScriptedExpert


def collect_dataset(
    num_episodes: int = 240,
    img_size: int = 96,
    seed: int = 42,
    out_path: Path | None = None,
) -> Path:
    root = Path(__file__).parent
    save_path = out_path or (root / "data" / "franka_demos.npz")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    env = FrankaPickPlaceEnv(img_size=img_size, max_steps=110, seed=seed)
    expert = ScriptedExpert(env)

    all_images: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_task_ids: list[int] = []
    episode_ends: list[int] = []

    t0 = time.time()
    collected = 0
    attempts = 0

    while collected < num_episodes:
        task_id = collected % 2  # 严格 50% 红方块 + 50% 蓝方块
        attempts += 1
        obs = env.reset(task_id=task_id, render=True)
        expert.reset()

        ep_imgs: list[np.ndarray] = []
        ep_states: list[np.ndarray] = []
        ep_acts: list[np.ndarray] = []
        ep_tasks: list[int] = []

        done = False
        info = {"is_success": False}
        while not done:
            act = expert.get_action().astype(np.float32)
            ep_imgs.append(obs["image"])
            ep_states.append(obs["state"])
            ep_acts.append(act)
            ep_tasks.append(task_id)

            obs, done, info = env.step(act, render=True)

        if info["is_success"]:
            # 成功后再追加 4 帧稳态收尾，确保 action chunk 末端平滑
            final_act = ep_acts[-1].copy()
            for _ in range(4):
                ep_imgs.append(obs["image"])
                ep_states.append(obs["state"])
                ep_acts.append(final_act)
                ep_tasks.append(task_id)
                obs, _, _ = env.step(final_act, render=True)

            all_images.extend(ep_imgs)
            all_states.extend(ep_states)
            all_actions.extend(ep_acts)
            all_task_ids.extend(ep_tasks)
            episode_ends.append(len(all_states))
            collected += 1

            if collected % 40 == 0 or collected == num_episodes:
                elapsed = time.time() - t0
                print(
                    f"[采集进度] {collected}/{num_episodes} 条成功轨迹 "
                    f"(尝试 {attempts} 次, 总帧数 {len(all_states)}, 用时 {elapsed:.1f}s)",
                    flush=True,
                )

    env.close()

    images_arr = np.asarray(all_images, dtype=np.uint8)
    states_arr = np.asarray(all_states, dtype=np.float32)
    actions_arr = np.asarray(all_actions, dtype=np.float32)
    tasks_arr = np.asarray(all_task_ids, dtype=np.int64)
    ends_arr = np.asarray(episode_ends, dtype=np.int64)

    np.savez_compressed(
        save_path,
        images=images_arr,
        states=states_arr,
        actions=actions_arr,
        task_ids=tasks_arr,
        episode_ends=ends_arr,
    )
    size_mb = save_path.stat().st_size / (1024 * 1024)
    print(
        f"数据集采集完成: {save_path} ({size_mb:.1f} MB) | "
        f"images={images_arr.shape}, actions={actions_arr.shape}, episodes={len(ends_arr)}"
    )
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="采集 Franka Panda 双色方块视觉专家示范数据")
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    collect_dataset(num_episodes=args.episodes, img_size=args.img_size, seed=args.seed)


if __name__ == "__main__":
    main()
