from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

TASK_TEXTS = {
    0: "pick red cube and place on green tray",
    1: "pick blue cube and place on green tray",
}


class FrankaPickPlaceEnv:
    """7-DOF Franka Panda 语言条件双色方块视觉抓取放置环境（MuJoCo + 雅可比 IK）。"""

    HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64)
    # 夹爪垂直朝下的标准旋转矩阵（与 HOME 姿态完全对齐，避免手腕扭转把方块拧滑）
    TARGET_ROT = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    TRAY_POS = np.array([0.48, 0.21, 0.014], dtype=np.float64)
    CUBE_X_RANGE = (0.40, 0.58)
    CUBE_Y_RANGE = (-0.18, 0.04)
    MIN_CUBE_DIST = 0.11

    # 末端工作空间安全边界
    EE_LOW = np.array([0.30, -0.26, 0.018], dtype=np.float64)
    EE_HIGH = np.array([0.66, 0.28, 0.34], dtype=np.float64)

    def __init__(
        self,
        img_size: int = 96,
        max_steps: int = 110,
        control_substeps: int = 25,
        camera_name: str = "front_cam",
        seed: int | None = None,
    ) -> None:
        xml_path = Path(__file__).parent / "scene_pick_place.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.img_size = int(img_size)
        self.max_steps = int(max_steps)
        self.control_substeps = int(control_substeps)
        self.camera_name = camera_name
        self.rng = np.random.default_rng(seed)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.red_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        self.blue_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")
        self.red_jnt_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_joint")
        ]
        self.blue_jnt_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_cube_joint")
        ]
        self.red_jnt_dof_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_joint")
        ]
        self.blue_jnt_dof_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_cube_joint")
        ]

        self.arm_qpos_low = self.model.jnt_range[:7, 0].copy()
        self.arm_qpos_high = self.model.jnt_range[:7, 1].copy()

        self.renderer: mujoco.Renderer | None = None
        self.task_id: int = 0
        self.step_count: int = 0

    def _ensure_renderer(self, width: int | None = None, height: int | None = None) -> mujoco.Renderer:
        w = width or self.img_size
        h = height or self.img_size
        if self.renderer is None or self.renderer.width != w or self.renderer.height != h:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = mujoco.Renderer(self.model, height=h, width=w)
        return self.renderer

    def render_rgb(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        renderer = self._ensure_renderer(width, height)
        renderer.update_scene(self.data, camera=self.camera_name)
        return renderer.render().copy()

    def get_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_gripper_open_ratio(self) -> float:
        # finger_joint1/2 range is [0, 0.04]
        return float(np.clip(0.5 * (self.data.qpos[7] + self.data.qpos[8]) / 0.04, 0.0, 1.0))

    def get_cube_pos(self, color: str) -> np.ndarray:
        bid = self.red_body_id if color == "red" else self.blue_body_id
        return self.data.xpos[bid].copy()

    def get_target_cube_pos(self) -> np.ndarray:
        return self.get_cube_pos("red" if self.task_id == 0 else "blue")

    def get_proprio(self) -> np.ndarray:
        ee = self.get_ee_pos()
        grip = self.get_gripper_open_ratio()
        return np.array([ee[0], ee[1], ee[2], grip], dtype=np.float32)

    def get_obs(self, render: bool = True) -> dict[str, Any]:
        return {
            "image": self.render_rgb() if render else None,
            "state": self.get_proprio(),
            "task_id": self.task_id,
            "task_text": TASK_TEXTS[self.task_id],
        }

    def _solve_ik_step(self, target_xyz: np.ndarray, damping: float = 0.04) -> np.ndarray:
        """6-DOF 阻尼最小二乘雅可比 IK（位置 + 垂直朝下姿态 + Nullspace 回归 Home）。"""
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)

        J_pos = jacp[:, :7]
        J_rot = jacr[:, :7]
        J = np.vstack([J_pos, J_rot])  # (6, 7)

        ee_pos = self.data.site_xpos[self.ee_site_id]
        pos_err = target_xyz - ee_pos
        pos_norm = float(np.linalg.norm(pos_err))
        if pos_norm > 0.06:
            pos_err = pos_err * (0.06 / pos_norm)

        # 旋转误差（将当前 site 旋转矩阵对齐到 TARGET_ROT）
        cur_rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        rot_err_mat = self.TARGET_ROT @ cur_rot.T
        rot_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(rot_quat, rot_err_mat.flatten())
        rot_err = np.zeros(3, dtype=np.float64)
        mujoco.mju_quat2Vel(rot_err, rot_quat, 1.0)
        rot_err = np.clip(rot_err, -0.5, 0.5)

        err_6d = np.concatenate([pos_err * 3.0, rot_err * 0.8])
        JJt = J @ J.T + (damping**2) * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)

        # Nullspace 项：让 7 个关节自然靠近舒适的 HOME 姿态
        q_cur = self.data.qpos[:7]
        null_proj = np.eye(7) - J_pinv @ J
        dq_null = 0.15 * (self.HOME_QPOS - q_cur)

        dq = J_pinv @ err_6d + null_proj @ dq_null
        dq = np.clip(dq, -0.25, 0.25)
        q_target = np.clip(q_cur + dq, self.arm_qpos_low, self.arm_qpos_high)
        return q_target

    def reset(
        self,
        task_id: int | None = None,
        seed: int | None = None,
        render: bool = True,
    ) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        self.task_id = int(self.rng.integers(0, 2)) if task_id is None else int(task_id)
        self.step_count = 0

        # 初始化机械臂到舒适的上方准备姿态
        self.data.qpos[:7] = self.HOME_QPOS.copy()
        self.data.qpos[7:9] = 0.04
        self.data.ctrl[:7] = self.HOME_QPOS.copy()
        self.data.ctrl[7] = 255.0

        # 随机放置红、蓝两个方块（互不重叠）
        for _ in range(100):
            rx = float(self.rng.uniform(*self.CUBE_X_RANGE))
            ry = float(self.rng.uniform(*self.CUBE_Y_RANGE))
            bx = float(self.rng.uniform(*self.CUBE_X_RANGE))
            by = float(self.rng.uniform(*self.CUBE_Y_RANGE))
            if np.hypot(rx - bx, ry - by) >= self.MIN_CUBE_DIST:
                break

        self.data.qpos[self.red_jnt_qpos_adr : self.red_jnt_qpos_adr + 3] = [rx, ry, 0.024]
        self.data.qpos[self.red_jnt_qpos_adr + 3 : self.red_jnt_qpos_adr + 7] = [1, 0, 0, 0]
        self.data.qpos[self.blue_jnt_qpos_adr : self.blue_jnt_qpos_adr + 3] = [bx, by, 0.024]
        self.data.qpos[self.blue_jnt_qpos_adr + 3 : self.blue_jnt_qpos_adr + 7] = [1, 0, 0, 0]
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        # 稳定几步物理帧
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        return self.get_obs(render=render)

    def _cube_in_tray(self, color: str) -> bool:
        pos = self.get_cube_pos(color)
        in_xy = (
            abs(pos[0] - self.TRAY_POS[0]) <= 0.068
            and abs(pos[1] - self.TRAY_POS[1]) <= 0.068
        )
        in_z = 0.020 <= pos[2] <= 0.075
        return bool(in_xy and in_z)

    def is_success(self) -> bool:
        target_color = "red" if self.task_id == 0 else "blue"
        other_color = "blue" if self.task_id == 0 else "red"
        if not self._cube_in_tray(target_color):
            return False
        if self._cube_in_tray(other_color):
            return False
        # 要求夹爪已经松开且末端抬离方块一点，确认稳稳放下
        ee = self.get_ee_pos()
        cube = self.get_cube_pos(target_color)
        released = self.get_gripper_open_ratio() > 0.55 and (ee[2] - cube[2]) > 0.035
        return bool(released)

    def step(self, action: np.ndarray, render: bool = True) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """执行 4 维末端控制指令: [target_x, target_y, target_z, grip_cmd (0=闭, 1=开)]。"""
        act = np.asarray(action, dtype=np.float64)
        target_xyz = np.clip(act[:3], self.EE_LOW, self.EE_HIGH)
        grip_cmd = float(np.clip(act[3], 0.0, 1.0))

        self.data.ctrl[7] = grip_cmd * 255.0
        for _ in range(self.control_substeps):
            q_target = self._solve_ik_step(target_xyz)
            self.data.ctrl[:7] = q_target
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        success = self.is_success()
        done = success or (self.step_count >= self.max_steps)
        obs = self.get_obs(render=render)
        info = {
            "is_success": success,
            "step": self.step_count,
            "task_id": self.task_id,
            "target_in_tray": self._cube_in_tray("red" if self.task_id == 0 else "blue"),
        }
        return obs, done, info

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class ScriptedExpert:
    """分阶段平滑专家控制器（仅用于采集高质量示范轨迹，测试策略时不使用）。"""

    def __init__(self, env: FrankaPickPlaceEnv, max_step_move: float = 0.028) -> None:
        self.env = env
        self.max_step_move = max_step_move
        self.phase = 0
        self.hold_counter = 0
        self.grasp_xy: np.ndarray | None = None

    def reset(self) -> None:
        self.phase = 0
        self.hold_counter = 0
        self.grasp_xy = None

    def _move_toward(self, goal_xyz: np.ndarray) -> np.ndarray:
        cur = self.env.get_ee_pos()
        diff = goal_xyz - cur
        dist = float(np.linalg.norm(diff))
        if dist > self.max_step_move:
            return cur + diff * (self.max_step_move / dist)
        return goal_xyz.copy()

    def get_action(self) -> np.ndarray:
        cube = self.env.get_target_cube_pos()
        ee = self.env.get_ee_pos()
        tray = self.env.TRAY_POS

        if self.phase == 0:
            # 移到目标方块正上方
            goal = np.array([cube[0], cube[1], 0.14])
            if np.linalg.norm(ee - goal) < 0.015:
                self.phase = 1
            return np.append(self._move_toward(goal), 1.0)

        if self.phase == 1:
            # 垂直下降包住方块腰部中心
            goal = np.array([cube[0], cube[1], 0.020])
            if np.linalg.norm(ee - goal) < 0.010:
                self.phase = 2
                self.hold_counter = 0
                self.grasp_xy = np.array([cube[0], cube[1]])
            return np.append(self._move_toward(goal), 1.0)

        if self.phase == 2:
            # 闭合夹爪并稳定夹紧
            gx, gy = self.grasp_xy if self.grasp_xy is not None else (cube[0], cube[1])
            goal = np.array([gx, gy, 0.020])
            self.hold_counter += 1
            if self.hold_counter >= 10:
                self.phase = 3
            return np.append(goal, 0.0)

        if self.phase == 3:
            # 垂直抬高
            gx, gy = self.grasp_xy if self.grasp_xy is not None else (cube[0], cube[1])
            goal = np.array([gx, gy, 0.17])
            if ee[2] >= 0.155:
                self.phase = 4
            return np.append(self._move_toward(goal), 0.0)

        if self.phase == 4:
            # 平移到绿色托盘正上方
            goal = np.array([tray[0], tray[1], 0.17])
            if np.hypot(ee[0] - goal[0], ee[1] - goal[1]) < 0.015:
                self.phase = 5
            return np.append(self._move_toward(goal), 0.0)

        if self.phase == 5:
            # 下降到托盘上方准备释放
            goal = np.array([tray[0], tray[1], 0.058])
            if np.linalg.norm(ee - goal) < 0.015:
                self.phase = 6
                self.hold_counter = 0
            return np.append(self._move_toward(goal), 0.0)

        if self.phase == 6:
            # 松开夹爪
            goal = np.array([tray[0], tray[1], 0.058])
            self.hold_counter += 1
            if self.hold_counter >= 5:
                self.phase = 7
            return np.append(goal, 1.0)

        # Phase 7: 抬起撤离
        goal = np.array([tray[0], tray[1], 0.16])
        return np.append(self._move_toward(goal), 1.0)
