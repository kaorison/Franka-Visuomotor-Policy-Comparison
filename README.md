# 7-DOF Franka Panda 语言条件视觉操作策略对比（BC vs Diffusion Policy vs Flow Matching）

基于 **MuJoCo + Franka Emika Panda (7-DOF) + 6-DOF 雅可比 IK + PyTorch** 的端到端纯视觉（Visuomotor）语言条件操作项目。

机器人**不读取任何物体三维坐标**，仅根据第三视角虚拟相机渲染的 **`96×96` RGB 图像**、**4 维本体感知状态**（末端位姿 + 夹爪开合）以及**语言指令**（`"pick red cube"` / `"pick blue cube"`），通过 **Action Chunking（预测 16 步 / 执行 8 步）** 一次性生成平滑的连续控制序列，精准抓取指定颜色方块并稳稳放入绿色目标托盘。

## 3D 视觉双任务演示（Flow Matching — π₀ 同款动作头）

![Franka Visuomotor Demo](results/franka_visuomotor_demo.gif)

---

## 三大策略同基准对比（240 条示范轨迹，40 局未见初始位置评测）

![Policy Comparison](results/policy_comparison.png)

| 策略算法 | 总成功率 (40 eps) | 红方块 (20 eps) | 蓝方块 (20 eps) | 平均成功步数 | 单次推理延迟 (5070) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BC (MLP + Action Chunking)** | 87.5% (35/40) | 85.0% | 90.0% | 63.7 | 1.81 ms |
| **Diffusion Policy (`v-pred`, DDIM-10)** | 82.5% (33/40) | 75.0% | 90.0% | 63.4 | 38.10 ms |
| **Flow Matching ($\pi_0$ 同款, ODE-10)** | **92.5% (37/40)** | **90.0%** | **95.0%** | 65.2 | 32.39 ms |

### 关键实验发现（Diffusion 参数化消融）
- **为什么 `Flow Matching` 表现最稳、成功率最高（92.5%）**：Rectified Flow 直接拟合从高斯噪声到动作序列的直线速度场 $v = x_1 - x_0$，全程无噪声调度奇异点，且迫使视觉 CNN（SpatialSoftmax）持续依赖图像特征进行精准定位。
- **Diffusion Policy 参数化对比**：
  - `eps-prediction` + Cosine Schedule：末端 `alphas_cumprod` 接近 `1e-7` 易引发 DDIM 数值放大，且高噪声步对视觉 CNN 梯度偏弱；
  - `x0-prediction`：低噪声步网络容易走捷径直接复制带噪输入 `x_noisy`、绕过视觉条件；
  - **`v-prediction` ($v = \sqrt{\bar{\alpha}_t}\varepsilon - \sqrt{1-\bar{\alpha}_t}x_0$)**：彻底消除除零风险并强迫视觉编码器对齐空间坐标，成功率从 0% 一举提升至 **82.5%**（80 epochs）。

---

## 核心技术栈
- **7-DOF Franka Panda + 6-DOF 阻尼最小二乘雅可比 IK**：位置跟踪 + 夹爪垂直朝下姿态约束 + Nullspace 舒适关节回归。
- **共享视觉-语言条件编码器**：轻量 4 层 GroupNorm CNN + **SpatialSoftmax**（提取 32 个 2D 空间关键点坐标）+ 语言指令 Embedding，融合最近 `obs_horizon = 2` 帧观测。
- **三套动作生成头同台公平对照**：
  1. **BC (MLP + Action Chunking)**：直接回归未来 16 步动作序列。
  2. **Diffusion Policy (DDIM-10)**：1D Conditional Temporal U-Net + FiLM 条件调制 + 10 步去噪生成。
  3. **Flow Matching Policy (π₀ 同款, ODE-10)**：Rectified Flow 直线速度场 + 10 步 Euler ODE 积分生成动作。

---

## 项目结构

```text
franka_visuomotor_policy/
├── assets/franka_emika_panda/   # 官方 MuJoCo Menagerie 7-DOF Franka Panda 模型
├── scene_pick_place.xml         # 工作台、红/蓝随机方块、绿色托盘与虚拟 RGB 相机
├── franka_env.py                # 6-DOF 雅可比 IK 控制器、视觉环境与专家状态机
├── collect_demos.py             # 自动采集 240 条带 96x96 RGB 图像的成功示范轨迹
├── models.py                    # SpatialSoftmax 编码器 + BC / Diffusion / Flow Matching
├── train_and_eval.py            # GPU 训练（EMA + bfloat16）+ 40 局严格同种子评测 + 出图录 GIF
├── demo_eval.py                 # 独立 3D 交互演示脚本
└── results/
    ├── franka_visuomotor_demo.gif
    ├── policy_comparison.png
    └── benchmark_results.json
```

---

## 快速运行

```bash
# 1. 采集 240 条双色方块视觉示范轨迹
python collect_demos.py --episodes 240 --img-size 96

# 2. 在 GPU 上训练三套策略并运行 40 局未见场景评测 + 生成图表与 GIF
python train_and_eval.py --epochs 100 --batch-size 64 --eval-episodes 40

# 3. 打开 3D 窗口实时观看策略执行（可选 flow_matching / diffusion / bc_mlp）
python demo_eval.py --policy flow_matching --episodes 4
```
