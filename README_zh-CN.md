# BYOMocap — Build Your Own Mocap

<p align="center">
  <strong>AI 动捕管线：从生成式视频到游戏级 3D 动作</strong>
</p>

<p align="center">
  <img src="assets/byomocap-hero.svg" alt="BYOMocap — Build Your Own Mocap：从生成式视频到游戏级 3D 动作的 AI 动捕管线" width="100%" />
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/aigengame/BYOMocap)](https://github.com/aigengame/BYOMocap/releases)
[![CI](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml/badge.svg)](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml)
[![ComfyUI Full E2E Nodes](https://img.shields.io/badge/ComfyUI-Full%20E2E%20Nodes-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 5.2 LTS](https://img.shields.io/badge/Blender-5.2%20LTS-orange.svg)](https://www.blender.org/)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

[English](README.md) | **简体中文**

---

> **无需动捕服，无需动捕棚，无需真人演员——用专为 3D 视觉设计的虚拟演员 Jet，打造属于你自己的动捕（Build Your Own Mocap）。**

告别千篇一律的现成动作包与高成本棚拍：用**你自选**的 AI 视频模型（`MiniMax-H3`、`Wan` 等）与算力（本地 CUDA 或 Colab）“执导” **Jet**，将提取出的高精度 3D 动作直接重定向至**你自己的游戏角色**（`glTF 2.0`）——稳健贴地、`< 4 mm` 双手持械锁定、60fps 开箱即用。同时内置通用 FBX / Mixamo 重定向器（`scripts/local/retarget_fbx.py`），**打通双源动作闭环：AI 视频负责定制招式，Mixamo 或商业光学动捕 FBX 补齐基础移动与常规动作**，复用同一套 `rig_profile.json`、求解器与 `--anims-out` 导出契约。

原生支持 **双模式运行** 与 **可插拔 3D HMR（3D 人体动作恢复）** 两大正交架构：
- **双模式运行（编排层）**：既支持 **Full ComfyUI E2E 节点图**（第 2–7 步子进程隔离编排），也支持 **独立模块化 CLI**（按需单步调用或重跑），二者共享同一套脚本与 `.mp4` / `.npz` / `.glb` 契约。以开源 33B `MiniMax-H3` + `FlowHMR + WiLoR` 参考工作流为例，已在 Colab L4 上实测跑通单段 I2V（`13m55s`）与两段式 FLF2V + 拼接（`26m01s`）。
- **可插拔 3D HMR（动作恢复层）**：按授权与精度需求自由切换后端，并支持 `--plugin` 扩展——内置 **商用友好（Commercial-friendly，须遵循上游条款）** 的 **`GEM-SOMA`**（`NVIDIA GEM-X + SOMA-X` 单阶段全身+手部，已在 23 GB Colab L4 实测 `~2.3 分钟/条`）与 **研究默认** 的 **`FlowHMR + WiLoR`**（`SPAN SR + FlowHMR + WiLoR` 在 16 GB+ 显存 GPU 约 `2 分钟 L4 / 3.5 分钟 T4`），配合 macOS / Linux / Windows headless `Blender 5.2` 耦合 IK 导出。

## 效果展示：`Jet` → 关键帧锚定视频生成 → 游戏级 3D 动作

### 1. `Jet` — BYOMocap 虚拟动捕演员（`v2` 视觉工程规范）
*不是最终游戏美术角色，而是一套面向生成式视频与单目 3D 视觉模型反向工程的 **“软件化动捕服”**。* 与其直接用披风、盔甲或戴手套的最终角色生成视频（会严重破坏单目深度、手部检出率与武器刚性），**BYOMocap** 将标准虚拟武行演员 **Jet** 与目标游戏角色解耦，从输入端保障下游动作提取的精度上限：

| `Jet` · 35° 主视角标准锚定图 | `Jet` · 三视图参考规范 |
| :---: | :---: |
| ![Jet 35 度标准锚定图](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![Jet 三视图规范](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

| 视觉工程设计特征 | 下游 3D 视觉与重定向收益 |
|---|---|
| **35° 固定斜前机位 + 斜向地面透视网格** | 锁定静态机位几何与地平面参照 → `FlowHMR (--static_camera)` 地面漂移直降 **80%–97%** |
| **墨黑紧身衣 + 10 处青色关节环 + 银色骨盆带** | 避免宽松衣物遮挡，精准锚定肩/肘/腕/膝/踝与骨盆旋转爆发幅度 |
| **高辨识裸手（无手套、无袖口遮挡）** | 配合 1080p SPAN + 3D 腕点 ROI → `WiLoR-mini` 召回率最高达 **100%** 并稳定判别掌心正反握 |
| **双端橙标刚性长棍** | 抑制 AI 视频中的武器弯曲/融化 → 支撑双阶段耦合 IK 实现 **`< 4 mm`** 双手持械锁定 |

完整制作规范与提示词要素详见 [docs/JET_SPEC.md](docs/JET_SPEC.md)。

### 2. 执导 `Jet` — 基于关键帧锚定的慢放动作视频生成
下游 3D 动作提取的精度高度依赖源视频质量。我们首先基于 `Jet` 在严格一致的 35° 固定机位与斜向地面网格上，通过 ImageGen 设计并产出**关键帧锚点**；随后在锁定机位提示词与配置约束下（**`720p+`、原生 `24 fps`、`0.5×` 慢放**）交由视频模型（如开源 33B **MiniMax-H3**）生成原始动作视频，再经无幻觉的 `1080p` SPAN 超分进入 3D 提取。对于平地连贯招式采用**单段 I2V（图生视频）**，对于复杂腾空/多节拍招式采用**两段式 FLF2V（首尾帧生视频）+ 逐帧对齐拼接**（第二段 `drop_seam_frames=1` 去重边界帧）：

- **方案 A — 单段 I2V（`Staff Thrust` 弓步直刺）**：仅需 1 张 ImageGen 起始锚点图 + 分段时间轴提示词（`[0–0.5s]` 蓄势 → `[0.5–1.5s]` 低弓步直刺 → `[1.5–2.2s]` 峰值定格 → `[2.2–3.0s]` 收势），既保证爆发轨迹精准，又不限制自然收势。

| ImageGen 起始锚点图（`I2V` 输入） | 生成的 `0.5×` 慢放核心节拍（`720p @ 24 fps → 1080p SPAN`） |
| :---: | :---: |
| ![弓步直刺起始锚点图](showcase/keyframes/thrust_start_anchor.png) | ![弓步直刺 I2V 核心节拍](showcase/keyframes/thrust_i2v_key_beats.png) |

- **方案 B — 两段式 FLF2V + 无缝拼接（`Leap Slam` 腾空下劈）**：3 张棚拍完全一致的 ImageGen 关键帧分别锚定两段慢放视频（**第一段**：`Key-A → Key-B` 起跳至空中最高点，**第二段**：`Key-B → Key-C` 过顶下劈至落地定格），以 `Key-B` 为共享边界帧去重接缝并平滑拼接。

| `Key-A` · 下蹲起跳（S1 首帧） | `Key-B` · 腾空剪刀跃最高点（S1 尾帧 / S2 首帧） | `Key-C` · 落地重劈（S2 尾帧） |
| :---: | :---: | :---: |
| ![腾空下劈 Key-A 起跳](showcase/keyframes/leap_slam_key_a_launch.png) | ![腾空下劈 Key-B 空中最高点](showcase/keyframes/leap_slam_key_b_apex.png) | ![腾空下劈 Key-C 落地重劈](showcase/keyframes/leap_slam_key_c_impact.png) |

<details>
<summary><strong>展开查看 16 帧无缝拼接质检条（93f 示例素材：S1 → f55 S2 SEAM → S2）</strong></summary>

![腾空下劈 16 帧无缝拼接条](showcase/keyframes/leap_slam_spliced_16f_strip.png)

</details>

完整提示词契约、负向提示词与两段式 FLF2V 拼接配方详见 [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md)。

### 3. 实战案例 — 双源 3D 动作提取与游戏角色重定向
**BYOMocap** 将两类互补的动作源统一收敛到同一套目标角色骨架、`rig_profile.json`、手械耦合 IK 求解器与 `--anims-out` glTF 2.0 导出契约之上：

- **源 A — `Jet` AI 视频（定制核心招式）**：依靠 **Jet** 与关键帧锚定的 `0.5×` 慢放拍摄从源头消除衣物遮挡、机位漂移与道具形变，下游 **可插拔 3D HMR 后端**（商用友好 `GEM-SOMA` 或研究默认 `FlowHMR + WiLoR`）+ 手械耦合 IK 稳定恢复高保真 3D 动作并重定向到任意目标角色。
- **源 B — Mixamo / 光学动捕 FBX（基础移动与翻滚闪避）**：对于标准移动循环与常规闪避动作，`scripts/local/retarget_fbx.py` 将外部 Mixamo / 光学动捕 FBX 批量重定向至**同一个**目标角色，原生集成单手持械锁定、脚底贴地防穿模、无缝循环与 Gate-4 自动化门禁。

#### 3.1 弓步直刺（源 A · `Jet` AI 视频 — 低弓步爆发突刺）
![弓步直刺同屏对比](showcase/videos/hero_thrust.gif)

- 完整视频：[1080p 输入 AI 视频](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_thrust_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_thrust.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_thrust.png) · [GEM-SOMA vs. FlowHMR（2×5 帧）](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)
- 示例姿态数据：[`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz) · [`thrust_gem_soma_canonical_v3.npz`](showcase/data/thrust_gem_soma_canonical_v3.npz)

#### 3.2 腾空下劈（源 A · `Jet` AI 视频 — 空中收腿剪刀跃过顶劈砍）
![腾空下劈同屏对比](showcase/videos/hero_leap_slam.gif)

- 完整视频：[1080p 输入 AI 视频](showcase/videos/input_leap_slam_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_leap_slam_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_leap_slam.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_leap_slam.png) · [GEM-SOMA vs. FlowHMR（2×5 帧）](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)
- 示例姿态数据：[`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz) · [`leap_slam_gem_soma_canonical_v3.npz`](showcase/data/leap_slam_gem_soma_canonical_v3.npz)

#### 3.3 Mixamo 光学动捕基础移动与闪避（源 B · FBX — `Walking` · `Running` · `Dodging`）
![Mixamo 光学动捕移动与闪避三联预览](showcase/videos/hero_mixamo_locomotion.gif)

- 完整视频：[三联同屏对比 MP4（30fps）](showcase/videos/triptych_mixamo_locomotion.mp4) · [行走 Walking（60fps）](showcase/videos/blender_mixamo_walking.mp4) · [奔跑 Running（60fps）](showcase/videos/blender_mixamo_running.mp4) · [翻滚闪避 Dodging（60fps）](showcase/videos/blender_mixamo_dodging.mp4)
- 声明式配方与骨骼映射：[`configs/examples/fbx_locomotion_showcase.json`](configs/examples/fbx_locomotion_showcase.json) · [`configs/source_profiles/mixamo_humanoid.json`](configs/source_profiles/mixamo_humanoid.json)

| 动作（Mixamo 原地 FBX → 60fps 重定向） | 帧数 / 循环接缝误差 | 求解模式 | 最低脚底高度 | 武器锁定误差 (R) | 最大腕折角 (R / L) | 最小胸距 | Gate-4 门禁结果 |
|---|---:|---|---:|---:|---:|---:|---|
| **`walking`（行走）** | `75f` · `0.00 cm` 接缝 | `weapon-carry`（`0°` yaw / `+16°` pitch IK）+ `ground` | `0.2 cm` | **`0.09 cm`** | `30.2° / 25.9°` | `25.0 cm` | **PASS**（`weapon_carry`） |
| **`running`（奔跑）** | `43f` · `0.00 cm` 接缝 | `weapon-carry`（`0°` yaw / `+22°` pitch IK）+ `ground` | `0.2 cm` | **`0.47 cm`** | `32.3° / 20.1°` | `24.6 cm` | **PASS**（`weapon_carry`） |
| **`dodging`（站立前滚翻）** | `143f` · 单次动作 | `weapon-carry`（`hand-follow`）+ `ground` | `0.2 cm` | **`0.00 cm`** | `30.0° / 55.3°`* | `32.0 cm` | **PASS**（内联 `max_wb_deg: 60.0`*） |

> \* `walking` 与 `running` 使用 `retarget_fbx.py` 原生通用的三轴（`carry_yaw_deg` / `carry_pitch_deg` / 刀斧等定向武器可选 `carry_roll_deg`）+ 侧向净空（`carry_min_lateral_m`）单手 IK 持械（相对平滑骨盆朝向），消除徒手摆臂内收导致的长柄武器斜穿胸前问题（水平 `yaw` 极差 `0.0°`）；`dodging` 保持默认 `hand-follow` 随翻滚贴手，并通过单条声明式 `gate4_contract` 覆写（`{"preset": "weapon_carry", "max_wb_deg": 60.0}`）放行徒手左手撑地时的 `55.3°` 背伸（持械右腕保持 `30.0° ≤ 35.0°` 默认 `weapon_carry` 阈值）。
>
> **合规说明**：本仓库**不分发任何原始 Mixamo `.fbx` 文件**。用户请自行从 [Mixamo](https://www.mixamo.com/) 下载对应动作，并在 `configs/examples/fbx_locomotion_showcase.json` 中填入本地 `.fbx` 路径。

<details>
<summary><strong>展开查看源 B 批量重定向与 Gate-4 校验命令（<code>scripts/local/retarget_fbx.py</code>）</strong></summary>

```bash
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --config configs/examples/fbx_locomotion_showcase.json \
  --run-gate4 --strict-gate4 \
  --eval-dir ./mixamo_eval \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb
```

</details>

---

## 端到端管线

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap 双模式端到端管线 — Full ComfyUI E2E 自定义节点（第 2–7 步）与独立模块化 CLI，串联合成视频采集、可插拔 3D HMR（GEM-SOMA 或 FlowHMR + WiLoR）与重定向导出" width="100%" />
</p>

- **双模式编排架构（Full ComfyUI E2E 全管线 + 独立模块化 CLI）**：
  - **模式 A — Full ComfyUI E2E 全管线（第 2–7 步）**：将本仓库直接克隆/软链至 `ComfyUI/custom_nodes/BYOMocap`，即可启用 8 个内置子进程隔离自定义节点（`BYOMocapSaveVideo`、`BYOMocapSpliceVideos`、`BYOMocapSpanSR`、`BYOMocapExtract3D`、`BYOMocapFlowHMR`、`BYOMocapWiLoRHands`、`BYOMocapFuseBodyHands`、`BYOMocapBlenderCoupledIK`），**零额外第三方 ComfyUI 插件依赖**。其中**方案 A 单段 I2V（`13m55s`）**与**方案 B 两段式 FLF2V + 无缝拼接（`26m01s`）**已在 Colab L4（`--fast-disk --cache-none`）实测跑通；[`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json) 提供面向商用友好 3D HMR 提取的 schema 与 CLI 校验工作流（底层 `run_gem_soma_extract.py` + Blender Coupled IK 已在 Colab L4 实测验证；详见 [`workflows/comfyui/`](workflows/comfyui/README.md)）。
  - **模式 B — 独立模块化 CLI（单一事实源）**：所有 ComfyUI 自定义节点均为轻量封装，底层直接调用独立的 CLI 脚本（`scripts/colab/*.py`、`scripts/local/*.py`），通过标准 `.mp4` / `.npz` / `.glb` 契约衔接，脱离 ComfyUI 亦可按需单独调用或灵活组合。
- **可插拔 3D HMR 后端（商用友好 vs. 研究默认）**：Domain 2 经 `scripts/local/run_extract.py`（`ExtractionBackendRegistry` + 原生 `CanonicalMotion v3` 契约，支持 `--plugin` 扩展）统一分发：
  - **商用友好（`--backend gem_soma --commercial-only`）** 使用 NVIDIA GEM-X 和 SOMA-X 0.3.3 提取 77 关节全身动作，无需 SMPL-H、MANO 或 AGPL 依赖。商业使用须遵循 NVIDIA Open Model License、Apache-2.0 和 Meta SAM/DINOv3 条款。两段 Jet 样片的脚踝速度代理指标、手部几何有效性和 Gate-4 结果见[授权审计与基准测试](docs/EXTRACTION_BACKENDS.md)。
  - **研究默认（`--backend flowhmr_wilor`）**：`flowhmr_base` + `--static_camera` + `WiLoR-mini`（直刺端到端漂移 `1.33 cm` / 极差 `1.91 cm`，腾空下劈漂移 `0.13 cm`；未调参腾空稳定性与手腕自然度最佳；上游依赖非商用 SMPL-H / MANO / WiLoR / Ultralytics AGPL）。
- **平地稳态平滑招式（附加 `--also-latest`）**：格挡、起手/收势、待机转换等平地招式可在执行 `scripts/colab/run_flowhmr_extract.py` 时附加 `--also-latest`（复用 FlowHMR 缓存的前序检测与 SAM 特征，仅多花约 `+1.3 s`，全身抖动再降约 `26%`），按动作幅度与顺滑度择优使用。
- **双源动作闭环（AI 视频定制招式 + Mixamo 或商业光学动捕 FBX）**：用第 2–7 步（`retarget_coupled_ik.py`）从 AI 视频生产高辨识度定制招式，用 `scripts/local/retarget_fbx.py` 与声明式 `SourceProfile`（`configs/source_profiles/mixamo_humanoid.json`）批量接入 Mixamo 或商业光学动捕 FBX 补齐基础移动与常规招式——原生支持 30 骨手指重定向、`CTRL-root → DEF-root` 根运动（Root Motion）提取、支撑脚 XY 防滑步锁、徒手 2-Bone 臂部 IK、单手持械与双手耦合 IK。双源共享统一 `ActionRecipe`、`StrategyRegistry`（支持 `--plugin` 扩展）、`RigProfile` 与 `--anims-out` 导出契约，且零 Auto-Rig Pro 运行时依赖。

---

## 姿态遥测图表与量化对比（FlowHMR + WiLoR vs. GVHMR + WiLoR）

| 量化指标（同一 1080p 输入视频同口径对比） | GVHMR (`-s`) + WiLoR | **BYOMocap (`FlowHMR base_static` + WiLoR)** | 提升幅度 |
|---|---:|---:|---|
| **直刺 Thrust** — 原始 SMPL 地面高度漂移（最低脚踝极差） | `9.72 cm` | **`1.91 cm`** | **漂移降低 80%** |
| **直刺 Thrust** — 支撑脚滑步 P95 | `1.04 cm/f` | **`0.52 cm/f`** | **滑步减半** |
| **直刺 Thrust** — 骨盆前冲位移 / 棍尖前探距离 | `18.5 cm` / `2.04 m` | **`28.7 cm` / `2.21 m`** | **前冲 +55%，前探 +17 cm** |
| **直刺 Thrust** — 身棍峰值同步帧 | `f26` vs `f18`（滞后 8 帧） | **`f19` vs `f20`（身棍合一）** | **打击峰值完全同步** |
| **直刺 Thrust** — 全身 / 手腕加速度抖动 RMS | `9.44 / 17.11 mm` | **`7.73 / 14.66 mm`** | **抖动降低 18% / 14%** |
| **直刺 Thrust** — 武器握持锁定误差（R / L） | `0.00 / 0.83 cm` | **`0.00 / 0.39 cm`** | **`< 4 mm` 双手持械锁定** |
| **腾空下劈 Leap Slam** — 落地前后地面高度漂移 | `4.39 cm` | **`0.13 cm`** | **漂移降低 97%** |
| **腾空下劈 Leap Slam** — 过顶手高（相对头顶） | `+31.0 cm` | **`+38.1 cm`** | **完整还原腾空过顶爆发幅度** |

> **手部检测召回率（`544p` 基线 vs. `1080p SPAN + det_imgsz<=1280 + 3D 腕点 ROI`）**：WiLoR-mini 在直刺动作上的右手召回率由 `52.1%` 提升至 **`100.0%`**（`+47.9%`），在腾空下劈上的双手召回率由 `11.8%` 提升至 **`78.5%`**（`+66.7%`），且无伪造手指畸变（零幻觉）。

| 原始 3D 骨架提取结果（FlowHMR + WiLoR，重定向前）— 弓步直刺 | 原始 3D 骨架提取结果（FlowHMR + WiLoR，重定向前）— 腾空下劈 |
| :---: | :---: |
| ![弓步直刺原始 3D 骨架提取结果](showcase/charts/pose3d_skeleton_thrust.png) | ![腾空下劈原始 3D 骨架提取结果](showcase/charts/pose3d_skeleton_leap_slam.png) |

| 弓步直刺姿态遥测曲线（FlowHMR vs. GVHMR） | 腾空下劈姿态遥测曲线（FlowHMR vs. GVHMR） |
| :---: | :---: |
| ![弓步直刺姿态遥测曲线](showcase/charts/telemetry_thrust_ab.png) | ![腾空下劈姿态遥测曲线](showcase/charts/telemetry_leap_slam_ab.png) |

### 商用友好 vs. 研究默认（`gem_soma` vs. `flowhmr_wilor`，Colab L4 实测）

下表记录 Colab L4 上的历史测试，提取阶段使用 20 关节数据，Gate-4 使用 BYORig64 角色。复现[当前 22 关节样例和历史评分卡](docs/EXTRACTION_BACKENDS.md#4-empirical-ab-benchmark-flowhmr_wilor-vs-gem_soma-on-jet-1080p-clips)所需的输入不同。

漂移（`floor_drift_cm`）按每帧较低一侧的脚踝高度计算，取起止时段中位数之差的绝对值。上文的 1.91 cm 指全程高度极差（`floor_span_cm`）。脚踝速度代理指标取每个帧间隔内较慢一侧脚踝的水平速度，再计算所有间隔的第 95 百分位数，不判断脚是否着地。手部有效率按帧统计，GEM-SOMA 采用手部几何有效性，WiLoR 采用检测置信度 `hand_conf > 0.5`。

| 后端 | 授权层级 | 直刺 漂移 / 脚踝速度 P95 / 加速度 | 直刺 握持锁定 R/L | 腾空下劈 漂移 / 脚踝速度 P95 | 腾空下劈 手部有效率 L/R | 未调参 Gate-4 与权衡 |
|---|---|---|---|---|---|---|
| **`gem_soma`**（`somaskel77`） | **`commercial_clean`** *（遵循 NVIDIA Open Model + Meta SAM/DINOv3 条款）* | `1.65 cm` / **`10.44 cm/s (-16.8%)`** / `9.22 m/s²` | **`0.00 / 0.26 cm`** | `7.64 cm` / **`26.33 cm/s (-30.7%)`** | **`100.0% / 100.0%`** | 商业游戏发行（`--backend gem_soma --commercial-only`；未调参直刺胸距 `7.2 cm` 及腾空右腕 `85.3°` / 脚底 `-3.8 cm` 未过 Gate-4 G2，需按条微调） |
| **`flowhmr_wilor`**（`smplh`） | `research_noncommercial` | **`1.33 cm`** / `12.55 cm/s` / **`4.61 m/s²`** | `0.00 / 0.33 cm` | **`0.13 cm`** / `37.98 cm/s` | `58.1% / 65.6%` | 研究/原型默认：纯 3D 腾空下劈 Gate-4 **PASS**；直刺手腕略超 `4°` |

> **基于实测固化的管线优化（[Issue #36](https://github.com/aigengame/BYOMocap/issues/36) & [Issue #42](https://github.com/aigengame/BYOMocap/issues/42)，[§5](docs/EXTRACTION_BACKENDS.md#5-issue-36-live-22-e2e-optimization-benchmark--promoted-defaults) & [§6](docs/EXTRACTION_BACKENDS.md#6-issue-42--22-bone-topology-testrig54--byorig64-superset-parity--clavicle_mode-22-e2e-benchmark)）**：
> - **速度自适应零相位去噪（`denoise_mode: "adaptive"`）**：已直接提升为默认去噪模式（`DEFAULT_DENOISE_MODE = "adaptive"` 与 `configs/examples/thrust_leap_slam*.json`）——在 24 fps `flowhmr_wilor` 与 30 fps `gem_soma` 上同时将低速髋部抖动降低 **`23–71%`** 并提升爆发段右手腕峰值速度保留率 **`+7.1 ~ +13.7 pp`**（仍支持显式指定 `"fixed"`）。
> - **原生足部接触门控接地（`use_foot_contact_grounding: true`）**：已固化至 `gem_soma` 腾空下劈示例配方——真机 Colab L4 导出的 `GEM-X` `foot_contact_prob` 结合 Domain 3 C1 离地高度门控（`[0.05 m, 0.11 m]`），在完整保留 **`+22.0 cm`** 腾空顶点高度的同时将 #42 对齐前测试骨架纯 3D `min_sole_cm` 由 `-4.9 cm`（未通过）提升至 **`+0.2 cm`（Gate-4 PASS）**；全程贴地弓步直刺（`Thrust`）按实测最优继续保持 `plant_both_feet: true`（`+0.2 cm`）。
> - **独立 2D 武器轴先验、`SourceCam` 叠画质检与声明式 `anchor_mode`**：`extract_weapon_prior.py` 将 `gem_soma` 过顶劈砍仰角由 `39.5°` 恢复至 **`87.2°`**；随仓 `showcase/data/*_gem_soma_canonical_v3.npz` 已内置真机 Colab L4 `cam_*` 参数，传入 `--source-video` 即可开箱支持对齐原视频机位的 `SourceCam` 叠画质检；`ActionRecipe["anchor_mode"]`（`weapon-2hand` 专用，`wrist_r` / `wrist_midpoint` / `chest_arc` / `chest_guard`）支持数据驱动按骨架/动作选配武器锚点（例如在启用 `adaptive` 去噪的 64 骨展示骨架直刺上，`"wrist_midpoint"` 可在零后端特判下将 `gem_soma` 胸距由 `7.1 cm` 提升至 **`23.4 cm`**、左腕弯角由 `58.2°` 降至 **`25.2°`**）。
> - **22 骨 `CanonicalMotion v3`、`TestRig54 ⊆ BYORig64` 超集对齐与声明式 `clavicle_mode`（[§6 实测基准](docs/EXTRACTION_BACKENDS.md#6-issue-42--22-bone-topology-testrig54--byorig64-superset-parity--clavicle_mode-22-e2e-benchmark)）**：`flowhmr_wilor` 与 Colab L4 真机刷新后的 `gem_soma` 统一强制输出 22 骨人形拓扑（含 `clavicle.L/R`，与 `BYORig` / FBX 对齐），内置 MIT 程序化测试骨架（`TestRig54`，已在 [Issue #63](https://github.com/aigengame/BYOMocap/issues/63) 升级为 45° A-pose 配 ~8.5° 肘后微屈）已按严格子集契约对齐生产级 `BYORig64`（`DEF-weapon_root -> DEF-spine.001`、`MCH-grip.L/R` 滑轨限位、`BYORig64` 肢体 roll 极性、Pure-LBS）。声明式 `ActionRecipe["clavicle_mode"]`（`rig_auto` | `ik_elevate` | `source_2dof`，双求解器共享并自动对 `RigProfile["clavicle_auto_bones"]` 静音与反补偿）实现零后端特判的数据驱动锁骨控制——例如在 Issue #42 §6 基准测试中，无扭转 `"source_2dof"` 使对齐后 `TestRig54` `flowhmr_wilor` 直刺由未通过转为 Gate-4 **PASS**（`22.1°/26.5°`），将 `BYORig64` `flowhmr_wilor` 直刺滑脱由 `0.33 cm` 降至 **`0.00 cm`**、右腕弯角由 `37.2°` 降至 **`31.9°`**，并将 `BYORig64` 纯 3D `gem_soma` 腾空下劈左腕弯角由 `20.9°` 降至 **`8.8°`**；`"ik_elevate"` 则将过顶 `BYORig64` `flowhmr_wilor` 腾空下劈握持误差由 `12.90 cm` 压回 **`1.06 cm`**。

---

## 为什么选择 BYOMocap？

基于开源 3D 视觉工具链，BYOMocap 以三大正交支柱（**专属虚拟动捕演员 `Jet`** × **自选生成式视频模型与算力** × **自有角色骨骼与引擎**）解耦动捕全流程，为独立游戏开发者与技术美术打造 **“无需真人演员、无棚拍、可直接进引擎”** 的专属动捕工作流（Your Own Mocap）：

| 维度 | 传统真人动捕方案 | 常规单目视频转 FK 流程 | **BYOMocap 架构方案** |
|---|---|---|---|
| **素材来源与编排** | 需要真人演员、机位与拍摄场地 | 依赖已有实拍视频素材 | **双模式 ComfyUI E2E 与模块化 CLI**：虚拟动捕演员 **Jet**（`v2`）+ 可插拔 `0.5×` 慢放 AI 视频（默认开源 33B `MiniMax-H3`，可换 `Wan` 等）+ 流式 1080p SPAN 超分 |
| **3D HMR（动作恢复）** | 光学/惯性硬件或多机位标定 | 常规单目恢复在腾空/低弓步易出现地面高度漂移 | **可插拔 3D HMR 后端**：声明为 `commercial_clean` 的 **`GEM-SOMA`**（`SOMA-77` 全身单阶段恢复；实测样本上逐帧间隔慢侧脚踝 P95 水平速度代理较 `FlowHMR` 降 `17%–31%`，几何有效手部 `100%`）或研究默认 **`FlowHMR (base_static)`**（地面漂移较 `GVHMR` 降 `80%`、可选 `--also-latest` 约 `+1.3 s` 抖动再降 `26%`） |
| **手部精度** | 专用动捕手套 | 遮挡或高速运动下手部常缺失或朝向翻转 | **双路径手部恢复**：`GEM-SOMA` 原生 `SOMA-77` 全身含手（实测样本二值几何校验 `100%` 有效、零 MANO），或 `FlowHMR` 配合 **`WiLoR-mini (<=1280 + 3D 腕点 ROI)`**（以检测置信度 `hand_conf > 0.5` 计有效率，并经世界水平朝向圆均值对齐融合） |
| **重定向与质检** | 依赖动画师在 DCC 软件中逐帧手动清理（Mocap Cleanup） | 直接 FK 拷贝易出现滑步、穿模或双手脱械 | **双阶段手械耦合 IK**（解析 2-Bone 臂/腿 + 武器轨迹锁定）+ **自动化生物力学与动作契约门禁（Gate-4）** |
| **成本与平台** | 需专业棚拍设备 | 常绑定固定本地显卡或单一操作系统 | **不限算力平台（compute-agnostic）、低门槛**：`16 GB+` CUDA / Colab GPU（`SPAN + FlowHMR + WiLoR` 约 `2 分钟 L4 / 3.5 分钟 T4`；`GEM-SOMA` 在 23 GB L4 实测约 `2.3 分钟`）+ 跨平台 headless Blender → 网格/动画解耦 glTF 2.0 |

---

## 快速开始

> **关于模型权重与第三方资产**：本仓库不包含任何第三方模型权重、人体模型 `.npz` 或演示角色 `.blend` 网格。请按 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) 按所选 3D HMR 后端准备上游资产：**`gem_soma`（商用友好）**下载公开的 `nvidia/GEM-X` 权重（内置 DINOv3 主干与 `ViTPose`）、`nvidia/SOMA-X@v0.3.3` 资产及 OpenMMLab `YOLOX-X HumanArt ONNX`——**零 SMPL-H / MANO / AGPL，无需受限 HF Token**（商业使用须遵循 NVIDIA Open Model、Apache-2.0 及 Meta SAM / DINOv3 条款）；**`flowhmr_wilor`（研究默认）**需准备 `AMASS SMPL-H / MANO`、需申请授权的 Meta `SAM 3D Body`、`FlowHMR`、`YOLO26m` 与 `WiLoR-mini`（视频生成侧按需搭配 `ComfyUI`、`2xNomosUni SPAN` 与开源 `Comfy-Org/MiniMax-H3` 或自选视频模型）。

### 模式 A — Full ComfyUI E2E 全管线（单图一站式，第 2–7 步）

在同一个 ComfyUI 工作流节点图中，从虚拟动捕演员 `Jet` 的参考图一站式跑通至引擎解耦 `.glb`：

```bash
# 1. 直接将 BYOMocap 安装为 ComfyUI 自定义节点包（零额外第三方视频插件依赖）
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/aigengame/BYOMocap.git

# 2. 复制标准虚拟动捕演员 Jet 的锚定参考图到 ComfyUI/input/
cp BYOMocap/showcase/actor_ref/proxy_actor_v2_35deg_master.png /path/to/ComfyUI/input/

# 3. 使用 ComfyUI 自身虚拟环境启动 ComfyUI（24 GB 显存 / 52 GB 内存环境如 Colab L4 务必加 --fast-disk --cache-none）
cd /path/to/ComfyUI && /path/to/comfyui-venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none
```

- **方案 A — 单段 I2V（第 2–7 步，如弓步直刺）**：提交 [`workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json)（Colab L4 单次 prompt 实测 `13m55s` 通过；默认 `blend_in="AUTO_TEST_RIG"` 使用内置 MIT 极简程序化测试骨架，正式生产替换为已标定的角色 `.blend` 时请同步切换其对应的 `rig_profile` 以完成完整 `G2` 生物力学校验）。
- **方案 B — 两段式 FLF2V + 无缝拼接（第 2–7 步，如腾空下劈）**：复制 `showcase/keyframes/leap_slam_key_{a_launch,b_apex,c_impact}.png` 到 `ComfyUI/input/`，提交 [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json)（Colab L4 单次 prompt 实测 `26m01s` 通过，拼接为 `128f`、地面漂移 `1.03 cm`，在测试骨架上 `G3_weapon_lock PASS` `0.00/0.00 cm`；正式生产替换为已标定角色 `.blend` 时请同步切换其对应的 `rig_profile` 完成 `G2` 生物力学校验；`configs/examples/thrust_leap_slam.json` 已为腾空下劈配置 `vertical_cleave` `Gate4Contract`，完整解码参数见 [`workflows/comfyui/README.md`](workflows/comfyui/README.md)）。
- **下游第 3–7 步（接入任意视频模型/素材）**：提交 [`workflows/comfyui/byomocap_steps3_to_7_api.json`](workflows/comfyui/byomocap_steps3_to_7_api.json)（`flowhmr_wilor`）或 [`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json)（`gem_soma`，`--commercial-only`），接入任意 `720p+` 慢放视频。
- **Colab L4 自动化端到端校验脚本**：使用 `scripts/colab/run_comfyui_e2e_verify.py`（支持 `--mode single_i2v` 与 `--mode flf2v_2stage`，参数见 `--help`）可一键完成环境配置、`--fast-disk --cache-none` 启动、提交完整工作流、Gate-4 评分输出与产物打包。8 个自定义节点的完整参数与独立 `python_exe` / `blender_exe` 隔离说明见 [`workflows/comfyui/README.md`](workflows/comfyui/README.md)。

---

### 模式 B — 独立模块化 CLI（按步灵活组合，第 1–7 步）

上方每个 ComfyUI 自定义节点底层均调用以下独立命令行脚本（CLI），可脱离 ComfyUI 按需单独运行任意阶段（本地与 Colab 统一使用 `uv`，Colab 与本地的唯一差异仅在于挂载 Google Drive 缓存模型）：

#### 1. 配置运行环境与准备模型（ComfyUI、视频模型与 3D 视觉权重）
1. **编排框架与视频生成模型**：在独立虚拟环境（`/path/to/comfyui-venv`）中安装 [ComfyUI](https://github.com/comfyanonymous/ComfyUI)，将 `2xNomosUni_span_multijpg_ldl.safetensors` 放入 `ComfyUI/models/upscale_models/`，并下载开源 [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)（24 GB 显存选 `INT8_CONVROT`）或其它任意 `720p+` I2V / FLF2V 模型（见 [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md)）。
2. **Python 虚拟环境（`uv`）与 Blender**：安装 [uv](https://docs.astral.sh/uv/)（`curl -LsSf https://astral.sh/uv/install.sh | sh`）、`ffmpeg` 与 **Blender 5.2 LTS**（已在 `5.2.1 LTS` 实测；第 7 步运行在 Blender 自带嵌入式 Python `bpy` 中），随后同步锁定的 Python 依赖：
```bash
git clone https://github.com/aigengame/BYOMocap.git && cd BYOMocap

# 核心跨平台 CLI 与单测环境（零 GPU / 零 torch；CI 在 Linux & Windows 验证 Python 3.12，Ruff 持续守卫 py310 语法）
uv sync
# 可选本地无头 Blender 5.2+ 双源集成烟雾测试（若 Blender 不在 PATH 中可设置 BLENDER_BIN）：
# BYOMOCAP_RUN_BLENDER_TESTS=1 uv run --no-sync pytest -v tests/test_blender_integration.py

# 方案 A — 商用友好 GEM-SOMA GPU 依赖（零 SMPL-H / MANO / WiLoR / Ultralytics AGPL；
# 上游 NVlabs/GEM-X 要求 PyTorch 2.x 中的 2.10 及以上版本）：
uv pip install --python .venv --torch-backend=auto "torch>=2.10,<3.0" "torchvision>=0.25,<1.0" "huggingface_hub>=1.31.0,<3.0"

# 方案 B — 研究默认 FlowHMR + WiLoR-mini GPU 依赖（拉取 AGPL ultralytics 与 CC-BY-NC-ND wilor-mini）：
# uv sync --extra gpu --no-install-package torch --no-install-package torchvision
# uv pip install --python .venv --torch-backend=auto "torch>=2.5" "torchvision>=0.20"
# uv pip install --python .venv --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"
```
   并按所选 3D HMR 后端获取模型权重（商用友好 `gem_soma` 需公开 `nvidia/GEM-X` + `SOMA-X@v0.3.3` + `YOLOX-X HumanArt ONNX`，研究默认 `flowhmr_wilor` 需 `AMASS SMPL-H / MANO` + `SAM 3D Body` + `FlowHMR` + `YOLO26m`）。本地 GPU 与 Colab Drive 路径详见 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md)。
3. **如使用 Colab 部署 — 将下游 3D HMR 与 SPAN SR 模型一次性缓存至个人 Google Drive（可选，零 GPU 额度）**：
```bash
# 仅在 Colab 挂载 Google Drive 后需要（本地 GPU 部署跳过此步）：
# 默认缓存 FlowHMR + SPAN SR；传 --backend gem_soma 仅缓存商用友好 GEM-SOMA + SPAN SR（无需 HF_TOKEN / SMPL-H）；传 --backend all 缓存全部
uv run --no-sync python scripts/colab/cache_models_to_drive.py \
  --drive-root /content/drive/MyDrive/byomocap
```

#### 2. AI 慢放动作视频生成（独立 MiniMax-H3 CLI 或其它任意视频模型）
- **快速试跑（零视频生成成本）**：完成第 1 步对应后端的 GPU 依赖安装（`gem_soma` 选方案 A，`flowhmr_wilor` 选方案 B）后，可直接使用内置 1080p 示例 [`showcase/videos/input_thrust_1080p.mp4`](showcase/videos/input_thrust_1080p.mp4)，直接跳至 **第 4 步**。
- **方案 A — 单段 I2V（独立 MiniMax-H3 CLI）**（`1280×704 @ 24 fps`，`0.5×` 慢放；若 ComfyUI 尚未在 `:8188` 监听，通过 `--comfy-python` 指定其虚拟环境以自动拉起）：
```bash
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/thrust_start_anchor.png \
  --prompt "Locked static 35-degree oblique studio camera, 0.5x slow-motion martial arts straight two-handed staff thrust, full body inside frame, zero motion blur." \
  --out-mp4 input_720p_slow.mp4 \
  --width 1280 --height 704 --length 73 --steps 20 --seed 42
```
- **方案 B — 两段式 FLF2V + 无缝拼接（腾空下劈）**：
```bash
# 第一段（Key-A -> Key-B）与第二段（Key-B -> Key-C）
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_a_launch.png \
  --end-image showcase/keyframes/leap_slam_key_b_apex.png \
  --prompt "<第一段起跳至腾空最高点提示词>" --out-mp4 seg1.mp4 --length 57 --seed 42
uv run --no-sync python scripts/colab/run_minimax_h3_video.py \
  --comfy-python /path/to/comfyui-venv/bin/python \
  --start-image showcase/keyframes/leap_slam_key_b_apex.png \
  --end-image showcase/keyframes/leap_slam_key_c_impact.png \
  --prompt "<第二段最高点下劈至落地提示词>" --out-mp4 seg2.mp4 --length 41 --seed 43

# 逐帧对齐拼接（frame-accurate，自动去掉第二段首帧重复的 Key-B）
uv run --no-sync python scripts/local/splice_video_segments.py \
  --videos seg1.mp4 seg2.mp4 --out input_720p_slow.mp4 --drop-seam-frames 1
```
  提示词契约与其它候选视频模型（`Wan 2.1/2.2`、`Kling`、`Seedance`、`Veo`、`HunyuanVideo`、`LTX-Video`）详见 [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md)。

#### 3. 720p 慢放视频 1080p 无幻觉超分（`2xNomosUni SPAN`）
```bash
uv run --no-sync python scripts/colab/run_span_sr_1080p.py \
  --video input_720p_slow.mp4 \
  --out clip_1080p.mp4
```

#### 4. 3D 动作恢复（HMR，可插拔 CLI：商用友好 `gem_soma` 或研究默认 `flowhmr_wilor`）
```bash
# 方案 A（商用友好 — 单阶段 77 关节 SOMA 全身+手部，零 SMPL/MANO/AGPL，跳过第 5–6 步）：
uv run --no-sync python scripts/local/run_extract.py \
  --backend gem_soma --commercial-only \
  --video clip_1080p.mp4 --out-dir outputs/gem_soma --tag my_thrust

# 方案 B（研究默认 — FlowHMR 全身 + WiLoR 手部，爆发力武术/腾空动作）：
# 本地 GPU：传入 --smplh-npz /path/to/smplh/neutral/model.npz（并设置环境变量 HF_TOKEN）
# Colab：改为传入 --drive-root /content/drive/MyDrive/byomocap
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_thrust \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz

# 平地稳态平滑招式（同时导出 flowhmr_latest，额外耗时约 +1.3 s 以便择优）：
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --also-latest \
  --out-dir . \
  --smplh-npz /path/to/smplh/neutral/model.npz
```

#### 5. WiLoR-mini（`1280 + 3D 腕点 ROI`）高召回手部姿态提取
```bash
uv run --no-sync python scripts/local/extract_wilor_hands.py \
  --video clip_1080p.mp4 \
  --gvhmr-npz my_thrust_flowhmr_base_static_fk.npz \
  --out-npz my_thrust_wilor.npz \
  --out-qc my_thrust_wilor_qc.png \
  --det-imgsz auto --det-imgsz-max 1280 --wrist-roi fallback
```

#### 6. FlowHMR 全身 + WiLoR 手部融合（基于圆均值的世界水平朝向对齐）
```bash
uv run --no-sync python scripts/local/fuse_body_hands.py \
  --body-npz my_thrust_flowhmr_base_static_fk.npz \
  --hands-npz my_thrust_wilor.npz \
  --out-npz my_thrust_fullbody.npz
```

#### 7. headless Blender 手械耦合 IK 重定向、自动门禁与网格/动画解耦 glTF 2.0（GLB）导出
```bash
# 还没有绑定角色 .blend？可先用 MIT 协议程序化脚本生成测试骨架：
# blender -b --factory-startup --python-exit-code 1 --python scripts/local/generate_test_rig.py -- --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json --out test_rig.blend

# 推荐 SSOT 导出模式：仅导出纯骨骼动画库 .glb（0 网格、纯 DEF-* NLA 轨道，按场景配置帧率导出，默认 60fps），
# 不重复导出由 BYORig 维护的角色网格；如需同时导出模型与动画，改用 --export-glb-dir。
# 传入 --strict-gate4 可在任意动作未过 Gate-4 时于写出 .glb/.blend 之前失败中止。
# （生产级 64 骨 BYORig 骨架请改用 BYORig 自动产出的 rig_profile.json 或 biped_byorig_staff.example.json。）
# （仓库内置长兵示例配方依赖 --plugin scripts/examples/polearm_combat_plugin.py 提供的 polearm:* 策略与姿态修饰器。）
#
# 方案 B（第 4–6 步 FlowHMR + WiLoR 路径 — `staff_light_thrust` 已在 TestRig54 上验证通过 --strict-gate4）：
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam.json \
  --action-filter staff_light_thrust \
  --npz-override my_thrust_fullbody.npz \
  --blend-out output_animated.blend \
  --save \
  --strict-gate4 \
  --anims-out ./exported_glbs/anim_hero_combat.glb

# 方案 A（第 4 步 GEM-SOMA 路径，已跳过第 5–6 步）：
# 注意：GEM-SOMA 示例配方与 FlowHMR Leap Slam 面向完整 BYORig64 生产骨架调优，在简化程序化 TestRig54 上会触发
# G2 腕弯门禁；在 TestRig54 上试跑时请省略 --strict-gate4，或替换为完整 BYORig64 .blend 及对应 RigProfile。
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam_gem_soma.json \
  --action-filter staff_light_thrust_gemsoma \
  --npz-override outputs/gem_soma/my_thrust_gem_soma_canonical_v3.npz \
  --blend-out output_animated_gemsoma.blend \
  --save \
  --anims-out ./exported_glbs/anim_hero_combat_gemsoma.glb
```

#### 7b（可选）. 通用 FBX / Mixamo 双源动作重定向（补齐基础移动与常规招式）
```bash
# 单条 FBX 模式：通过 CLI 参数指定 --arm-mode fk|ik-hand|weapon-carry|weapon-2hand、
# --finger-mode retarget|preset、--root-motion in-place|root-xy|root-xyz|hips 与 --foot-ik none|ground|plant-lock：
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/rig_profiles/biped_byorig.json \
  --fbx path/to/walking_forward.fbx \
  --action-name walk_fwd \
  --arm-mode fk --finger-mode retarget --root-motion root-xy --foot-ik plant-lock \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb

# 批量 JSON 配方模式（在配方中按条配置模式与本地 .fbx 路径，参考 configs/examples/fbx_locomotion_combat.example.json；传 --strict-gate4 启门禁阻断）：
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config path/to/your_fbx_recipe.json \
  --strict-gate4 \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## 下游引擎契约（推荐 `BYORig` + Godot 4 对接规范）

为遵循 **SSOT（单一事实来源）** 原则、让每条管线仅负责一类资产，推荐在与 **[BYORig](https://github.com/aigengame/BYORig)** 和 Godot 4 配合时将静态/绑定几何体与动作库分离（此分工面向 `BYORig` + Godot 4 推荐工作流；Mixamo、Rigify、Unreal 或 Unity 用户可按需灵活调整）：

| 管线 / 层级 | 唯一职责（SSOT） | 推荐交付物（`snake_case`） |
|---|---|---|
| **[BYORig](https://github.com/aigengame/BYORig)** | 角色/生物网格、PBR 材质、`DEF-*` 骨架、独立武器与道具 | `chr_<name>_base.glb`、`wpn_<name>.glb`、`--rig-profile` JSON |
| **BYOMocap**（本仓库） | 视频→3D 动捕提取、FBX / Mixamo 重定向、手械耦合 IK、纯骨骼动作库（默认 60 FPS） | `anim_<name>_<set>.glb`（经 `--anims-out`，`0` 网格） |
| **游戏引擎（Godot 4）** | 场景组装、`BoneAttachment3D` 武器挂载、`AnimationPlayer` / `AnimationTree` | 将 `anim_*.glb` 导入为独立 `AnimationLibrary`（`.res`） |

### Godot 4 `AnimationLibrary` 导入规范
- **设为 `Animation Library`（`.res`）**：在 Godot 4 导入面板将 `anim_*.glb` 的 `Import As` 设为 **`Animation Library`**（`importer="animation_library"`，`animation/fps=60`），单独产出 `.res` 动作库；后续迭代招式无需重新导入 `chr_*_base.glb`。
- **同源骨架导出务必关闭 `SkeletonProfileHumanoid` 重定向**：`BYOMocap` 已在 Blender 端完成面向目标 `DEF-*` 骨架的闭环 IK 重定向。若在 Godot 端再次开启 56 骨 `SkeletonProfileHumanoid`，引擎会重写主链骨骼 Rest 空间，而辅助扭转/补形骨及 6-DOF 武器骨（`DEF-weapon_root`）均不在标准 56 骨映射内，极易引发手臂扭曲或武器偏移（例如 `BYORig` 64 骨 Pure-LBS 生产骨架中的 `DEF-forearm_twist.01/.02`、`DEF-upper_arm_twist.01`、`DEF-shoulder_helper`、`DEF-elbow_helper`；本仓库 `generate_test_rig.py` 生成的 54 骨冒烟验证骨架不含此类辅助骨）。同源动作请直连 `AnimationLibrary`，`BoneMap` / `SkeletonProfileHumanoid` 仅作接入第三方通用动作时的可选兼容方案。
- **导出模式**：`--anims-out <file.glb>`（推荐 CLI 模式）仅导出纯动画 `.glb`，与 `--export-glb-dir <dir>` 互斥；`--export-glb-dir <dir>`（ComfyUI 节点 `BYOMocapBlenderCoupledIK` 同样采用）导出 `character_model.glb` 与 `character_anims.glb`，并支持在 `--rig-profile` JSON（可由 `BYORig` 生成或基于 `configs/rig_profiles/*.json` 改造）中通过可选字段 `"export_names": {"model": ..., "anims": ...}` 指定单层文件名（详见 [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md)）。

---

## 演进路线
- [x] **ComfyUI 上游视频工作流（第 2–3 步）**：通用慢放视频节点接线契约（model-agnostic）+ `2xNomosUni SPAN` 1080p 无幻觉超分（[`workflows/comfyui/`](workflows/comfyui/README.md)）。
- [x] **全链路 ComfyUI Custom Nodes 封装（第 2–7 步）**：双模式子进程隔离自定义节点（`comfyui_nodes/`）+ 开源 33B MiniMax-H3 Colab L4 单次 prompt 实测全链路工作流（[`workflows/comfyui/README.md`](workflows/comfyui/README.md)）。
- [x] **双源动作闭环（AI 视频定制招式 + Mixamo 或商业光学动捕 FBX）**：项目无关的 headless 批量重定向器 `scripts/local/retarget_fbx.py` + 声明式 `configs/source_profiles/mixamo_humanoid.json`，补齐 30 骨手指、Root Motion、支撑脚 XY 防滑步锁与徒手/持械 IK（[`docs/RETARGET_AND_IK.md`](docs/RETARGET_AND_IK.md)）。
- [x] **可插拔 3D HMR 后端与商用友好路径**：解耦的 `ExtractionBackendRegistry` + `CanonicalMotion v3` 契约，集成 Colab L4 实测通过的 `GEM-SOMA`（NVIDIA `GEM-X` + `SOMA-X 0.3.3`，零 SMPL/MANO/AGPL）、`BYOMocapExtract3D` ComfyUI 节点与跨帧率归一化 A/B 基准（[`docs/EXTRACTION_BACKENDS.md`](docs/EXTRACTION_BACKENDS.md)）。
- [x] **纯标准库契约 SSOT 与通用/示例边界解耦**：纯标准库冻结 `@dataclass` 契约 SSOT（`scripts/local/contract_schemas.py`）、三类数值变更边界（全仓 AST 零裸魔数与核心→示例边界守卫）、通用策略/骨架模板与长兵 `--plugin` 示例彻底分离，以及 45° A-pose `TestRig54`（[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#4-pure-stdlib-contract-ssot-numeric-change-boundaries--pre-v10-breaking-changes)）。
- [ ] **更多目标骨骼绑定配置（Rig Profiles）**：在已实测验证的 `CTRL+DEF` / BYORig 骨架之外，补齐原生 Auto-Rig Pro、Rigify、Unreal Mannequin（UE5）与 Unity Humanoid 的全求解器实测配置。

---

## 详细文档
- [架构原理与 A/B 实证数据](docs/ARCHITECTURE.md)
- [可插拔 3D 提取后端与商业授权审计](docs/EXTRACTION_BACKENDS.md)
- [环境配置与模型获取指南（第 1 步）](docs/MODEL_DOWNLOADS.md)
- [AI 慢放动作视频生成指南（第 2 步 — ComfyUI 编排）](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI 编排工作流说明](workflows/comfyui/README.md)
- [Jet — 虚拟动捕演员 v2 视觉参考规范](docs/JET_SPEC.md)
- [双阶段手械耦合 IK 与骨骼绑定配置（Rig Profiles）适配](docs/RETARGET_AND_IK.md)
- [第三方开源与数据许可声明](THIRD_PARTY_LICENSES.md)

## 开源许可
本项目代码、配置与文档遵循 [MIT License](LICENSE)。所有上游模型与人体模型文件均遵循其各自原项目许可，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
