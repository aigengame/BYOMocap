# BYOMocap — Build Your Own Mocap

<p align="center">
  <strong>开源 AI 动捕管线：从生成式视频到游戏级 3D 动作 —— 8 GB 消费级显卡分钟级全链路跑通</strong>
</p>

<p align="center">
  <a href="https://aigengame.xyz/zh/byomocap/">
    <img src="assets/byomocap-hero.svg" alt="BYOMocap — 开源 AI 动作捕捉管线：8 GB 本地 CUDA 生成式视频（MiniMax-H3 / tela）到商用友好 3D 动作恢复（GEM-SOMA）与 Blender glTF 2.0 游戏动画" width="100%" />
  </a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/aigengame/BYOMocap)](https://github.com/aigengame/BYOMocap/releases)
[![CI](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml/badge.svg)](https://github.com/aigengame/BYOMocap/actions/workflows/ci.yml)
[![8 GB+ Local CUDA Ready](https://img.shields.io/badge/Local%20CUDA-8%20GB%2B%20E2E%20Verified-10B981.svg)](docs/CLI_PIPELINE.md)
[![ComfyUI Full E2E Nodes](https://img.shields.io/badge/ComfyUI-Full%20E2E%20Nodes-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 5.2 LTS](https://img.shields.io/badge/Blender-5.2%20LTS-orange.svg)](https://www.blender.org/)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

[English](README.md) | **简体中文** | **[官网与 3D 展示](https://aigengame.xyz/zh/byomocap/)** | **[8 GB 本地 CLI 指南](docs/CLI_PIPELINE.md)**

---

> **无需动捕服，无需动捕棚，无需真人演员——用专为 3D 视觉设计的虚拟演员 Jet，在 8 GB 消费级显卡上，5 分钟内跑通单段 I2V，打造属于你自己的动捕（Build Your Own Mocap）**

告别千篇一律的现成动作包与高成本棚拍：无论是 **单张首帧（I2V）**、**三帧锚定（两段式 FLF2V）**，还是**任意外部真人视频或合成 3D Previs（Ref2VA 动作迁移）**，你都可以用自选的 AI 视频模型（`MiniMax-H3` 搭配 `tela` 或 `ComfyUI`、`Wan` 等）与算力（`8 GB+ 本地 CUDA` 或 `Colab`）“执导”虚拟动捕演员 **Jet**，并将干净的 3D 动作直接重定向至**你自己的游戏角色**（`glTF 2.0`）——稳健贴地、`< 4 mm` 双手持械锁定、60fps 开箱即用。同时内置通用 FBX / Mixamo 重定向器（`scripts/local/retarget_fbx.py`），在完全相同的 `rig_profile.json`、求解器与 `--anims-out` 导出契约上**打通双源动作闭环**。

<p align="center">
  <a href="showcase/videos/combat_polespin_onetake.mp4">
    <img src="showcase/videos/hero_polespin_onetake.webp" alt="旗舰案例 360 度绕棍旋踢 —— BYOMocap 8 GB 本地 Previs 引导 Ref2VA、GEM-SOMA 与 0.00 cm Weapon IK 到下游 60fps 动作蒙太奇" width="92%" />
  </a>
</p>
<p align="center">
  <sub><strong>360° 绕棍旋踢</strong><em>（灵感源自《黑客帝国 2》Neo 公园群战 Burly Brawl）</em>—— 8 GB 显卡 <code>BYOMocap</code> + Blender 编排<br/>
  <a href="#polespin-breakdown"><strong>查看三幕管线拆解 ↓</strong></a> · <a href="showcase/videos/combat_polespin_onetake.mp4"><strong>60fps MP4</strong></a> · <a href="docs/CASE_STUDY_POLE_SPIN_zh-CN.md"><strong>工程复盘</strong></a></sub>
</p>

### 8 GB 消费级显卡本地实测（分钟级出片、零 OOM、商用友好 `GEM-SOMA`）

以下四类场景中，三项（`Staff Thrust`、`Basketball Drill`、`360° 绕棍旋踢素材`）已跑通全部 4 阶段、一项（`Leap Slam v2`）已跑通第 1–3 阶段，均在一台 **8 GB RTX 4060 笔记本显卡**上通过 **模式 B 声明式 CLI**（`tela_minimax_h3` INT8 + `2xNomosUni SPAN` 1080p + `gem_soma` + headless Blender 5.2）本地实机完成（完整评分卡与已知局限见 [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks)）：

| 8 GB 本地实测场景 | 实测总耗时 | 显存峰值（视频生成 / 3D HMR） | 核心实测结果 |
|---|---:|---:|---|
| **方案 A — 单段 I2V（`Staff Thrust` 弓步直刺，`#109`）** | **`4m36s`**（`275.8 s`，4 阶段全流程） | `7.38 GiB` / `4.21 GiB` | `floor_drift 1.11 cm`、`weapon_lock PASS`（`0.0/0.0 cm`）、未调参 `TestRig54` `biomechanics FAIL`、`100%` 手部有效，输出 60fps `.glb` |
| **方案 B — 两段式 FLF2V + 拼接（`Leap Slam v2` 腾空下劈，`#112`）** | **`8m20s`**（`499.5 s`，第 1–3 阶段） | `7.67 GiB` / `4.73 GiB` | `128f @ 24 fps` 连续拼接、**`floor_drift 0.47 cm`**、Jet v2 10/10 青带达标、`100%` 手部有效 *（仅第 1–3 阶段）* |
| **方案 C — Ref2VA 动作迁移（`Basketball Drill` 运球训练，`#113`）** | **`~5m04s`**（`~304 s`，4 阶段全流程） | `7.46 GiB` / `4.85 GiB` | 外部视频 → Jet v2 → **`demo martial-arts character rig (BYORig64)`** 徒手 IK **`overall_pass: true`** |
| **方案 C — 3D Previs 引导 Ref2VA（`360° 绕棍旋踢素材`，`#116`）** | **`135.7 s`** *（仅第 3 阶段；第 1/2/4 阶段未单记）* | `未单记 (8 GB 显卡)` / `5.58 GiB` | `107f` `1080p` 慢放素材 → **`weapon_lock PASS`（`0.00/0.00 cm`，握距 `52.0 cm`）**、`100%` 手部有效、常规地面默认 `biomechanics FAIL`（`strict_quality_gate: false`）、`--plugin StrategyPlugin` → 下游组装 `216f` 60fps 八连踢（`.glb`） |

基于 **三层正交架构**，编排方式、推理后端与硬件算力彼此完全解耦（详见[端到端管线](#端到端管线)）：
- **第一层 · 双模式编排**：支持 **模式 A（ComfyUI 可视化节点图）** 与 **模式 B（声明式模块化 CLI）**，零代码重复。
- **第二层 · 可插拔后端与运行时**：视频模型（`tela` / `ComfyUI`）、`PromptSpec` 编译器与 3D 动作恢复（商用友好 `GEM-SOMA` / 研究默认 `FlowHMR + WiLoR`）均可自由热插拔。
- **第三层 · 算力无关拓扑**：通过 `RuntimeConfig` 覆盖宿主路径（配方内切换后端），支持 **`8 GB+` 本地消费级显卡**、高配工作站或 **Colab 云端 GPU**（`tela` 在 Colab 尚未实测），搭配跨平台 headless `Blender 5.2` 导出。

## 效果展示：`Jet` → 关键帧锚定视频生成 → 游戏级 3D 动作

### 1. `Jet` — BYOMocap 虚拟动捕演员（`v2` 视觉工程规范）
*不是最终游戏美术角色，而是一套面向生成式视频与单目 3D 视觉模型反向工程的 **“软件化动捕服”**。* 与其直接用披风、盔甲或戴手套的最终角色生成视频（会严重破坏单目深度、手部检出率与武器刚性），**BYOMocap** 将标准虚拟武行演员 **Jet** 与目标游戏角色解耦，从输入端保障下游动作提取的精度上限：

| `Jet` · 35° 主视角标准锚定图 | `Jet` · 三视图参考规范 |
| :---: | :---: |
| ![Jet 35 度标准锚定图](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![Jet 三视图规范](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

| 视觉工程设计特征 | 下游 3D 视觉与重定向收益 |
|---|---|
| **35° 固定斜前机位 + 斜向地面透视网格** | 锁定静态机位几何与地平面参照 → `FlowHMR (--static_camera)` 直刺脚踝高度极差直降 **80%**（`9.72 → 1.91 cm`）、腾空下劈落地漂移直降 **97%**（`4.39 → 0.13 cm`） |
| **墨黑紧身衣 + 10 处青色关节环 + 银色骨盆带** | 避免宽松衣物遮挡，精准锚定肩/肘/腕/膝/踝与骨盆旋转爆发幅度 |
| **高辨识裸手（无手套、无袖口遮挡）** | 配合 1080p SPAN + 3D 腕点 ROI → `WiLoR-mini` 召回率最高达 **100%** 并稳定判别掌心正反握 |
| **双端橙标刚性长棍** | 抑制 AI 视频中的武器弯曲/融化 → 支撑双手 Weapon IK 实现 **`< 4 mm`** 持械锁定 |

完整制作规范与提示词要素详见 [docs/JET_SPEC.md](docs/JET_SPEC.md)。

### 2. 执导 `Jet` — 基于关键帧锚定的慢放动作视频生成
下游 3D 动作提取的精度高度依赖源视频质量。我们首先基于 `Jet` 在严格一致的 35° 固定机位与斜向地面网格上，通过 ImageGen 设计并产出**关键帧锚点**；随后在锁定机位提示词与配置约束下（**`720p+`、原生 `24 fps`、`0.5×` 慢放**）交由视频模型（如开源 33B **MiniMax-H3**）生成原始动作视频，再经无幻觉的 `1080p` SPAN 超分进入 3D 提取。对于平地连贯招式采用**单段 I2V（图生视频）**，对于复杂腾空/多节拍招式采用**两段式 FLF2V（首尾帧生视频）+ 逐帧对齐拼接**（第二段 `drop_seam_frames=1` 去重边界帧）：

- **方案 A — 单段 I2V（`Staff Thrust` 弓步直刺，Jet v2）**：仅需 1 张姿势匹配的 Jet v2 起始锚点图（[`thrust_start_anchor_v2.png`](showcase/keyframes/thrust_start_anchor_v2.png)）+ 结构化 4 拍 `PromptSpec`（`[0–0.5s]` 蓄势 → `[0.5–1.5s]` 低弓步直刺 → `[1.5–2.2s]` 峰值定格 → `[2.2–3.0s]` 收势），既保证爆发轨迹精准，又不限制自然收势（8 GB RTX 4060 本地经 `tela_thrust_gemsoma.example.yaml` 实测生成；历史 v1 锚点保留于 [`thrust_start_anchor.png`](showcase/keyframes/thrust_start_anchor.png)）。

| Jet v2 起始锚点图（`I2V` 输入） | 生成的 `0.5×` 慢放核心节拍（`720p @ 24 fps → 1080p SPAN`） |
| :---: | :---: |
| ![Jet v2 弓步直刺起始锚点图](showcase/keyframes/thrust_start_anchor_v2.png) | ![Jet v2 弓步直刺 I2V 核心节拍](showcase/keyframes/thrust_i2v_key_beats_v2.png) |

- **方案 B — 两段式 FLF2V + 无缝拼接（`Leap Slam` 腾空下劈，Jet v2）**：3 张棚拍完全一致的 Jet v2 关键帧分别锚定两段慢放视频（**第一段**：`Key-A → Key-B`，**第二段**：`Key-B → Key-C`），以 `Key-B` 为共享边界帧去重接缝（`drop_seam_frames=1`）并平滑拼接（8 GB RTX 4060 本地实测成片见 [`input_leap_slam_v2_1080p.mp4`](showcase/videos/input_leap_slam_v2_1080p.mp4)，`128f @ 24 fps`，`GEM-SOMA floor_drift_cm = 0.47 cm`；历史 Colab v1 资产仍保留在 `showcase/` 中供 A/B 基准复现）。

| `Key-A` · 下蹲起跳（S1 首帧） | `Key-B` · 腾空剪刀跃最高点（S1 尾帧 / S2 首帧） | `Key-C` · 落地重劈（S2 尾帧） |
| :---: | :---: | :---: |
| ![Jet v2 腾空下劈 Key-A 起跳](showcase/keyframes/leap_slam_key_a_launch_v2.png) | ![Jet v2 腾空下劈 Key-B 空中最高点](showcase/keyframes/leap_slam_key_b_apex_v2.png) | ![Jet v2 腾空下劈 Key-C 落地重劈](showcase/keyframes/leap_slam_key_c_impact_v2.png) |

<details>
<summary><strong>展开查看 16 帧无缝拼接质检条（128f 本地 8 GB Jet v2 成片：S1 → f73 S2 SEAM → S2）</strong></summary>

![Jet v2 腾空下劈 16 帧无缝拼接条](showcase/keyframes/leap_slam_v2_spliced_16f_strip.png)

</details>

- **方案 C — 单通 Ref2VA 视频动作迁移（`外部真人视频或 3D Previs → Jet v2`）**：
  - **外部真人实拍视频 → `Jet v2`**：将空手 Jet v2 三视图参考（`<Picture 1>`）与任意静态机位真人参考视频（`<Video 1>`）搭配 `tela_ref2va_spectral_int8.json`（`8 GB+` 显存，约 `3m04s`），无需手绘关键帧即可将步法与律动直接迁移到干净棚拍的 `Jet v2` 身上（见下文 §3.2 与 [`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml)）。
  - **合成 `3D Previs` + 首尾关键帧锚点（`pins: "none,0,106"`）**：针对无真人实拍素材且单通文生视频易崩坏的 `360°` 自遮挡持械特技，用轻量 Blender `3D Previs` 慢放引导视频（`107f @ 24 fps`，每脚 `19.0f`）配合 3 张 `Jet v2` 参考图（三视图 + 第 `0`/`106` 帧关键帧锚点），引导 `Ref2VA` 生成遮挡稳定的慢放参考视频供 `GEM-SOMA` 与 `Weapon IK` 求解（见下文 §3.1 与 [docs/CASE_STUDY_POLE_SPIN_zh-CN.md](docs/CASE_STUDY_POLE_SPIN_zh-CN.md)）。

完整 `PromptSpec` 模板、负向提示词与两段式 FLF2V 拼接配方详见 [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md) 与 [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md)。

### 3. 实战案例 — 双源 3D 动作提取与游戏角色重定向
**BYOMocap** 将两类互补的动作源统一收敛到同一套目标角色骨架、`rig_profile.json`、Two-Bone IK / Foot IK / Weapon IK 求解器以及 `--anims-out` glTF 2.0 导出契约之上：

- **源 A — `Jet` AI 视频（定制核心招式）**：依靠 **Jet** 与关键帧锚定的 `0.5×` 慢放拍摄从源头消除衣物遮挡、机位漂移与道具形变，下游 **可插拔 3D HMR 后端**（商用友好 `GEM-SOMA` 或研究默认 `FlowHMR + WiLoR`）+ Two-Bone IK 与 Weapon IK 稳定恢复高保真 3D 动作并重定向到任意目标角色。
- **源 B — Mixamo / 光学动捕 FBX（基础移动与翻滚闪避）**：对于标准移动循环与常规闪避动作，`scripts/local/retarget_fbx.py` 将外部 Mixamo / 光学动捕 FBX 批量重定向至**同一个**目标角色，原生集成单手持械锁定、脚底贴地防穿模、无缝循环与自动化动作质量评估门禁。

> **版本说明**：**§3.1–3.2** 展示最新的 **8 GB 本地 Jet v2** 持械（`3D Previs` 引导 `Ref2VA` + `Weapon IK`）与徒手（`Ref2VA` 动作迁移）实战效果；**§3.3–3.4** 保留早期 **Colab v1** 持械动作展示成片，以保证与下方随仓 `.npz` 样本及 `FlowHMR vs. GEM-SOMA vs. GVHMR` 量化 A/B 基准表严格一一对应。

<a id="polespin-breakdown"></a>

#### 3.1 360° 绕棍旋踢（源 A · 8 GB 本地 `3D Previs` 引导 `Ref2VA` → `GEM-SOMA` → `0.00 cm Weapon IK` → 下游 `60fps` 蒙太奇）
[![360 度绕棍旋踢三幕全管线拆解](showcase/videos/hero_polespin_breakdown.webp)](showcase/videos/breakdown_polespin_pipeline.mp4)

- **职责边界与 8 GB 本地实测遥测（`#116`）**：依托上游 `107f` Blender `3D Previs`（约 `15°` 机位、单圈 `0.5×` 闭合慢放、每脚 `19.0f`）与 3 张 `Jet v2` 参考图（三视图 + 第 `0`/`106` 帧关键帧锚点，`pins: "none,0,106"`），**BYOMocap 核心管线（第 1–4 阶段）**在 8 GB 显卡本地串联 `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → 商用友好 `GEM-SOMA`（第 3 阶段耗时 `135.7 s`，**峰值显存 `5.58 GiB`**，**左右手有效率 `100% / 100%`**）→ 无头 Blender 5.2 `weapon-2hand` `Weapon IK`（**左右握持误差 `0.00 / 0.00 cm`**，握距 `52.0 cm`）+ 外部 `--plugin` `StrategyPlugin`，导出可编辑 `.glb` 片段（`strict_quality_gate: false`；常规地面默认 `biomechanics` 记录左腕折角 `66.6°`、右前臂扭转 `110.4°`、最低脚底 `-2.7 cm`）。**下游 Blender 脚本**（位于 BYOMocap 核心之外）将该 `.glb` 编排为 `216f`（`60fps`）两圈八连踢动作蒙太奇、12 名角色扫掠式 `Hitbox/Hurtbox` 与 Bullet 6-DOF 布娃娃物理，以及于旋转 `90°` 处切入足间 `180°–360°` 环绕的子弹时间一镜到底运镜。
- **视频与运镜分镜**：[三幕全管线拆解 MP4（`8.2 s`）](showcase/videos/breakdown_polespin_pipeline.mp4) · [第 1–4 阶段同步重定向对比 MP4](showcase/videos/sidebyside_polespin_retarget.mp4) · [60fps 一镜到底群战 MP4（`5.08 s`）](showcase/videos/combat_polespin_onetake.mp4) · [8 帧连续运镜分镜图](showcase/charts/story_polespin_onetake_8f.jpg)
- **深度工程复盘**：[docs/CASE_STUDY_POLE_SPIN_zh-CN.md](docs/CASE_STUDY_POLE_SPIN_zh-CN.md) *（完整披露 Previs VAE 时间 token 采样计算、闭链 Weapon IK 根因修复、Motion Quality Gate 原始计分卡与下游蒙太奇边界）*

#### 3.2 篮球运球训练动作迁移（源 A · 8 GB 本地 `Ref2VA` Jet v2 → `GEM-SOMA` → 徒手 `BYORig64` IK）
![Ref2VA Jet v2 篮球运球训练 3D 角色重定向同屏预览](showcase/videos/hero_ref2va_basketball_drill.gif)

- 全流程在 **8 GB RTX 4060 笔记本**本地 **`~5m04s`** 跑通（`Ref2VA 3m04s / 7.46 GiB` → `SPAN 1080p` → `GEM-SOMA 86.3 s / 4.85 GiB` → `Blender 5.2` 在 `demo martial-arts character rig (BYORig64)` 上徒手 IK `18.2 s`，动作质量门禁 **`overall_pass: true`**；徒手 `ik-hand` 迁移手腕位置与拇指/食指弯曲、不迁移手腕旋转，且 `f7–12` 后脚趾有轻微穿地，完整边界说明见 [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks)）。
- 完整视频：[1080p Ref2VA Jet v2 视频](showcase/videos/ref2va_jet_v2_basketball_drill_1080p.mp4) · [3D 演示角色独立渲染](showcase/videos/blender_ref2va_basketball_drill.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_ref2va_basketball_drill.mp4)
- `PromptSpec` 示例：[`configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml`](configs/examples/jet_ref2va_motion_transfer.prompt.example.yaml) *（仅经 `--dry-run` 校验的通用模板，需用户自备外部参考视频）*

#### 3.3 弓步直刺（源 A · `Jet` AI 视频 — 低弓步爆发突刺，历史 Colab v1 基线）
![弓步直刺同屏对比（Colab v1 基线）](showcase/videos/hero_thrust.gif)

- 完整视频：[1080p 输入 AI 视频（v1）](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_thrust_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_thrust.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_thrust.png) · [GEM-SOMA vs. FlowHMR（2×5 帧）](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png)
- 示例姿态数据：[`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz) · [`thrust_gem_soma_canonical_v3.npz`](showcase/data/thrust_gem_soma_canonical_v3.npz)

#### 3.4 腾空下劈（源 A · `Jet` AI 视频 — 空中收腿剪刀跃过顶劈砍，历史 Colab v1 基线）
![腾空下劈同屏对比（Colab v1 基线）](showcase/videos/hero_leap_slam.gif)

- 完整视频：[1080p 输入 AI 视频（v1）](showcase/videos/input_leap_slam_1080p.mp4) · [1080p 本地 8 GB Jet v2 视频](showcase/videos/input_leap_slam_v2_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_leap_slam_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_leap_slam.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_leap_slam.png) · [GEM-SOMA vs. FlowHMR（2×5 帧）](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png)
- 示例姿态数据：[`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz) · [`leap_slam_gem_soma_canonical_v3.npz`](showcase/data/leap_slam_gem_soma_canonical_v3.npz)

#### 3.5 Mixamo 光学动捕基础移动与闪避（源 B · FBX — `Walking` · `Running` · `Dodging`）
![Mixamo 光学动捕移动与闪避三联预览](showcase/videos/hero_mixamo_locomotion.gif)

- 完整视频：[三联同屏对比 MP4（30fps）](showcase/videos/triptych_mixamo_locomotion.mp4) · [行走 Walking（60fps）](showcase/videos/blender_mixamo_walking.mp4) · [奔跑 Running（60fps）](showcase/videos/blender_mixamo_running.mp4) · [翻滚闪避 Dodging（60fps）](showcase/videos/blender_mixamo_dodging.mp4)
- 声明式配方与骨骼映射：[`configs/examples/fbx_locomotion_showcase.json`](configs/examples/fbx_locomotion_showcase.json) · [`configs/source_profiles/mixamo_humanoid.json`](configs/source_profiles/mixamo_humanoid.json)

| 动作（Mixamo 原地 FBX → 60fps 重定向） | 帧数 / 循环接缝误差 | 求解模式 | 最低脚底高度 | 武器锁定误差 (R) | 最大腕折角 (R / L) | 最小胸距 | 质量门禁结果 |
|---|---:|---|---:|---:|---:|---:|---|
| **`walking`（行走）** | `75f` · `0.00 cm` 接缝 | `weapon-carry`（`0°` yaw / `+16°` pitch IK）+ `ground` | `0.2 cm` | **`0.09 cm`** | `30.2° / 25.9°` | `25.0 cm` | **PASS**（`weapon_carry`） |
| **`running`（奔跑）** | `43f` · `0.00 cm` 接缝 | `weapon-carry`（`0°` yaw / `+22°` pitch IK）+ `ground` | `0.2 cm` | **`0.47 cm`** | `32.3° / 20.1°` | `24.6 cm` | **PASS**（`weapon_carry`） |
| **`dodging`（站立前滚翻）** | `143f` · 单次动作 | `weapon-carry`（`hand-follow`）+ `ground` | `0.2 cm` | **`0.00 cm`** | `30.0° / 55.3°`* | `32.0 cm` | **PASS**（内联 `max_wb_deg: 60.0`*） |

> \* `walking` 与 `running` 使用 `retarget_fbx.py` 原生通用的三轴（`carry_yaw_deg` / `carry_pitch_deg` / 刀斧等定向武器可选 `carry_roll_deg`）+ 侧向净空（`carry_min_lateral_m`）单手 IK 持械（相对平滑骨盆朝向），消除徒手摆臂内收导致的长柄武器斜穿胸前问题（水平 `yaw` 极差 `0.0°`）；`dodging` 保持默认 `hand-follow` 随翻滚贴手，并通过单条声明式 `quality_gate` 覆写（`{"preset": "weapon_carry", "max_wb_deg": 60.0}`）放行徒手左手撑地时的 `55.3°` 背伸（持械右腕保持 `30.0° ≤ 35.0°` 默认 `weapon_carry` 阈值）。
>
> **合规说明**：本仓库**不分发任何原始 Mixamo `.fbx` 文件**。用户请自行从 [Mixamo](https://www.mixamo.com/) 下载对应动作，并在 `configs/examples/fbx_locomotion_showcase.json` 中填入本地 `.fbx` 路径。

<details>
<summary><strong>展开查看源 B 批量重定向与动作质量评估门禁校验命令（<code>scripts/local/retarget_fbx.py</code>）</strong></summary>

```bash
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --config configs/examples/fbx_locomotion_showcase.json \
  --run-quality-gate --strict-quality-gate \
  --eval-dir ./mixamo_eval \
  --anims-out ./exported_glbs/anim_hero_locomotion.glb
```

</details>

---

## 端到端管线

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap 三层正交 AI 动捕管线 — 模式 A Full ComfyUI E2E 自定义节点与模式 B 声明式 CLI（PipelineRecipe + RuntimeConfig + tela 8 GB+ INT8），串联视频生产域、动作恢复域（GEM-SOMA 或 FlowHMR + WiLoR）与重定向域（Blender glTF 2.0）" width="100%" />
</p>

- **第一层 — 双模式编排架构（对应架构图顶栏）**：
  - **模式 A — Full ComfyUI E2E 全管线（第 2–7 步）**：将本仓库直接克隆/软链至 `ComfyUI/custom_nodes/BYOMocap`，即可启用 8 个内置子进程隔离自定义节点（`BYOMocapSaveVideo`、`BYOMocapSpliceVideos`、`BYOMocapSpanSR`、`BYOMocapExtract3D`、`BYOMocapFlowHMR`、`BYOMocapWiLoRHands`、`BYOMocapFuseBodyHands`、`BYOMocapBlenderIKRetarget`），**零额外第三方 ComfyUI 插件依赖**。其中方案 A 单段 I2V（`13m55s`）与方案 B 两段式 FLF2V + 无缝拼接（`26m01s`）已在 Colab L4（`--fast-disk --cache-none`）实测跑通；[`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json) 提供面向商用友好 3D HMR 提取的工作流（详见 [`workflows/comfyui/`](workflows/comfyui/README.md)）。
  - **模式 B — 独立模块化 CLI 与声明式组合（单一事实源）**：所有阶段均为独立 CLI 脚本（`scripts/local/*.py`、`scripts/colab/*.py`），通过 `.mp4` / `.npz` / `.glb` 契约衔接；**`scripts/local/run_pipeline.py`** 通过可断点续跑的 YAML/JSON **`PipelineRecipe`**（`--dry-run`、`--from-stage` / `--to-stage`）一键串联 4 阶段，彻底摆脱 ComfyUI 依赖（详见 [`docs/CLI_PIPELINE.md`](docs/CLI_PIPELINE.md)）。
- **第二层 — 可插拔后端、`PromptSpec` 与 `RuntimeConfig`（对应架构图中栏三大功能域）**：
  - **视频生成与 `PromptSpec`**：`VideoBackendRegistry`（`scripts/local/video_backends.py`，CLI `scripts/local/run_video_gen.py`）支持原生 **`tela_minimax_h3`**（`i2v` / `flf2v` / `ref2va` 支持 `8 GB+` 显存，另含 `viggle_swap`，显存与实测边界见 [VideoPreset 说明](docs/CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets)）与 **`comfyui_minimax_h3`**（`24 GB+` 显存）；`PromptFormatterRegistry` 将模型无关 `PromptSpec` 自动编译为目标模型语法（`minimax_h3_fl2va`、`minimax_h3_ref2va`、`plain_timeline`），并支持 `--plugin` 扩展。
  - **商用友好 3D HMR（`--backend gem_soma --commercial-only`）**：NVIDIA `GEM-X` + `SOMA-X 0.3.3` 单阶段 77 关节全身提取，零 SMPL-H / MANO / AGPL 依赖（8 GB 本地 CUDA 实测峰值 `4.21–5.58 GiB`、Colab L4 约 `3.9 GB`；商业使用须遵循 NVIDIA Open Model、Apache-2.0 与 Meta SAM/DINOv3 条款）。详见 [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md)。
  - **研究默认 3D HMR（`--backend flowhmr_wilor`）**：`flowhmr_base` + `--static_camera` + `WiLoR-mini`（直刺端到端漂移 `1.33 cm` / 极差 `1.91 cm`，腾空下劈漂移 `0.13 cm`；上游依赖非商用 SMPL-H / MANO / WiLoR / Ultralytics AGPL）。
  - **轻量 `RuntimeConfig` 运行时隔离**：通过 `--tela-bin` / `--tela-models` / `--gpu-python` / `--blender-bin` / `--model-cache-root` 为各阶段隔离独立二进制与虚拟环境，子进程退出即全量释放显存。
- **第三层 — 算力无关部署拓扑（对应架构图底栏）**：上述模式 A / 模式 B 均不绑定固定宿主，通过 `RuntimeConfig` 覆盖宿主路径与二进制、在 `PipelineRecipe` 中选择对应后端，即可部署于 **`8 GB+` 本地消费级显卡**（`tela` + `gem_soma` 零 OOM）、**`16 GB+`（`flowhmr_wilor`）**、**`24 GB+`（ComfyUI `MiniMax-H3`）** 或 **Colab 云端混合环境**（`tela` 在 Colab 尚未实测，T4 `sm_75` 需源码编译 `tela`），配合跨平台 headless `Blender 5.2`（Windows / macOS / Linux）导出（具体配置对照见下方[场景与硬件选型速查](#场景与硬件选型速查)）。
- **输入源扩展 — 双源动作闭环（AI 视频 + Mixamo / 商业光学 FBX）**：用第 2–7 步（`retarget_motion.py`）从 AI 视频生产高辨识度定制招式，用 `scripts/local/retarget_fbx.py` 与声明式 `SourceProfile`（`configs/source_profiles/mixamo_humanoid.json`）批量接入 Mixamo 或商业光学动捕 FBX 补齐基础移动与常规招式——原生支持 30 骨手指重定向、`CTRL-root → DEF-root` 根运动（Root Motion）提取、支撑脚 XY 防滑步锁、徒手 Two-Bone IK、单手持械与双手 Weapon IK。双源共享统一 `ActionRecipe`、`StrategyRegistry`（支持 `--plugin` 扩展）、`RigProfile` 与 `--anims-out` 导出契约，且零 Auto-Rig Pro 运行时依赖。

---

## 3D 动作提取与量化基准（`flowhmr_wilor` vs. `gem_soma` vs. `GVHMR`）

| 量化指标（同一 1080p 输入视频） | `GVHMR (-s)` + WiLoR *（历史基线）* | **`flowhmr_wilor`** *（研究默认）* | **`gem_soma`** *（商用友好）* |
|---|---|---|---|
| **授权层级** | `research_noncommercial` | `research_noncommercial` | `commercial_clean` *（声明层级；商业使用须遵循 NVIDIA Open Model、Apache-2.0 及 Meta SAM/DINOv3 条款）* |
| **直刺 Thrust** — 地面高度漂移（`floor_drift_cm`）/ 全程极差（`floor_span_cm`） | `—` / `9.72 cm` | **`1.33 cm`** / **`1.91 cm`** | `1.65 cm` / `4.30 cm` |
| **直刺 Thrust** — 慢侧脚踝速度代理 P95（FPS 归一化） | `~25.0 cm/s` *（由 24 fps 下 1.04 cm/f 换算；历史口径未证实与现行代理一致）* | `12.55 cm/s` | **`10.44 cm/s`** *（较 FlowHMR -16.8%）* |
| **直刺 Thrust** — 22 骨全身加速度 RMS（去噪前） | `—` *（历史 9.44 mm/f²）* | **`4.45 m/s²`** *（7.73 mm/f²）* | `9.01 m/s²` *（10.01 mm/f²）* |
| **直刺 Thrust** — 手部有效率（L / R） | `—` *（WiLoR，未在 v3 复测）* | `97.3% / 100.0%` *（conf > 0.5）* | `100.0% / 100.0%` *（几何）* |
| **直刺 Thrust** — 武器握持锁定误差（R / L） | `0.00 / 0.83 cm` *（初版 `14c70f1`）* | `0.00 / 0.33 cm` *（历史 BYORig64）* | **`0.00 / 0.26 cm`** *（历史 BYORig64）* |
| **腾空下劈 Leap Slam** — 落地地面漂移（`floor_drift_cm`） | `4.39 cm` | **`0.13 cm`** | `7.64 cm` |
| **腾空下劈 Leap Slam** — 慢侧脚踝速度代理 P95（FPS 归一化） | `—` | `37.98 cm/s` | **`26.33 cm/s`** *（较 FlowHMR -30.7%）* |
| **腾空下劈 Leap Slam** — 22 骨全身加速度 RMS（去噪前） | `—` *（历史 9.06 mm/f²）* | **`5.73 m/s²`** *（9.96 mm/f²）* | `10.14 m/s²` *（11.27 mm/f²）* |
| **腾空下劈 Leap Slam** — 手部有效率（L / R） | `—` *（WiLoR，未在 v3 复测）* | `58.1% / 65.6%` *（conf > 0.5）* | `100.0% / 100.0%` *（几何）* |
| **未调参质量门禁与适用场景** | 已被替代的外部基线（未随仓内置） | **研究 / 原型默认**：BYORig64 纯 3D 腾空下劈动作质量评估门禁 **PASS**；直刺手腕略超 `4°` | **商业游戏发行**（`--backend gem_soma --commercial-only`）：未调参直刺胸距 `7.2 cm`、腾空右腕 `85.3°` / 脚底 `-3.8 cm` 未过生物力学检查，建议按条微调配方 |

<details>
<summary>展开指标口径与数据来源</summary>

- **随仓 22 骨 `CanonicalMotion v3` 样例（`showcase/data/`）**：动作恢复域实算提取指标（`flowhmr_wilor` 24 fps、`gem_soma` 30 fps）及下方两张双后端遥测曲线图。
- **Colab L4 历史 20 关节测试 + 外部 `BYORig64` 评分卡**：`flowhmr_wilor` / `gem_soma` 未调参 `BYORig64` 动作质量评估门禁与握持锁定行，以及下方嵌入的关键帧对比图（直刺图眉显示的是 22 骨锁骨升级前的 20 关节 `4.61 vs 9.22 m/s²`；复现条件见 [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md#4-empirical-ab-benchmark-flowhmr_wilor-vs-gem_soma-on-jet-1080p-clips)）。
- **初版 `GVHMR (-s)` 基线**：`showcase/data/benchmark_summary.json` 记录了历史 SMPL-22 高度极差/漂移与全身加速度指标（直刺 `9.72 cm` 极差、腾空下劈 `4.39 cm` 落地漂移、`9.44 / 9.06 mm/f²` 抖动）。历史 `24 fps` 下 `1.04 cm/f`（约 `25.0 cm/s`，初版标注为“Planted Foot Skating (P95)”，未证实与现行无着地分类的慢侧脚踝水平速度代理同口径）与初版握持锁定误差（`0.00 / 0.83 cm`，对应同批 FlowHMR 初版 `0.00 / 0.39 cm`）引自初版 README 表格（`14c70f1`），与后期的外部 `BYORig64` 对照相互独立。
- **指标定义**：`floor_drift_cm` 取每帧较低一侧脚踝高度起止中位数之差的绝对值（`floor_span_cm` 为全程极差）；慢侧脚踝速度代理取各帧间隔内较慢一侧脚踝水平速度的第 95 百分位数，不判断脚是否着地；手部有效率按帧统计，`gem_soma` 采用二值几何有效性（几何），`WiLoR-mini` 采用检测置信度（`conf > 0.5`）。

</details>

<br />

| 弓步直刺 · 关键帧对比（`历史 BYORig64 重定向 · 20 关节输入`） | 腾空下劈 · 关键帧对比（`历史 BYORig64 重定向 · 20 关节输入`） |
| :---: | :---: |
| ![弓步直刺双后端关键帧对比](showcase/charts/ab_keyframes_thrust_gem_vs_flowhmr.png) | ![腾空下劈双后端关键帧对比](showcase/charts/ab_keyframes_leap_slam_gem_vs_flowhmr.png) |

| 弓步直刺 · 双后端遥测（`22 骨 v3`） | 腾空下劈 · 双后端遥测（`22 骨 v3`） |
| :---: | :---: |
| ![弓步直刺双后端遥测曲线](showcase/charts/telemetry_thrust_backends.png) | ![腾空下劈双后端遥测曲线](showcase/charts/telemetry_leap_slam_backends.png) |

<details>
<summary>展开内置质量优化与重定向控制</summary>

重定向管线内置跨帧率速度自适应零相位去噪（`denoise_mode: "adaptive"`）、可选原生足部接触门控接地（`use_foot_contact_grounding`）、可选 2D 武器轴先验（`extract_weapon_prior.py`）、原机位对齐 `SourceCam` 叠画质检，以及基于 22 骨 `CanonicalMotion v3` 契约的声明式 `anchor_mode` / `clavicle_mode`。完整消融基准、多骨架动作质量评估门禁矩阵与复现命令见 [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md) 与 [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md)。

</details>

---

## 为什么选择 BYOMocap？

基于开源 3D 视觉工具链，BYOMocap 以三大正交支柱（**专属虚拟动捕演员 `Jet`** × **自选生成式视频模型与算力** × **自有角色骨骼与引擎**）解耦动捕全流程，为独立游戏开发者与技术美术打造 **“无需真人演员、无棚拍、可直接进引擎”** 的专属动捕工作流（Your Own Mocap）：

| 维度 | 传统真人动捕方案 | 常规单目视频转 FK 流程 | **BYOMocap 架构方案** |
|---|---|---|---|
| **素材来源与编排** | 需要真人演员、机位与拍摄场地 | 依赖已有实拍视频素材 | **双模式 ComfyUI E2E 与模块化 CLI**：虚拟动捕演员 **Jet**（`v2`）+ 可插拔 `0.5×` 慢放 AI 视频（默认开源 33B `MiniMax-H3`，可换 `Wan` 等）+ 流式 1080p SPAN 超分 |
| **3D HMR（动作恢复）** | 光学/惯性硬件或多机位标定 | 常规单目恢复在腾空/低弓步易出现地面高度漂移 | **可插拔 3D HMR 后端**：声明为 `commercial_clean` 的 **`GEM-SOMA`**（`SOMA-77` 全身单阶段恢复；实测样本上逐帧间隔慢侧脚踝 P95 水平速度代理较 `FlowHMR` 降 `17%–31%`，几何有效手部 `100%`）或研究默认 **`FlowHMR (base_static)`**（较 `GVHMR` 直刺高度极差降 `80%`、腾空下劈落地漂移降 `97%`；可选 `--checkpoint rl_smooth` 或 `--checkpoint both`，其中 `both` 复用 Colab L4 缓存特征跑第二遍约 `+1.3 s`，实测样本抖动约降 `26%`） |
| **手部精度** | 专用动捕手套 | 遮挡或高速运动下手部常缺失或朝向翻转 | **双路径手部恢复**：`GEM-SOMA` 原生 `SOMA-77` 全身含手（实测样本二值几何校验 `100%` 有效、零 MANO），或 `FlowHMR` 配合 **`WiLoR-mini (<=1280 + 3D 腕点 ROI)`**（以检测置信度 `hand_conf > 0.5` 计有效率，并经世界水平朝向圆均值对齐融合） |
| **重定向与质检** | 依赖动画师在 DCC 软件中逐帧手动清理（Mocap Cleanup） | 直接 FK 拷贝易出现滑步、穿模或双手脱械 | **双阶段 IK 重定向与 Weapon IK**（解析 Two-Bone IK / Foot IK + 武器轨迹锁定）+ **自动化动作质量评估门禁**（生物力学与玩法契约） |
| **成本与平台** | 需专业棚拍设备 | 常绑定固定本地显卡或单一操作系统 | **从 `8 GB` 起步、不限算力平台**：**`8 GB+` 本地消费级 CUDA**（`tela` + `GEM-SOMA` `4m36s`–`5m04s` 零云费跑通全 4 阶段）、`16 GB+` CUDA / Colab T4（`FlowHMR + WiLoR`）或 `24 GB+` / Colab L4（ComfyUI `MiniMax-H3`）+ 跨平台 headless Blender → 网格/动画解耦 glTF 2.0 |

### 场景与硬件选型速查

| 你的硬件 / 业务目标 | 推荐路线 | 对应文档 |
|---|---|---|
| **`8 GB`–`12 GB` 本地消费级 CUDA 显卡** *（零云算力成本、商用友好）* | **模式 B 声明式 CLI**：`tela_minimax_h3`（INT8）+ `SPAN` + `gem_soma --commercial-only` + Headless Blender | [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md) |
| **把外部真人视频动作迁移到 `Jet` 并转 3D** | **模式 B `Ref2VA`**（`tela_ref2va_spectral_int8.json` + `PromptSpec`）→ `SPAN` → `gem_soma` → Blender IK | [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md#4-reusable-tela-videopreset-modes-configsvideo_presets) |
| **可视化节点图编排（`24 GB+` 本地或 Colab L4）** | **模式 A Full ComfyUI E2E**（`ComfyUI/custom_nodes/BYOMocap`，`MiniMax-H3` + `BYOMocapExtract3D` + Blender） | [workflows/comfyui/README.md](workflows/comfyui/README.md) |
| **无本地独显（Colab T4 / L4 + 任意笔记本）** | 云端跑模式 A 或模式 B GPU 阶段（`--model-cache-root /content/drive/MyDrive/byomocap`）+ 本地 Blender | [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) |
| **基础移动与常规招式（Mixamo / 商业光学 FBX）** | **源 B** `scripts/local/retarget_fbx.py`（纯 CPU 无头 Blender，无需 GPU） | [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md) |

---

## 快速开始

> **关于模型权重与第三方资产**：本仓库不包含任何第三方模型权重、人体模型 `.npz` 或演示角色 `.blend` 网格。请按 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) 按所选 3D HMR 后端准备上游资产：**`gem_soma`（商用友好）** 下载公开的 `nvidia/GEM-X` 权重（内置 DINOv3 主干与 `ViTPose`）、`nvidia/SOMA-X@v0.3.3` 资产及 OpenMMLab `YOLOX-X HumanArt ONNX`——**零 SMPL-H / MANO / AGPL，无需受限 HF Token**（商业使用须遵循 NVIDIA Open Model、Apache-2.0 及 Meta SAM / DINOv3 条款）；**`flowhmr_wilor`（研究默认）** 需准备 `AMASS SMPL-H / MANO`、需申请授权的 Meta `SAM 3D Body`、`FlowHMR`、`YOLO26m` 与 `WiLoR-mini`（视频生成侧按需搭配 `ComfyUI`、`2xNomosUni SPAN` 与开源 `Comfy-Org/MiniMax-H3` 或自选视频模型）。

### 模式 B（`8 GB+` 本地 CUDA 推荐）— 声明式一键全流程 CLI（`PipelineRecipe`）

零 ComfyUI 依赖，一条命令跑通全 4 阶段（`tela` INT8 视频生成 → `1080p` SPAN 超分 → 商用友好 `GEM-SOMA` → Headless Blender 5.2 IK 重定向与 `60fps` `.glb` 导出），原生支持 `--from-stage` / `--to-stage` 断点续跑。完整 `tela` 权重文件名清单与四套 `VideoPreset`（`i2v` / `flf2v` / `ref2va` / `viggle_swap`）详见 [docs/CLI_PIPELINE.md](docs/CLI_PIPELINE.md)：

```bash
# 0. 首次克隆仓库后先同步核心依赖（安装 PyYAML 等 CLI 依赖）：
uv sync

# 1. 纯 CPU 干跑校验（无需 GPU 或模型权重）— 校验配方并编译 PromptSpec：
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --dry-run --summary-json outputs/tela_thrust_gemsoma/dry_run_summary.json

# 2. 在任意 8 GB+ CUDA 显卡上一键实跑 4 阶段（通过 CLI 参数覆盖本地或云端运行时路径）：
uv run --no-sync python scripts/local/run_pipeline.py \
  --recipe configs/examples/tela_thrust_gemsoma.example.yaml \
  --tela-bin /path/to/tela \
  --tela-models /path/to/tela_models \
  --gpu-python /path/to/.venv-gpu/bin/python \
  --blender-bin /path/to/blender \
  --model-cache-root /path/to/byomocap_cache_parent \
  --work-dir /path/to/persistent_work_dir \
  --summary-json outputs/tela_thrust_gemsoma/run_summary.json
```

---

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

- **方案 A — 单段 I2V（第 2–7 步，如弓步直刺）**：提交 [`workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_api.json)（Colab L4 单次 prompt 实测 `13m55s` 通过；默认 `blend_in="AUTO_TEST_RIG"` 使用内置 MIT 极简程序化测试骨架，正式生产替换为已标定的角色 `.blend` 时请同步切换其对应的 `rig_profile` 以完成完整生物力学校验）。
- **方案 B — 两段式 FLF2V + 无缝拼接（第 2–7 步，如腾空下劈）**：复制 `showcase/keyframes/leap_slam_key_{a_launch,b_apex,c_impact}.png` 到 `ComfyUI/input/`，提交 [`workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json`](workflows/comfyui/byomocap_full_e2e_minimax_h3_flf2v_2stage_api.json)（Colab L4 单次 prompt 实测 `26m01s` 通过，拼接为 `128f`、地面漂移 `1.03 cm`，在测试骨架上 `weapon_lock PASS` `0.00/0.00 cm`；正式生产替换为已标定角色 `.blend` 时请同步切换其对应的 `rig_profile` 完成生物力学校验；`configs/examples/thrust_leap_slam.json` 已为腾空下劈配置 `vertical_cleave` `QualityGateContract`，完整解码参数见 [`workflows/comfyui/README.md`](workflows/comfyui/README.md)）。
- **下游第 3–7 步（接入任意视频模型/素材）**：提交 [`workflows/comfyui/byomocap_steps3_to_7_api.json`](workflows/comfyui/byomocap_steps3_to_7_api.json)（`flowhmr_wilor`）或 [`workflows/comfyui/byomocap_gem_soma_extract.json`](workflows/comfyui/byomocap_gem_soma_extract.json)（`gem_soma`，`--commercial-only`），接入任意 `720p+` 慢放视频。
- **Colab L4 自动化端到端校验脚本**：使用 `scripts/colab/run_comfyui_e2e_verify.py`（支持 `--mode single_i2v` 与 `--mode flf2v_2stage`，参数见 `--help`）可一键完成环境配置、`--fast-disk --cache-none` 启动、提交完整工作流、动作质量评估门禁评分输出与产物打包。8 个自定义节点的完整参数与独立 `python_exe` / `blender_exe` 隔离说明见 [`workflows/comfyui/README.md`](workflows/comfyui/README.md)。

---

### 模式 B（分步原子 CLI，第 1–7 步）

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

# 方案 B — 研究默认 FlowHMR + WiLoR-mini GPU 依赖（拉取 AGPL ultralytics 与 CC-BY-NC-ND wilor-mini；
# 上游 SAM 3D Body 依赖 torch.jit.load，PyTorch 2.16+ 已移除该接口）：
# uv sync --extra gpu --no-install-package torch --no-install-package torchvision
# uv pip install --python .venv --torch-backend=auto "torch>=2.5,<2.16" "torchvision>=0.20,<0.30"
# uv pip install --python .venv --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"
```
   并按所选 3D HMR 后端获取模型权重（商用友好 `gem_soma` 需公开 `nvidia/GEM-X` + `SOMA-X@v0.3.3` + `YOLOX-X HumanArt ONNX`，研究默认 `flowhmr_wilor` 需 `AMASS SMPL-H / MANO` + `SAM 3D Body` + `FlowHMR` + `YOLO26m`）。本地 GPU 与 Colab Drive 路径详见 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md)。
3. **如使用 Colab 部署 — 将下游 3D HMR 与 SPAN SR 模型一次性缓存至个人 Google Drive（可选，零 GPU 额度）**：
   先在 Colab VM 原生挂载 Google Drive（Notebook 中使用 `drive.mount('/content/drive')`，或本机通过 `colab drivemount -s <session>` 挂载到对应远端会话），首次使用时先创建 `/content/drive/MyDrive/byomocap`，再于该已挂载的 Colab VM 内运行预缓存脚本。历史无头 `rclone` 缓存路径已下线，请勿在 Colab 上使用 `rclone`（见 `googlecolab/google-colab-cli#364`）；完整步骤见 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md)。
```bash
# 在已挂载 Drive 的 Colab VM 内运行（默认缓存 FlowHMR + SPAN SR；
# 传 --backend gem_soma 仅缓存商用友好 GEM-SOMA + SPAN SR，无需 HF_TOKEN / SMPL-H；传 --backend all 缓存全部）：
mkdir -p /content/drive/MyDrive/byomocap
python3 scripts/colab/cache_models_to_drive.py \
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

# 平地稳态平滑招式（同时导出 RL 物理平滑变体，额外耗时约 +1.3 s 以便择优；也可单独传入 `--checkpoint rl_smooth`）：
uv run --no-sync python scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --checkpoint both \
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

#### 7. headless Blender IK 重定向、Weapon IK、自动门禁与网格/动画解耦 glTF 2.0（GLB）导出
```bash
# 还没有绑定角色 .blend？可先用 MIT 协议程序化脚本生成测试骨架：
# blender -b --factory-startup --python-exit-code 1 --python scripts/local/generate_test_rig.py -- --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json --out test_rig.blend

# 推荐 SSOT 导出模式：仅导出纯骨骼动画库 .glb（0 网格、纯 DEF-* NLA 轨道，按场景配置帧率导出，默认 60fps），
# 不重复导出由 BYORig 维护的角色网格；如需同时导出模型与动画，改用 --export-glb-dir。
# 传入 --strict-quality-gate 可在任意动作未过动作质量评估门禁时于写出 .glb/.blend 之前失败中止。
# （生产级 64 骨 BYORig 骨架请改用 BYORig 自动产出的 rig_profile.json 或 biped_byorig_staff.example.json。）
# （仓库内置长兵示例配方依赖 --plugin scripts/examples/polearm_combat_plugin.py 提供的 polearm:* 策略与姿态修饰器。）
#
# 方案 B（第 4–6 步 FlowHMR + WiLoR 路径 — `staff_light_thrust` 已在 TestRig54 上验证通过 --strict-quality-gate）：
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_motion.py -- \
  --blend-in test_rig.blend \
  --rig-profile configs/examples/rig_profiles/testrig54_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config configs/examples/thrust_leap_slam.json \
  --action-filter staff_light_thrust \
  --npz-override my_thrust_fullbody.npz \
  --blend-out output_animated.blend \
  --save \
  --strict-quality-gate \
  --anims-out ./exported_glbs/anim_hero_combat.glb

# 方案 A（第 4 步 GEM-SOMA 路径，已跳过第 5–6 步）：
# 注意：GEM-SOMA 示例配方与 FlowHMR Leap Slam 面向完整 BYORig64 生产骨架调优，在简化程序化 TestRig54 上会触发
# 生物力学腕弯门禁；在 TestRig54 上试跑时请省略 --strict-quality-gate，或替换为完整 BYORig64 .blend 及对应 RigProfile。
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_motion.py -- \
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

# 批量 JSON 配方模式（在配方中按条配置模式与本地 .fbx 路径，参考 configs/examples/fbx_locomotion_combat.example.json；传 --strict-quality-gate 启门禁阻断）：
blender -b --factory-startup --python-exit-code 1 --python scripts/local/retarget_fbx.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/examples/rig_profiles/biped_byorig_staff.example.json \
  --plugin scripts/examples/polearm_combat_plugin.py \
  --config path/to/your_fbx_recipe.json \
  --strict-quality-gate \
  --anims-out ./exported_glbs/anim_hero_pack.glb
```

---

## 下游引擎契约（推荐 `BYORig` + Godot 4 对接规范）

为遵循 **SSOT（单一事实来源）** 原则、让每条管线仅负责一类资产，推荐在与 **[BYORig](https://github.com/aigengame/BYORig)** 和 Godot 4 配合时将静态/绑定几何体与动作库分离（此分工面向 `BYORig` + Godot 4 推荐工作流；Mixamo、Rigify、Unreal 或 Unity 用户可按需灵活调整）：

| 管线 / 层级 | 唯一职责（SSOT） | 推荐交付物（`snake_case`） |
|---|---|---|
| **[BYORig](https://github.com/aigengame/BYORig)** | 角色/生物网格、PBR 材质、`DEF-*` 骨架、独立武器与道具 | `chr_<name>_base.glb`、`wpn_<name>.glb`、`--rig-profile` JSON |
| **BYOMocap**（本仓库） | 视频→3D 动捕提取、双源 IK 重定向（AI 视频与 FBX / Mixamo）与 Weapon IK、纯骨骼动作库（默认 60 FPS） | `anim_<name>_<set>.glb`（经 `--anims-out`，`0` 网格） |
| **游戏引擎（Godot 4）** | 场景组装、`BoneAttachment3D` 武器挂载、`AnimationPlayer` / `AnimationTree` | 将 `anim_*.glb` 导入为独立 `AnimationLibrary`（`.res`） |

### Godot 4 `AnimationLibrary` 导入规范
- **设为 `Animation Library`（`.res`）**：在 Godot 4 导入面板将 `anim_*.glb` 的 `Import As` 设为 **`Animation Library`**（`importer="animation_library"`，`animation/fps=60`），单独产出 `.res` 动作库；后续迭代招式无需重新导入 `chr_*_base.glb`。
- **同源骨架导出务必关闭 `SkeletonProfileHumanoid` 重定向**：`BYOMocap` 已在 Blender 端完成面向目标 `DEF-*` 骨架的闭环 IK 重定向。若在 Godot 端再次开启 56 骨 `SkeletonProfileHumanoid`，引擎会重写主链骨骼 Rest 空间，而辅助扭转/补形骨及 6-DOF 武器骨（`DEF-weapon_root`）均不在标准 56 骨映射内，极易引发手臂扭曲或武器偏移（例如 `BYORig` 64 骨 Pure-LBS 生产骨架中的 `DEF-forearm_twist.01/.02`、`DEF-upper_arm_twist.01`、`DEF-shoulder_helper`、`DEF-elbow_helper`；本仓库 `generate_test_rig.py` 生成的 54 骨冒烟验证骨架不含此类辅助骨）。同源动作请直连 `AnimationLibrary`，`BoneMap` / `SkeletonProfileHumanoid` 仅作接入第三方通用动作时的可选兼容方案。
- **导出模式**：`--anims-out <file.glb>`（推荐 CLI 模式）仅导出纯动画 `.glb`，与 `--export-glb-dir <dir>` 互斥；`--export-glb-dir <dir>`（ComfyUI 节点 `BYOMocapBlenderIKRetarget` 同样采用）导出 `character_model.glb` 与 `character_anims.glb`，并支持在 `--rig-profile` JSON（可由 `BYORig` 生成或基于 `configs/rig_profiles/*.json` 改造）中通过可选字段 `"export_names": {"model": ..., "anims": ...}` 指定单层文件名（详见 [docs/RETARGET_AND_IK.md](docs/RETARGET_AND_IK.md)）。

---

## 演进路线
- [x] **ComfyUI 视频生产域工作流（第 2–3 步）**：通用慢放视频节点接线契约（model-agnostic）+ `2xNomosUni SPAN` 1080p 无幻觉超分（[`workflows/comfyui/`](workflows/comfyui/README.md)）。
- [x] **全链路 ComfyUI Custom Nodes 封装（第 2–7 步）**：双模式子进程隔离自定义节点（`comfyui_nodes/`）+ 开源 33B MiniMax-H3 Colab L4 单次 prompt 实测全链路工作流（[`workflows/comfyui/README.md`](workflows/comfyui/README.md)）。
- [x] **双源动作闭环（AI 视频定制招式 + Mixamo 或商业光学动捕 FBX）**：项目无关的 headless 批量重定向器 `scripts/local/retarget_fbx.py` + 声明式 `configs/source_profiles/mixamo_humanoid.json`，补齐 30 骨手指、Root Motion、支撑脚 XY 防滑步锁与徒手/持械 IK（[`docs/RETARGET_AND_IK.md`](docs/RETARGET_AND_IK.md)）。
- [x] **可插拔 3D HMR 后端与商用友好路径**：解耦的 `ExtractionBackendRegistry` + `CanonicalMotion v3` 契约，集成 Colab L4 实测通过的 `GEM-SOMA`（NVIDIA `GEM-X` + `SOMA-X 0.3.3`，零 SMPL/MANO/AGPL）、`BYOMocapExtract3D` ComfyUI 节点与跨帧率归一化 A/B 基准（[`docs/EXTRACTION_BACKENDS.md`](docs/EXTRACTION_BACKENDS.md)）。
- [x] **纯标准库契约 SSOT 与通用/示例边界解耦**：纯标准库冻结 `@dataclass` 契约 SSOT（`scripts/local/contract_schemas.py`）、三类数值变更边界（全仓 AST 零裸魔数与核心→示例边界守卫）、通用策略/骨架模板与长兵 `--plugin` 示例彻底分离，以及 45° A-pose `TestRig54`（[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#4-pure-stdlib-contract-ssot-numeric-change-boundaries--pre-v10-breaking-changes)）。
- [x] **`8 GB+` 本地消费级 CUDA 模式 B CLI、可插拔视频后端与声明式 `PromptSpec`**：新增 `VideoBackendRegistry`（`tela_minimax_h3` 内置 `i2v` / `flf2v` / `ref2va` / `viggle_swap` 四套硬件无关 `VideoPreset`）、`PromptFormatterRegistry`（`minimax_h3_fl2va` / `minimax_h3_ref2va` / `plain_timeline`）、可断点续跑的 4 阶段 `PipelineRecipe` + `RuntimeConfig`（`scripts/local/run_pipeline.py`），并在 8 GB RTX 4060 实机验证单段 I2V（`4m36s`，4 阶段）、两段式 FLF2V（`8m20s`，第 1–3 阶段）与 Ref2VA 动作迁移（`~5m04s`，4 阶段）（[`docs/CLI_PIPELINE.md`](docs/CLI_PIPELINE.md)）。
- [ ] **更多目标骨骼绑定配置（Rig Profiles）**：在已实测验证的 `CTRL+DEF` / BYORig 骨架之外，补齐原生 Auto-Rig Pro、Rigify、Unreal Mannequin（UE5）与 Unity Humanoid 的全求解器实测配置。

---

## 详细文档
- [模式 B 声明式 CLI 管线与 8 GB 本地 CUDA 指南（docs/CLI_PIPELINE.md）](docs/CLI_PIPELINE.md)
- [实战案例复盘：8 GB 显卡 360° 绕棍旋踢（docs/CASE_STUDY_POLE_SPIN_zh-CN.md）](docs/CASE_STUDY_POLE_SPIN_zh-CN.md)
- [领域术语表与通用语言（CONTEXT.md）](CONTEXT.md)
- [架构原理与 A/B 实证数据](docs/ARCHITECTURE.md)
- [可插拔 3D 提取后端与商业授权审计](docs/EXTRACTION_BACKENDS.md)
- [环境配置与模型获取指南（第 1 步）](docs/MODEL_DOWNLOADS.md)
- [AI 慢放动作视频生成指南（第 2 步 — ComfyUI / CLI / tela）](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI 编排工作流说明](workflows/comfyui/README.md)
- [Jet — 虚拟动捕演员 v2 视觉参考规范](docs/JET_SPEC.md)
- [IK 重定向、Weapon IK 与骨骼绑定配置（Rig Profiles）适配](docs/RETARGET_AND_IK.md)
- [第三方开源与数据许可声明](THIRD_PARTY_LICENSES.md)

## 开源许可
本项目代码、配置与文档遵循 [MIT License](LICENSE)。所有上游模型与人体模型文件均遵循其各自原项目许可，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
