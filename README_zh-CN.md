# BYOMocap — Bring Your Own Mocap

**零演员、零动捕棚的生成式视频 → 游戏级 3D 动作生产管线**

<p>
  <img src="assets/byomocap-hero.svg" alt="BYOMocap — 零演员生成式视频到游戏级 3D 动作管线" width="460" />
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ComfyUI Orchestrated](https://img.shields.io/badge/ComfyUI-Orchestrated-7C3AED.svg)](workflows/comfyui/README.md)
[![Blender 4.x / 5.x](https://img.shields.io/badge/Blender-4.x%20%2F%205.x-orange.svg)](https://www.blender.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Colab T4 / L4 Ready](https://img.shields.io/badge/Colab-T4%20%2F%20L4%20Ready-yellow.svg)](docs/MODEL_DOWNLOADS.md)

[English](README.md) | **简体中文**

---

> **无需动捕服，无需动捕棚，无需真人演员。**  
> **BYOMocap** 以 **ComfyUI** 为全管线编排集成框架，将专为 3D 视觉估计器设计的合成动捕代理演员（Mocap Proxy Actor）与可插拔慢放 AI 视频生成（支持 `MiniMax-H3`、`Wan 2.1/2.2`、`Kling` 等任意 I2V/FLF2V 模型）衔接，再通过 3D 动作恢复（`FlowHMR` + `WiLoR-mini`）与跨平台无头 Blender IK，端到端产出 **稳健贴地、`< 4 mm` 双手持械锁定、通过生物力学质检的 60fps 游戏引擎动画**——算力部署完全解耦，GPU 阶段可自由运行在 **本地 CUDA 显卡（16–24 GB）** 或 **Colab T4/L4（`~3.5 分钟/条`）** + 跨平台 Blender（macOS / Linux / Windows）。

## 实效展示（Showcase）：AI 输入视频 → 游戏级 3D 动作

以下两个高难度双手持棍武术动作（**弓步直刺 Thrust** 与 **腾空下劈 Leap Slam**）均由 **BYOMocap** 端到端产出：

### 1. 弓步直刺（Staff Thrust — 低弓步爆发突刺）
![弓步直刺同屏对比](showcase/videos/hero_thrust.gif)

- 完整视频：[1080p 输入 AI 视频](showcase/videos/input_thrust_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_thrust_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_thrust.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_thrust.png) · 示例姿态数据：[`thrust_flowhmr_wilor_fullbody.npz`](showcase/data/thrust_flowhmr_wilor_fullbody.npz)

### 2. 腾空下劈（Leap Slam — 空中收腿剪刀跃过顶劈砍）
![腾空下劈同屏对比](showcase/videos/hero_leap_slam.gif)

- 完整视频：[1080p 输入 AI 视频](showcase/videos/input_leap_slam_1080p.mp4) · [60fps Blender 独立渲染](showcase/videos/blender_leap_slam_flowhmr.mp4) · [同屏对比 MP4](showcase/videos/sidebyside_leap_slam.mp4)
- 关键帧 A/B 对比图：[FlowHMR vs. GVHMR（2×6 帧）](showcase/charts/ab_keyframes_leap_slam.png) · 示例姿态数据：[`leap_slam_flowhmr_wilor_fullbody.npz`](showcase/data/leap_slam_flowhmr_wilor_fullbody.npz)

### 3. 动捕代理演员 v2 标准参考（Proxy Actor Spec）
专为最大化下游 HMR 人体姿态估计与 WiLoR 手部检测召回率设计：`35°` 固定斜前机位、斜向地面透视网格、10 处高对比青色关节环、银色骨盆腰带、裸手与橙头刚性长棍：

| 35° 主视角标准锚定图 | 三视图参考规范 |
| :---: | :---: |
| ![动捕代理演员 35 度标准照](showcase/actor_ref/proxy_actor_v2_35deg_master.png) | ![动捕代理演员三视图](showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) |

完整制作规范与提示词要素详见 [docs/ACTOR_PROXY_SPEC.md](docs/ACTOR_PROXY_SPEC.md)。

---

## 端到端管线（BYOMocap Pipeline）

<p>
  <img src="assets/byomocap-pipeline.svg" alt="BYOMocap Pipeline — ComfyUI 全管线编排、三大功能域与算力无关部署架构" width="100%" />
</p>

- **ComfyUI 全管线编排与算力解耦**：**ComfyUI** 是贯穿整条管线的可视化编排集成框架（[`workflows/comfyui/`](workflows/comfyui/README.md) 现已提供 Domain 1 即用工作流，Domain 2–3 通过 `.mp4` / `.npz` 标准契约以 CLI 对接并规划节点化封装）。所有 GPU 阶段（`ComfyUI`、`SPAN 超分`、`FlowHMR`、`WiLoR-mini`）均与宿主解耦，可按需运行在 **本地 CUDA 显卡（16–24 GB）** 或 **Colab T4/L4**，配合 macOS / Linux / Windows 无头 Blender 完成引擎导出。
- **默认 3D 全身恢复主干（`flowhmr_base` + `--static_camera`）**：保留腾空、低弓步、劈砍等高动态爆发幅度，地面高度漂移低至 `0.1–1.9 cm`；在 35° 固定棚拍机位下与 `--camera pi4` 差异 `< 0.2 cm`，16 GB 显存即可稳定运行。
- **平地稳态平滑招式（附加 `--also-latest`）**：格挡、起手/收势、待机转换等平地招式可在执行 `scripts/colab/run_flowhmr_extract.py` 时附加 `--also-latest`（复用 FlowHMR 缓存的前序检测与 SAM 特征，仅多花约 `+1.3 s`，全身抖动再降约 `26%`），按动作幅度与顺滑度择优使用。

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

> **手部检测召回率（`544p` 基线 vs. `1080p SPAN + det_imgsz<=1280 + 3D 腕点 ROI`）**：WiLoR-mini 在直刺动作上的右手召回率由 `52.1%` 提升至 **`100.0%`**（`+47.9 pp`），在腾空下劈上的双手召回率由 `11.8%` 提升至 **`78.5%`**（`+66.7 pp`），且零手指幻觉。

| 原始 3D 骨架提取结果（FlowHMR + WiLoR，重定向前）— 弓步直刺 | 原始 3D 骨架提取结果（FlowHMR + WiLoR，重定向前）— 腾空下劈 |
| :---: | :---: |
| ![弓步直刺原始 3D 骨架提取结果](showcase/charts/pose3d_skeleton_thrust.png) | ![腾空下劈原始 3D 骨架提取结果](showcase/charts/pose3d_skeleton_leap_slam.png) |

| 弓步直刺姿态遥测曲线（FlowHMR vs. GVHMR） | 腾空下劈姿态遥测曲线（FlowHMR vs. GVHMR） |
| :---: | :---: |
| ![弓步直刺姿态遥测曲线](showcase/charts/telemetry_thrust_ab.png) | ![腾空下劈姿态遥测曲线](showcase/charts/telemetry_leap_slam_ab.png) |

---

## 为什么选择 BYOMocap？

BYOMocap 站在开源 3D 视觉生态之上，聚焦解决独立游戏开发者与技术美术面临的 **“零真人演员、可直接进引擎”** 的端到端动作生产需求：

| 维度 | 传统真人动捕方案 | 常规单目视频转 FK 流程 | **BYOMocap 架构方案** |
|---|---|---|---|
| **素材来源与编排** | 需要真人演员、机位与拍摄场地 | 依赖已有实拍视频素材 | **ComfyUI 编排零演员虚拟动捕棚**：动捕代理演员 v2 + 可插拔 `0.5×` 慢放 AI 视频（`MiniMax-H3 / Wan` 等）+ 1080p SPAN 超分 |
| **全身 3D 恢复** | 光学/惯性硬件或多机位标定 | 常规单目恢复在腾空/低弓步易出现地面高度漂移 | **`FlowHMR (base_static)`**（地面漂移降 `80%`、保留爆发幅度）+ 可选 `--also-latest`（约 `+1.3 s`，全身抖动再降 `26%`） |
| **手部精度** | 专用动捕手套 | 遮挡或高速运动下手部常缺失或朝向翻转 | **`WiLoR-mini (<=1280 + 3D 腕点 ROI)`** + 圆均值世界偏航角对齐融合 |
| **重定向与质检** | 依赖动画师在 DCC 软件中逐帧手动清理（Mocap Cleanup） | 直接 FK 拷贝易出现滑步、穿模或双手脱械 | **双阶段手械耦合 IK**（解析 2-Bone 臂/腿 + 武器轨迹锁定）+ **自动化生物力学与动作契约质检（Gate-4）** |
| **成本与平台** | 需专业棚拍设备 | 常绑定固定本地显卡或单一操作系统 | **算力与部署无关**：GPU 阶段（ComfyUI / SPAN / FlowHMR / WiLoR）可跑 **本地 CUDA（16–24 GB）** 或 **Colab T4/L4（`~3.5 分钟/条`）** + 跨平台无头 Blender → 网格/动画解耦 glTF 2.0 |

---

## 快速上手（Quick Start）

> **重要声明（不含模型权重与角色资产）**：本仓库不包含任何第三方模型权重、人体模型 `.npz` 或演示角色 `.blend` 网格。请按 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md) 配置运行环境并获取所需上游资产（`ComfyUI` 与自选视频生成模型、`AMASS SMPL-H / MANO`、需申请授权的 Meta `SAM 3D Body`、`FlowHMR`、`YOLO26m`、`2xNomosUni SPAN`、`WiLoR-mini`）。

### 1. 配置运行环境与准备模型（ComfyUI、视频候选模型与 3D 视觉权重）
1. **编排框架与视频生成模型（ComfyUI）**：安装 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 与 [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)，将 `2xNomosUni_span_multijpg_ldl.safetensors` 放入 `ComfyUI/models/upscale_models/`，并按硬件/预算自选一款 `720p+` I2V / FLF2V 视频生成模型——例如云端 API（**MiniMax-H3 / Hailuo**、**Kling**、**Seedance**）或本地开源模型（**Wan 2.1 / Wan 2.2**）。详见 [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md)。
2. **本地重定向环境**：安装 **Blender 4.x / 5.x** 与 Python 3.10+（`numpy`、`scipy`、`wilor-mini`）。
3. **将下游 3D 视觉模型一次性缓存至个人 Google Drive（可选，零 GPU 额度）**：
```bash
# 在免费 Colab CPU 会话中执行（挂载 Drive 或传入个人 rclone.conf + HF_TOKEN）
python3 scripts/colab/cache_models_to_drive.py \
  --drive-root /content/drive/MyDrive/byomocap
```

### 2. AI 慢放动作视频生成（通过 ComfyUI 编排）
- **快速试跑（零视频生成成本）**：若想先体验下游 3D 提取与 Blender IK，可直接使用仓库内置的 1080p 演示输入 [`showcase/videos/input_thrust_1080p.mp4`](showcase/videos/input_thrust_1080p.mp4)，直接跳至 **第 4 步**。
- **生成自定义动作**：
  1. 将 [`showcase/actor_ref/proxy_actor_v2_35deg_master.png`](showcase/actor_ref/proxy_actor_v2_35deg_master.png)（或你自己的动捕代理演员参考图）复制到 `ComfyUI/input/`。
  2. 将 [`workflows/comfyui/proxy_i2v_wan_template.json`](workflows/comfyui/proxy_i2v_wan_template.json) 拖入 ComfyUI——可直接用本地 **Wan 2.1/2.2** 运行，或将生成子图替换为偏好的云端 API 节点（**MiniMax-H3 / Hailuo**、**Kling**、**Seedance** 等）。
  3. 保持固定 35° 机位 + `0.5×` 慢放契约（`720p+ @ 24fps`、无运镜推拉、全身不出画、刚性道具）→ 输出 `input_720p_slow.mp4`。单段 I2V 与两段式 FLF2V 提示词配方详见 [docs/VIDEO_GEN_GUIDE.md](docs/VIDEO_GEN_GUIDE.md)。

### 3. 720p 慢放视频 1080p 无幻觉超分（`2xNomosUni SPAN`）
- **方式 A — ComfyUI 编排（推荐）**：将 [`workflows/comfyui/span_1080p_upscale.json`](workflows/comfyui/span_1080p_upscale.json) 拖入 ComfyUI（或直接串联在第 2 步之后），输出 `1920x1080`（`CRF 15`、原生 `24 fps`）。
- **方式 B — 无头 CLI 批处理（Colab / 脚本）**：
```bash
python3 scripts/colab/run_span_sr_1080p.py \
  --video input_720p_slow.mp4 \
  --out clip_1080p.mp4
```

### 4. FlowHMR（`base_static` + SMPL-H FK，本地 CUDA 或 Colab GPU）提取全身 3D 动作
```bash
# 默认模式（爆发力武术/腾空动作）：
python3 scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_thrust \
  --drive-root /content/drive/MyDrive/byomocap

# 平地稳态平滑招式（同时导出 flowhmr_latest，额外耗时约 +1.3 s 以便择优）：
python3 scripts/colab/run_flowhmr_extract.py \
  --video clip_1080p.mp4 \
  --tag my_block \
  --also-latest \
  --drive-root /content/drive/MyDrive/byomocap
```

### 5. WiLoR-mini（`1280 + 3D 腕点 ROI`）高召回手部姿态提取
```bash
python3 scripts/local/extract_wilor_hands.py \
  --video clip_1080p.mp4 \
  --gvhmr-npz my_thrust_flowhmr_base_static_fk.npz \
  --out-npz my_thrust_wilor.npz \
  --out-qc my_thrust_wilor_qc.png \
  --det-imgsz auto --det-imgsz-max 1280 --wrist-roi fallback
```

### 6. FlowHMR 全身 + WiLoR 手部融合（圆均值世界偏航角对齐）
```bash
python3 scripts/local/fuse_body_hands.py \
  --flowhmr-fk my_thrust_flowhmr_base_static_fk.npz \
  --wilor-fullbody my_thrust_wilor.npz \
  --out-npz my_thrust_fullbody.npz
```

### 7. 无头 Blender 手械耦合 IK 重定向、自动质检与网格/动画解耦 glTF 2.0（GLB）导出
```bash
blender -b --python-exit-code 1 --python scripts/local/retarget_coupled_ik.py -- \
  --blend-in path/to/your_rigged_character.blend \
  --rig-profile configs/rig_profiles/biped_arp_staff.json \
  --config configs/examples/thrust_leap_slam.json \
  --blend-out output_animated.blend \
  --export-glb-dir ./exported_glbs
```

---

## 演进路线（Roadmap）
- [x] **ComfyUI Stage 1–3 编排工作流**：可插拔动捕代理演员 I2V/FLF2V 模板 + `2xNomosUni SPAN` 1080p 无幻觉超分工作流（[`workflows/comfyui/`](workflows/comfyui/README.md)）。
- [ ] **全链路 ComfyUI Custom Nodes 封装**：通过隔离运行环境将第 4–7 步（`FlowHMR` + `WiLoR-mini` + 无头 Blender IK → `.glb`）封装为可选自定义节点，避免污染 ComfyUI 主环境。
- [ ] **更多骨骼绑定配置（Rig Profiles）**：在 Auto-Rig Pro 与 Mixamo 之外，补齐 Rigify、Unreal Mannequin（UE5）与 Unity Humanoid 实测配置。

---

## 详细文档
- [架构原理与 A/B 实证数据](docs/ARCHITECTURE.md)
- [环境配置、模型获取与 Google Drive 缓存指南（第 1 步）](docs/MODEL_DOWNLOADS.md)
- [AI 慢放动作视频生成指南（第 2 步 — ComfyUI 编排）](docs/VIDEO_GEN_GUIDE.md)
- [ComfyUI 编排工作流说明](workflows/comfyui/README.md)
- [动捕代理演员 v2 视觉参考规范](docs/ACTOR_PROXY_SPEC.md)
- [双阶段手械耦合 IK 与骨骼绑定配置（Rig Profiles）适配](docs/RETARGET_AND_IK.md)
- [第三方开源与数据许可声明](THIRD_PARTY_LICENSES.md)

## 开源许可
本项目代码、配置与文档遵循 [MIT License](LICENSE)。所有上游模型与人体模型文件均遵循其各自原项目许可，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
