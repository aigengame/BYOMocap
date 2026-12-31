# 实战案例复盘：在 8 GB 显卡上跑通 360° 绕棍旋踢（从 3D Previs 到一镜到底）

[English](CASE_STUDY_POLE_SPIN.md) | **简体中文** | **[官网交互展示](https://aigengame.xyz/zh/byomocap/)** | **[8 GB 本地 CLI 指南](CLI_PIPELINE.md)**

![8 帧连续运镜分镜图 —— 旋转 90° 切入足间 180°–360° 子弹时间环绕](../showcase/charts/story_polespin_onetake_8f.jpg)

- **随仓展示视频（`showcase/videos/`）**：
  - [60fps 一镜到底群战成片（`5.08 s`）](../showcase/videos/combat_polespin_onetake.mp4)
  - [三幕全管线拆解片（`8.2 s`：上游 3D Previs → BYOMocap 第 1–4 阶段 → 下游蒙太奇与物理）](../showcase/videos/breakdown_polespin_pipeline.mp4)
  - [第 1–4 阶段逐帧同步重定向对比（`Jet v2` 1080p vs. `0.00 cm` Weapon IK）](../showcase/videos/sidebyside_polespin_retarget.mp4)

---

## 1. 问题背景与职责边界

对于基础移动循环，`scripts/local/retarget_fbx.py` 批量重定向光学动捕 FBX 既快又稳。真正卡住独立团队的是自定义招牌武打技能：受《黑客帝国 2》公园群战启发的“插棍水平悬空旋转 + `360°` 反相交替连踢”在现成动作库中买不到，纯手 K 又极耗工时。

在 **8 GB 消费级显卡** 的单目视频转 3D 动捕流程中，该动作同时叠加了四类失效风险：
1. **持续 `360°` 自遮挡**：身体绕竖棍水平旋转时，四肢与躯干高频交替遮挡。
2. **闭链双手接触约束**：双手必须锁在插地长棍的固定握点上，不能沿棍垂直下滑或棍身穿头。
3. **双腿反相屈伸**：空中一腿完全蹬直时，另一腿必须紧收蓄力，不能退化为僵硬劈叉。
4. **多圈连招编排**：实战演出需要舒展的起落架势、多圈爆发节奏、受击物理与不眩晕的连续运镜。

### 跨阶段架构归属与职责分工

本案例展示 BYOMocap 如何通过“核心管线 + `--plugin` 修饰器 + 下游 Blender 编排”跑通高难度闭链空中武打动作。继 Issue `#116` 的 `73f` `Leap Slam` 三路静态图可控性评估（第 1 阶段峰值显存 `8.00 GiB`）之后，本次 `107f` 实战案例进一步结合了 Pattern D（`Previs-Guided Ref2VA`）、核心 `world_axis` / `yaw_align_mode` 第 4 阶段求解能力与下游 Blender 蒙太奇脚本。仓库现已在 `configs/examples/` 下随仓内置面向核心 `TestRig54` 的 Pattern D 示例配方（[`tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml)）与第 4 阶段配置（[`polespin_world_axis_gem_soma.example.json`](../configs/examples/polespin_world_axis_gem_soma.example.json)），而外部 `--plugin` 与下游蒙太奇脚本仍保留在仓外；由于本案例的实测记录是在 `BYORig64` 搭配该外部插件下跑出的，[CLI_PIPELINE.md](CLI_PIPELINE.md#7-verified-empirical-8-gb-local-cuda-benchmarks) 基准表仅收录随仓实机验证基准。

| 层级 | 职责归属 | 所用机制与当前状态 |
|---|---|---|
| **上游运动引导** *（Blender）* | 固定机位几何、`107f` `0.5×` 慢放旋转时序、双腿反相节奏及 3 张 `Jet v2` 参考图 | 随仓内置 `107f @ 24 fps` `3D Previs` 视频（[`previs_polespin_107f.mp4`](../showcase/videos/previs_polespin_107f.mp4)）+ [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) + 第 `0` 帧（[`polespin_start_anchor_v2.jpg`](../showcase/keyframes/polespin_start_anchor_v2.jpg)）/ 第 `106` 帧（[`polespin_end_anchor_v2.jpg`](../showcase/keyframes/polespin_end_anchor_v2.jpg)）关键帧锚点 |
| **第 1–3 阶段（核心）** *（本仓库，MIT）* | 在 **8 GB 消费级 CUDA 显卡** 本地运行 `Video Production Domain` → `Motion Recovery Domain` | `PipelineRecipe` 与 `PromptSpec`（`minimax_h3_ref2va`，`frames: 107`，`pins: "none,0,106"`）→ `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → `GEM-SOMA`（`CanonicalMotion v3`） |
| **第 4 阶段（核心 + `--plugin`）** | 无头 Blender 5.2 中的 `Retargeting Domain` | 核心 `weapon-2hand` 握持求解（`hand_sep: 0.52`、`yaw_align_mode: "auto"`、`weapon_strategy: "world_axis"`、`Motion Quality Gate`、`.glb` 导出）+ **外部 `--plugin` `StrategyPlugin`**（`stylized:airborne_leg_contrast`） |
| **下游场景编排** *（外部 Blender 脚本）* | 基于导出的 `.glb` / `.blend` 骨骼轨道完成连招组装、刚体碰撞物理与虚拟摄影机运镜 | `216f`（`60fps`）两圈八连踢时间轴切片组装（action montage）与根轨迹/偏航重映射（motion warping）、14 名布娃娃碰撞模拟及子弹时间运镜 |

> **资产策略**：遵循仓库规范，本仓库不分发任何演示角色 `.blend` 或 `.glb` 网格。

---

## 2. 上游 3D Previs：单圈慢放体块引导

文中的 **3D previs（三维预演）** 指用简易 3D 体块假人渲染出运动引导视频供 `Ref2VA` 参考。早期迭代暴露出两类典型问题：
1. 同时钉死 4 张中间关键帧会过度约束生成模型，导致第 3 帧背景跳变、空中踢腿僵硬漂浮。
2. 在约 100 帧视频里强塞两圈高速旋转与 6–8 次踢腿，会导致腿部糊成残影甚至长出第 3 条腿。

明确划分职责后，两类问题同时化解：
- **3D previs 负责**：固定相机内外参、空间构图、起跳/滞空/落地帧数及双腿反相交替时序。
- **3D previs 留白**：肌肉张力与自然次级动态，交由 `Ref2VA` 在 `Jet v2` 身上合成。

实测采用的预演参数：
- **帧数网格（`17k + 5`）**：`107` 帧 @ `24 fps`（`17 × 6 + 5`，严格匹配 `scripts/local/contract_schemas.py` 中的 `H3_TELA_FRAME_MIN = 5` 与 `H3_TELA_FRAME_STRIDE = 17`）。
- **相机几何**：`45 mm` 镜头（`36 mm` 传感器），位于 `[0.0, -6.20, 2.75]` 看向 `[0.0, 0.0, 1.05]`，实算俯角为 **`15.3°`**（早期预设名沿用了 `12deg` 标签）。
- **闭合 `360°` 旋转与朝向关系**：整段 `107` 帧的绕棍轨道方位角从 `-30°` 转至 `+330°`（共 `360°`）；叠加 `+30°` 的本地站立偏航角补偿（`stand_yaw_deg: 30.0`）后，首帧 `f000`（`-30° + 30° = 0°`）与尾帧 `f106`（`330° + 30° = 360° ≡ 0°`）均精确正对镜头。
- **滞空角速度与单脚帧预算**：蓄力与起跳占 `30°`（`f0..15`），空中悬空旋转在 `76` 帧（`f15..91`）内转过 **`322°`（`4.24°/帧`）**，触地缓冲占 `8°`（`f91..106`）。`76` 帧滞空均匀分配给 `4` 次交替踢击，**每脚享有 `19.0` 帧（`24 fps` 下约 `0.79 s`）**。

---

## 3. 第 1–2 阶段（`Video Production Domain`）：`PromptSpec`、关键帧锚点与 8 GB `Ref2VA`

宽袖、阔腿裤与斗笠会遮挡关节中心。BYOMocap 使用虚拟动捕演员 **`Jet`（`v2` 规范，见 [docs/JET_SPEC.md](JET_SPEC.md)）** 采集动作，依靠 10 处青色关节环、裸手与双端橙标刚性长棍保持视觉特征清晰。

### `PipelineRecipe` 视频配置（`frames: 107`、`pins: "none,0,106"`）

由于 `tela_ref2va_spectral_int8.json` 默认帧数为 `73` 帧，若要钉住第 `106` 帧尾帧锚点，配方中必须显式声明 `frames: 107`：

```yaml
video_gen:
  backend: "tela_minimax_h3"
  mode: "ref2va"
  preset: "configs/video_presets/tela_ref2va_spectral_int8.json"
  refs:
    - "showcase/actor_ref/proxy_actor_v2_turnaround_3view.png"
    - "showcase/keyframes/polespin_start_anchor_v2.jpg"
    - "showcase/keyframes/polespin_end_anchor_v2.jpg"
    - "showcase/videos/previs_polespin_107f.mp4"
  pins: "none,0,106"
  frames: 107
  seed: 42
```

*（注：含完整内联 `prompt_spec` 的随仓配方见 [`configs/examples/tela_pattern_d_previs.example.yaml`](../configs/examples/tela_pattern_d_previs.example.yaml)。这与 Issue `#116` Phase 1b 采用“角色表 + 空影棚 + 独立木棍”三路静态参考、完全免手绘姿势关键帧的路线不同；本案例采用了无帧绑定的三视图身份图配合 `f000` / `f106` 首尾关键帧锚点。）*

`PromptFormatter`（`minimax_h3_ref2va`）将 `PromptSpec` YAML 编译后交由 `tela` 在 8 GB 显卡本地生成 `720p` 慢放视频，再由第 2 阶段 `2xNomosUni SPAN`（`crf: 15`）超分至 `1920×1080`。

### 为什么只采集单圈慢放，而不直接生成整套连招？

在 `v1`–`v6` 六轮尝试中，要求单次视频生成直接演完两圈连招会陷入三重矛盾：
- 提高角速度会引发多腿伪影，或令长棍在胸前与背后之间瞬移；
- 降为 `0.5×` 慢放能保住肢体结构，但原速播放缺乏打击爆发力；
- 每次微调起手或落地架势都必须重新生成整条视频。

因此在 `v7` 中，`Ref2VA` 仅负责**生成 1 圈遮挡稳定的 `0.5×` 慢放 2D 参考视频（`107f`）**，把圈数倍增、变速曲线与起落架势交给第 6 阶段的 3D 骨骼编辑。

---

## 4. 第 3 阶段（`Motion Recovery Domain`）：`GEM-SOMA` 遥测记录

`scripts/local/run_extract.py --backend gem_soma --commercial-only` 在静态机位模式下提取 77 关节全身与手部姿态（`somaskel77`），输出 22 关节 **`CanonicalMotion v3`** `.npz` 片段。

`neo_polespin_v7_gem_soma_meta.json` 原始遥测字段（8 GB RTX 4060 Laptop GPU；第 1、2、4 阶段在同一主机完成，但该轮未单独记录分阶段耗时与第 1 阶段峰值显存）：
- **契约与许可层级**：`somaskel77`，`schema_version: "3.0"`，`license_tier: "commercial_clean"`（须遵守 [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) 中的上游模型条款）
- **重采样帧长**：`T = 134` 帧 @ `30.0 fps`
- **GPU 峰值显存**：**`5.58 GiB`**
- **第 3 阶段耗时**：推理 `113.17 s` / **总计 `135.68 s`**
- **左右手几何有效率（L / R）**：**`100.0% / 100.0%`**（`hand_valid_ratio_L: 1.0`，`hand_valid_ratio_R: 1.0`）

---

## 5. 第 4 阶段（`Retargeting Domain`）：求解配置、`world_axis` 与门禁计分卡

用面向地面站立招式的通用参数将水平绕棍旋转重定向到 64 骨 `Pure-LBS` 武者骨架（`BYORig64`）时，暴露出四项问题：
1. **水平俯仰时的 180° 朝向翻转**（`Jet` 朝向镜头，目标角色背对镜头）；
2. **沿棍垂直下滑**并在末尾突跳回弹；
3. **旋转中段棍身穿头**；
4. **刚性长棍上的双手间距漂移**。

### 核心求解器、`world_axis` 策略与 `--plugin` 的分工

与从源手腕反推武器朝向的内置策略（`wrist_diff`、`planar_fit`）不同，`world_axis` 将武器轴线锁定在世界空间，`yaw_align_mode` 则按起手朝向对齐大角度旋转片段。下文记录的 `v7` 实战运行促使这两项能力沉淀入 `retarget_motion.py` 核心，并配合一个外部 `--plugin` 姿态修饰模块：

- **问题 1（180° 朝向翻转）—— 核心 `yaw_align_mode: "auto"`**：`ActionRecipe` 选项（默认 `"auto"`），当片段的展开偏航角跨度达到 `>= 120°` 时，自动按开场前 `min(3, T)` 帧的圆均值对齐初始骨盆/躯干朝向，避免大角度旋转在进入水平悬空前发生 `180°` 翻转。
- **问题 2 与 3（垂直滑棍与棍身穿头）—— 核心 `weapon_strategy: "world_axis"`**：`retarget_motion.py` 内置世界轴武器策略，通过 `strategy_params` 配置 `axis_world: [0.0, 0.0, 1.0]`、`anchor_xy_mode: "start_midpoint"`、`anchor_z_mode: "floor_contact"` 与 `min_body_clearance_m: 0.22`，将竖棍轴线锁定在地面接触点、按需平移角色根位置并搜索满足 `0.22 m` 躯干/头部净空的位置（若求解器未找到满足 `min_body_clearance_m` 的位置，则携带动作名与实际最小净空输出告警）。
- **问题 4（握距漂移）—— 核心 `weapon-2hand` `Weapon IK`**：核心 `ik_core.place_weapon_and_solve_hands()` 配合 `hand_sep: 0.52`（在下文记录的 `v7` 实战计分卡中取得左右 `0.00 / 0.00 cm` 握持误差）。
- **双腿屈伸对比度与膝部避让 —— 外部 `--plugin` `StrategyPlugin`**：外部插件 `stylized_limb_contrast_plugin.py` 注册姿态修饰器 `stylized:airborne_leg_contrast`，在水平滞空帧将蹬出腿膝角拉直近 `2.5°`、令蓄力腿沿躯干水平面收腿，并保持 `>= 0.21 m` 的膝盖至棍轴径向净空。
- **1:1 中间帧数导出（`target_frames: 107`）**：`4.42 s` 的源动作按默认 `60 fps` 导出会重采样为约 `265` 帧；配方显式设置 `target_frames: 107`，以 `60 fps` 标签导出 1:1 对应的 `107` 帧中间片段（直播时长 `1.77 s`，即源速的 `2.5×`），方便第 6 阶段按源帧号做子帧重映射。

### Motion Quality Gate 计分卡记录

`validate_motion.py`（默认 `weapon_2hand` `QualityGateContract`）输出的完整 `byomocap_v7_quality_scorecard.json`：

```json
{
  "action": "staff_skill_neo_polespin_v7_styled",
  "contract": "weapon_2hand",
  "frames": [1, 107],
  "fps": 60.0,
  "gameplay_contract": {
    "pass": true,
    "sweep_az_span_deg": 0.0,
    "min_req_az_deg": 0.0,
    "max_active_elev_deg": 90.0,
    "max_req_elev_deg": 90.0,
    "peak_angvel_dps": 0.0,
    "min_req_angvel_dps": 0.0,
    "max_tip_forward_m": 0.53
  },
  "biomechanics": {
    "pass": false,
    "max_wb_R_deg": 44.2,
    "max_wb_L_deg": 66.6,
    "max_tw_R_deg": 110.4,
    "max_tw_L_deg": 55.8,
    "min_chest_cm": 21.2,
    "min_sole_cm": -2.7
  },
  "weapon_lock": {
    "pass": true,
    "max_ge_R_cm": 0.0,
    "max_ge_L_cm": 0.0,
    "mean_hand_sep_cm": 52.0
  },
  "overall_pass": false
}
```

三项指标解读（对照 [docs/RETARGET_AND_IK.md](RETARGET_AND_IK.md#4-motion-quality-gate-automated-validator-scriptslocalvalidate_motionpy)）：
- **`weapon_lock: PASS`**：全程 `107` 帧右/左手径向握持误差均为 **`0.00 cm / 0.00 cm`**（平均握距 `52.0 cm`，阈值 `1.2 cm`）。
- **`biomechanics: FAIL`**：共有三项门禁指标超出常规地面站立默认阈值——左腕最大折角 **`66.6°`** 与右腕最大折角 **`44.2°`**（均超过 `35.0°` 上限），以及最低脚底高度 **`-2.7 cm`**（低于 `-2.0 cm` 下限）。前臂扭转角（右 `110.4°`、左 `55.8°`）属于仅记录不阻断的诊断指标，并非触发失败的原因。
- **`gameplay_contract: PASS`（在此场景下几乎无约束力）**：默认 `weapon_2hand` 契约中 `min_req_az_deg = 0.0°`、`min_req_angvel_dps = 0.0`、`max_req_elev_deg = 90.0°`，因此对静止竖立的长棍（仰角 `90.0°`、挥扫角 `0.0°`）基本不构成有效约束。

该配方以 `strict_quality_gate: false` 导出原始 `.glb` / `.blend` 素材，将起落姿态接地留给第 6 阶段处理。

---

## 6. 下游 Blender 编排：动作蒙太奇、14 人布娃娃物理与一镜到底运镜

独立的声明式 Blender Python 脚本直接读取第 4 阶段导出的 `.blend` / `.glb` 骨骼轨道，无需重新生成 AI 视频：

1. **动作蒙太奇与运动扭曲（`216` 帧，`3.60 s @ 60 fps`）**：
   - 文中 **action montage（动作蒙太奇）** 指时间轴片段切片与重组，**motion warping（运动扭曲）** 指根骨骼时序与轨道偏航曲线重映射。
   - 在第 4 阶段导出的 `107` 帧动作时间轴上，`f54.6–f60.0`（共 `5.4` 帧）截取了一组峰值到峰值的半周期窗口：姿态 A 蹬直保持（`54.6–56.0`）→ 双腿快速换腿（`56.0–58.0`）→ 反向姿态 B 蹬直保持（`58.0–60.0`）。蒙太奇脚本将该窗口往返镜像并变速展开为 **2.0 圈逆时针旋转** 中的 **8 次交替踢击**，落地朝向收正于 `0.0°`。
   - 起手段加入前后马步、右手两次翻掌“请”手势与三段式插棍（`6f` 快提 → `15f` 最高点蓄势 → `4f` 猛插），使棍尖**刺入地面 `0.24 m` 深**（`plant_depth_m: 0.24`），并生成边缘半径 `0.28 m` 的龟裂砸坑。
   - 旋转段叠加最大 `0.105 m` 的离心棍身弯曲。需要说明的是，成片最后的落地动作**并非**直接沿用 AI 参考视频中的竖棍落地姿态（`f106`，[`polespin_end_anchor_v2.jpg`](../showcase/keyframes/polespin_end_anchor_v2.jpg)），而是基于武打表演与战斗节奏需要，后期在 Blender 3D 骨骼空间中将拔棍后的落地收势重构为**双手斜横持棍防守架势**（倾角 `26°`，握距 `0.72 m`）。这一做法直观体现了 **AI 视频采集 + 3D 骨骼编辑互补**的工程价值：AI 视频负责生成高难度的自然空中动势，确定性 3D 编辑则在不重跑视频的前提下灵活打磨起落表演与实战架势。
2. **扫掠式 Hitbox/Hurtbox 碰撞与 14 人布娃娃物理**：
   - 群战脚本共生成 **14 名关节布娃娃对手**（`enemy_count: 12` 名围攻白模 + `2` 名 `featured_slots` 贴镜飞出冲锋者）；每名 `75 kg` 对手由 `11` 节 Bullet 6-DOF 刚体组成（总计 **`14 × 11 = 154` 个刚体构件**）。
   - 脚本根据每一脚扫过对应方位的帧号倒推冲锋起跑帧（围攻者 `2.25–3.00 m/s`，贴镜冲锋者 `3.75–3.95 m/s`），以 4 子步扫掠碰撞触发击飞。
   - 在慢动作窗口（`f107..156`）内，全部 **154 个刚体构件**被烘焙为连续四元数 F-Curve 并关闭实时 Bullet 整数帧步进，消除 `1/3×` 子帧运动模糊下的 `20 fps` 跳帧卡顿。
3. **连续一镜到底子弹时间运镜（`305` 帧，`5.08 s @ 60 fps`）**：
   - 单台虚拟摄影机围绕棍轴做主体锁定极坐标螺旋推拉（`yaw(w) = θ(w) + π`，俯仰钳制在 `[-18.0°, -16.6°]`，`roll = 0°`）。
   - 俯冲切入从 **角色旋转 `90°` 处**（`f111 = 88.8°`）开始，在 `90° → 180°` 区间施加 `C²` 平滑的 **`1.0× → 0.15× → 0.333×`** 速度缓降（将 `9` 个源帧舒展为 `39` 个输出帧）。
   - 在 **`180°–360°`** 区间，`22 mm` 广角镜头穿行于踢击双脚之间（命中处含 `0.24×` 微凝滞），随后平滑拉回全景防守定势。

---

## 7. 工程经验小结

1. **对齐视频生成器的原生帧数网格（`tela` MiniMax-H3 为 `17k + 5`），并为高速肢体交替留足慢放帧数（本例每脚 `19.0` 帧）。**
2. **发挥 AI 视频采集与 3D 骨骼编辑的互补优势**：用 `Ref2VA` + `GEM-SOMA` 采集单个稳定的空中动作周期，再回到 3D 骨骼空间编排多圈变速、起手表演与定制落地架势（如将视频中的竖棍落地重构为双手斜横持棍防守），全程无需重新生成视频。
3. **保持核心求解器通用**：竖棍世界轴锁定（`world_axis` 核心策略）与腿部风格化修饰（`--plugin`）均分层叠加在 `Weapon IK` 之上，无需向核心代码硬编码单一招式规则。
