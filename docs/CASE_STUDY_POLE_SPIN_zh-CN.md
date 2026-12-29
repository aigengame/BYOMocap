# 实战案例复盘：在 8 GB 显卡上跑通 360° 绕棍旋踢（从 3D Previs 到一镜到底）

[English](CASE_STUDY_POLE_SPIN.md) | **简体中文** | **[官网交互展示](https://aigengame.xyz/zh/byomocap/)** | **[8 GB 本地 CLI 指南](CLI_PIPELINE.md)**

![8 帧连续运镜分镜图 —— 旋转 90° 切入足间 180°–360° 子弹时间环绕](../showcase/charts/story_polespin_onetake_8f.jpg)

- **随仓展示视频（`showcase/videos/`）**：
  - [60fps 一镜到底群战成片（`5.08 s`）](../showcase/videos/combat_polespin_onetake.mp4)
  - [三幕全管线拆解片（`8.2 s`：上游 3D Previs → BYOMocap 第 1–4 阶段核心 → 下游蒙太奇与物理）](../showcase/videos/breakdown_polespin_pipeline.mp4)
  - [第 1–4 阶段逐帧同步重定向对比（`Jet v2` 1080p vs. `0.00 cm` Weapon IK）](../showcase/videos/sidebyside_polespin_retarget.mp4)

---

## 1. 为什么用“360° 绕棍旋踢”做极限压力测试？

对于行走、奔跑、翻滚等基础移动，直接用 `scripts/local/retarget_fbx.py` 批量重定向 Mixamo / 光学动捕 FBX 既快又稳。独立团队真正卡壳的是**高辨识度招牌武打技能**：受《黑客帝国 2》公园群战启发的“插棍水平悬空旋转 + 双腿反相交替连踢”在商业动作库中根本买不到，纯手 K 又极耗工时。

在 **8 GB 消费级显卡** 的单目视频转 3D 动捕管线中，这一动作同时叠加了四类典型失效场景：
1. **持续 `360°` 自遮挡**：角色水平绕棍旋转时，四肢与躯干高频交替遮挡，单目深度极易前后翻转。
2. **闭链双手刚性接触**：双手必须稳锁在竖直长棍上；微小的 IK 漂移就会演变为沿棍垂直下滑、双手间距伸缩或棍身穿头。
3. **高频反相交替踢击**：空中双腿必须呈现“一腿完全蹬直、另一腿紧收蓄力”的交替节奏，而非僵硬劈叉或空中踏步。
4. **多圈连招与镜头交互**：实战演出需要舒展的起手/收势架势、多圈爆发节奏、受击物理反馈与不眩晕的连续运镜。

### 显式架构职责边界（Core vs. Upstream / Downstream）

为保持模块正交，本案例严格划分 **上游引导输入**、**BYOMocap 核心管线（第 1–4 阶段，MIT）** 与 **下游 Blender 场景编排**：

| 层级 | 职责归属 | 覆盖阶段与交付产物 |
|---|---|---|
| **上游引导输入** *（Blender）* | 固定机位几何、`107f` `0.5×` 慢放旋转时序、双腿反相节奏，以及 3 张 `Jet v2` 参考图 | `3D Previs` 引导视频（`107f @ 24 fps`）+ [`proxy_actor_v2_turnaround_3view.png`](../showcase/actor_ref/proxy_actor_v2_turnaround_3view.png) + 第 `0` / `106` 帧关键帧锚点（`Keyframe Anchors`） |
| **BYOMocap 核心（第 1–4 阶段）** *（本仓库，MIT）* | 在 **8 GB 消费级 CUDA 显卡** 本地跑通 `视频生产域` → `动作恢复域` → `重定向域` | `PipelineRecipe` 与 `PromptSpec`（`minimax_h3_ref2va`）→ `tela_minimax_h3` INT8 `Ref2VA` → `2xNomosUni` `1080p SPAN` → 商用友好 `GEM-SOMA`（`CanonicalMotion v3`）→ 无头 Blender 5.2 `IK Retargeting`（`weapon-2hand` `Weapon IK`、`Motion Quality Gate` 及加载外部插件的 `--plugin` `StrategyPlugin` 扩展钩子）→ 可编辑 `60fps` `.glb` / `.blend` 动作片段 |
| **下游场景编排** *（外部声明式 Blender 脚本）* | 基于 BYOMocap 导出的标准 `.glb` / `.blend` 骨骼轨道，完成连招剪辑、刚体群战物理与一镜到底运镜 | `216f`（`60fps`）两圈八连踢动作蒙太奇（`Action Montage`）与 `Motion Warping`、12 名角色扫掠式 `Hitbox / Hurtbox` 检测与 Bullet 6-DOF 布娃娃物理（烘焙为四元数曲线 `Quaternion F-Curves`）、以及连续子弹时间（`Bullet-Time`）运镜 |

> **资产合规说明**：遵循仓库规范，本仓库**不分发任何第三方或演示角色 `.blend` / `.glb` 网格**。第 1–4 阶段涉及的全部核心机制（`run_pipeline.py`、`PromptSpec`、`tela_ref2va_spectral_int8.json`、`run_extract.py --backend gem_soma`、`retarget_motion.py`、`Weapon IK` 与 `--plugin` `StrategyPlugin`）均内置于 BYOMocap 核心仓库。

---

## 2. 上游 `3D Previs`：为什么“单圈慢放引导”优于单通直出？

早期迭代踩过两个典型误区：
1. 试图在灰模 Previs 中硬摆精细武术姿态，同时向视频模型注入 4 张中间关键帧强约束，结果过强的中间帧锁定导致第 3 帧背景跳变、空中踢腿僵硬漂浮。
2. 试图在约 100 帧视频里强塞两圈高速旋转与 6–8 次踢腿，导致单次踢击仅分到不到 2 个视频 VAE 时间 token，直接引发多腿伪影与踢击残影。

将 **`3D Previs` 的职责边界** 收敛后，两条死锁同时解开：
- **`3D Previs` 严格负责**：固定相机内外参、空间构图、起跳/滞空/落地帧数，以及双腿反相伸缩的相位节奏。
- **`3D Previs` 刻意留白**：肌肉张力、躯干微姿态与动作质感，交由 `Ref2VA` 在 `Jet v2` 身上自然补全。

经实测验证的 Previs 关键参数：
- **贴合模型原生帧长**：`107` 帧 @ `24 fps`（严格对齐 MiniMax-H3 `12k + 11` 原生时间网格 `k = 8`，避免时间重采样模糊）。
- **相机几何**：`45 mm` 焦距（`36 mm` 传感器），相机位于 `[0.0, -6.20, 2.75]` 看向 `[0.0, 0.0, 1.05]`（实算俯角 **`15.3°`**；早期预设名沿用 `12deg` 标签）。这一轻微俯角既能在深度上拉开前后双腿，又不会因俯拍过陡而压扁竖棍与人体轮廓。
- **单圈 `0.5×` 闭合慢放**：从 `-30°` 转至 `+330°`，首尾帧（`f000` 与 `f106`）均精确闭合于 `0.0°` 正对镜头朝向，空中旋转 `76` 帧（每帧 `4.2°`）。
- **时间 Token 预算**：`76` 帧滞空分配 `4` 次反相交替踢击，**每脚享有 `19.0` 帧（`≈ 4.75` 个视频 VAE 时间 token）**，清晰保留“蹬直定格—快速换腿”的几何结构。

---

## 3. 第 1–2 阶段（`Video Production Domain`）：`PromptSpec`、`Jet v2` 锚点与 8 GB `Ref2VA`

直接用宽袍大袖、戴斗笠的最终角色生成视频会严重破坏腕部、膝部与单目深度恢复。BYOMocap 统一通过虚拟动捕演员 **`Jet`（`v2` 规范，见 [docs/JET_SPEC.md](JET_SPEC.md)）** 采集动作——墨黑紧身衣、10 处青色关节环、银色骨盆带、高辨识裸手与双端橙标刚性长棍。

### 声明式 `PipelineRecipe` 绑定（`pins: "none,0,106"`）

在 `PipelineRecipe` 中，`video_gen`（`backend: "tela_minimax_h3"`，`mode: "ref2va"`，`preset: "configs/video_presets/tela_ref2va_spectral_int8.json"`）同时传入 **3 张参考图** 与 `107f` `3D Previs` 引导视频，并设置 `pins: "none,0,106"`：
1. `proxy_actor_v2_turnaround_3view.png`（`none` —— 不绑定帧号的身份三视图，在 `360°` 旋转全程锁定 `Jet v2` 外观与 10 处青色关节环）。
2. 起势关键帧锚点（`0` —— 锁定 `f000` 正面握棍起势）。
3. 落地关键帧锚点（`106` —— 锁定 `f106` 正面落地收势，将中间 `1..105` 帧完全交给 Previs 运动引导）。

`PromptFormatterRegistry`（`minimax_h3_ref2va`）自动校验并编译结构化 `PromptSpec` YAML，在 **8 GB 消费级 CUDA 显卡** 本地生成 `720p` 慢放视频，随后经第 2 阶段 `2xNomosUni SPAN`（`crf: 15`）确定性超分至 `1920×1080` 参考视频（零手指幻觉）。

### 关键架构拐点：把 `Ref2VA` 当作高纯度“动作片段采集器”，而非成片剪辑器

在 `v1`–`v6` 六轮单通直出尝试中，要求单次视频生成同时搞定“武术起手 + 两圈高速旋转 + 八次踢击 + 落地防守”会撞上三重死锁：
- 提高角速度会触发“多出第 3 条腿”或长棍在胸背之间瞬移的拓扑伪影；
- 降为 `0.5×` 慢放能保住解剖结构清晰，但直接播放缺乏实战打击爆发力；
- 每次调整起手或落地架势都必须重新生成整段视频（单轮耗时 3 分钟以上），迭代反馈极慢。

`v7` 的破局点在于职责切分：**只让 `Ref2VA` 采集 1 圈遮挡稳定的 `0.5×` 慢放参考视频（`107f`）**，将旋转圈数、出腿快慢曲线及起落架势全部交回确定性的 3D 骨骼空间编排。

---

## 4. 第 3 阶段（`Motion Recovery Domain`）：商用友好 `GEM-SOMA` 实测遥测

通过 `ExtractionBackendRegistry`（`scripts/local/run_extract.py --backend gem_soma --commercial-only`）在静态机位模式下单通提取 77 关节全身与手部姿态（`somaskel77`），输出骨骼无关的 Y-up 22 关节 **`CanonicalMotion v3`** `.npz` 文件。

8 GB 本地显卡第 3 阶段实测遥测（`#116`）：
- **后端与授权层级**：`gem_soma`（声明为 `commercial_clean` 层级；零 SMPL-H、MANO、WiLoR CC-BY-NC-ND 或 Ultralytics AGPL 依赖；商业发布须遵守 [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) 所列 NVIDIA Open Model、Apache-2.0 与 Meta SAM/DINOv3 条款）
- **GPU 峰值显存**：**`5.58 GiB`**
- **第 3 阶段耗时**：模型推理 `113.17 s` / **阶段总计 `135.68 s`** *（第 1、2、4 阶段在同一 8 GB 显卡跑通，该轮未单独记录分阶段耗时与第 1 阶段峰值显存）*
- **左右手几何有效率（L / R）**：全程 **`100.0% / 100.0%`**

---

## 5. 第 4 阶段（`Retargeting Domain`）：闭链 `Weapon IK`、`StrategyPlugin` 与门禁透明审计

将水平悬空旋转重定向至 64 骨 `Pure-LBS` 武者角色（`BYORig64`）时，常规 FK 或普通四肢 IK 暴露出四项结构性缺陷：
1. **水平俯仰下的 180° 朝向翻转**（`Jet` 朝向镜头，目标角色翻转背对镜头）；
2. **沿棍垂直下滑**（旋转过程中角色持续向地面滑落，末尾突然弹回）；
3. **旋转中段棍身穿头**；
4. **刚性长棍上的双手握距漂移**。

### BYOMocap 重定向域的根因级解法

- **武器优先闭链 `Weapon IK`（`weapon-2hand` 模式）**：`retarget_motion.py` 先锁定竖直长棍轴线与固定握距，再反求左右手握持目标、解析式 `Two-Bone IK` 臂链与锁骨抬升，并将轨道旋转中心与垂直锚点对齐棍轴基准，一次性消除垂直滑棍、棍身穿头与握距漂移。
- **零核心侵入的 `--plugin` `StrategyPlugin` 扩展**：针对宽裤造型吃掉腿部屈伸视觉对比度的问题，编写外部 `StrategyPlugin`（`stylized_limb_contrast_plugin.py`）并通过 `--plugin` CLI 参数注入，在不修改核心求解器一行代码的前提下增强蹬直腿与蓄力腿的张力反差。

### `Motion Quality Gate`（`QualityGateContract`）完整计分卡披露

| 门禁维度 | 判定 | 实测指标（`107` 帧 @ `60 fps` 导出） |
|---|---|---|
| **`gameplay_contract`** | **PASS** | `max_active_elev_deg: 90.0°`，`max_tip_forward_m: 0.53 m` |
| **`weapon_lock`**（`weapon_2hand`） | **PASS** | **`max_ge_R_cm: 0.00 cm`**，**`max_ge_L_cm: 0.00 cm`**，**`mean_hand_sep_cm: 52.0 cm`** |
| **`biomechanics`** *（常规地面默认阈值）* | **FAIL** | `max_wb_L_deg: 66.6°`（右腕 `44.2°`），`max_tw_R_deg: 110.4°`（左臂 `55.8°`），`min_chest_cm: 21.2 cm`，`min_sole_cm: -2.7 cm` |
| **`overall_pass`** | **`false`** | 以 `strict_quality_gate: false` 导出单圈基础动作素材 |

**为何透明披露 `biomechanics: FAIL`？** 默认 `biomechanics` 阈值面向双脚落地的常规挥砍设定；水平悬空绕棍（类似“人体旗帜”）在物理上必然产生更大的手腕背伸折角（`66.6°`）与前臂旋前/旋后扭转（`110.4°`），而 `-2.7 cm` 最低脚底高度反映了蒙太奇接地前的落地下沉。以 `strict_quality_gate: false` 导出保留 `0.00 cm` 武器锁定的单圈 `.glb` / `.blend` 素材后，起落接地与手腕过渡在下游 `Action Montage` 中统一收口。

---

## 6. 下游场景编排：从可编辑 `.glb` 素材到 `60fps` 一镜到底群战

得益于 BYOMocap 输出标准可编辑 `DEF-*` 骨骼轨道（`.glb` / `.blend`），下游声明式 Blender 脚本无需重新生成任何 AI 视频即可完成整场武打编排：

1. **`Action Montage` 与 `Motion Warping`（`216` 帧，`3.60 s @ 60 fps`）**：
   - 截取最干净的单次交替踢周期（`f54.6–f60.0`），在 **2.0 圈逆时针旋转** 中循环编排 **8 次交替踢击**，并通过轨道偏航扭曲（`orbit_warp`）使落地精确收正于 `0.0°` 正对镜头。
   - 接入前后马步单手持棍双“请”起势、三段式提棍砸坑（`6f` 快提 → `15f` 慢蓄 → `4f` 插地 `0.24 m` + `4f` 顿帧）、右手划弧逐指展开抓棍过渡、最大 `0.105 m` 的离心动态弯棍，以及落地拔棍后的 `26°` 斜横持棍防守姿态。
2. **扫掠式 `Hitbox / Hurtbox` 检测与 12 人 `Ragdoll Physics`**：
   - 根据每一脚扫过对应方位的精确帧号，反推 12 名 11 节 Bullet 6-DOF 刚体布娃娃（`75 kg`，`2.25–3.00 m/s` 匀冲）的生成半径与起跑帧，实现“人到脚到”的 4 子步扫掠碰撞击飞。
   - 将慢动作窗口（`f107..156`）内全部 **154 个刚体构件烘焙为连续四元数曲线（`Quaternion F-Curves`）** 并关闭实时整数帧刚体步进，彻底消除 `1/3×` 子帧慢放与 6-Step EEVEE 运动模糊下的 `20 fps` 卡顿。
3. **连续一镜到底 `Bullet-Time` 运镜（`305` 帧，`5.08 s @ 60 fps`）**：
   - 以单台围绕棍轴极坐标螺旋推拉的主体锁定虚拟摄影机（`yaw(w) = θ(w) + π`，俯仰钳制于 `[-18.0°, -16.6°]`，`roll = 0°`）替代生硬的多机位跳切，消除飞越目标点时的“低头盯地板”奇点与主体出画。
   - 将俯冲切入起点推迟至**角色旋转 `90°` 处（`f111 = 88.8°`）**以完整保留全景起旋轮廓，在 `90° → 180°` 区间构造 `C²` 平滑的 **`1.0× → 0.15× → 0.333×`** 子弹时间缓降曲线（将 9 个源帧舒展为 39 个输出帧），随后无缝衔接到 **`180°–360°` 足间环绕特写**（`22 mm` 广角 + `0.24×` 命中微凝滞），最终平滑拉回全景横棍防守。

---

## 7. 面向独立游戏与技术美术的核心工程经验

1. **用 `3D Previs` 锁定机位几何与时间 Token 预算（高速肢体节拍建议每拍预留 `≥ 4–5` 个视频 VAE 时间 token）**，配合 `Jet v2` + `PromptSpec` 从源头为单目 3D 提取提供低遮挡信号。
2. **对高难复合招式，把 `Ref2VA` + `GEM-SOMA` 定位为“高纯度单周期 3D 动作采集器”**，把多圈节奏、爆发力变速与起落编排交给确定性的 3D `Action Montage` / `Motion Warping`。
3. **坚持闭链 `Weapon IK`（`0.00 cm` 握持误差）与外部 `--plugin` `StrategyPlugin` 非侵入扩展**，让可编辑 `anim_*.glb` 契约无缝衔接到 Blender 编排或 Godot 4 `AnimationLibrary`。
