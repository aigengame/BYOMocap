# Third-Party Models, Datasets, and Licenses

`BYOMocap` source code, configuration templates, documentation, and synthetic mocap proxy specifications in this repository are licensed under the **MIT License** (`LICENSE`).

**No third-party model weights, proprietary body models, or commercial character meshes are distributed in this repository.** Users must obtain upstream weights independently and comply with each upstream project's license terms:

| Component | Upstream Project / Source | License / Usage Notes |
|---|---|---|
| **FlowHMR** | [`flowhmr/flowhmr`](https://github.com/flowhmr/flowhmr) / HuggingFace `fafsaf1/flowhmr-0.46B` | Upstream project license — check before commercial deployment |
| **SAM 3D Body (DINOv3)** | Meta [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) | Gated Meta license — requires explicit HuggingFace access approval |
| **AMASS Extended SMPL-H / MANO** | Max Planck Institute (`https://mano.is.tue.mpg.de/`) | Non-commercial research license by default; commercial use requires a license from MPI / Meshcapade |
| **WiLoR-mini** | [`warmshao/WiLoR-mini`](https://github.com/warmshao/WiLoR-mini) | **CC-BY-NC-ND 4.0** (non-commercial research license; depends on MANO hand model) |
| **YOLO26m** | Ultralytics [`Ultralytics/YOLO26`](https://huggingface.co/Ultralytics/YOLO26) | AGPL-3.0 / Ultralytics Enterprise license |
| **NVIDIA GEM-X (`GEM-SOMA`)** *(optional commercial-clean backend)* | [`NVlabs/GEM-X`](https://github.com/NVlabs/GEM-X) / HuggingFace [`nvidia/GEM-X`](https://huggingface.co/nvidia/GEM-X) | Code: Apache-2.0 (+ per-file `OpenMDW-1.1`, MIT, BSD-3, Meta `SAM License` notices); weights & ViTPose: NVIDIA Open Model License; DINOv3 backbone: Meta DINOv3 License. See [docs/EXTRACTION_BACKENDS.md](docs/EXTRACTION_BACKENDS.md) |
| **NVIDIA SOMA-X 0.3.3** *(optional)* | [`NVlabs/SOMA-X`](https://github.com/NVlabs/SOMA-X) | Apache-2.0 (SMPL-free parametric body model & assets) |
| **YOLOX-X HumanArt ONNX** *(optional)* | OpenMMLab MMPose | Apache-2.0 (person detector used by `GEM-X`) |
| **2xNomosUni SPAN SR** | HuggingFace [`Phips/2xNomosUni_span_multijpg_ldl`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl) | CC BY 4.0 (attribution required) |
| **ComfyUI** | [`comfyanonymous/ComfyUI`](https://github.com/comfyanonymous/ComfyUI) | GPL-3.0 (external visual orchestration framework; workflow JSON templates in this repo remain MIT) |
| **ComfyUI-VideoHelperSuite** *(optional)* | [`Kosinkadink/ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | GPL-3.0 (only required for legacy `VHS_*` workflow templates; built-in `BYOMocap` Custom Nodes have zero external ComfyUI extension dependencies) |
| **MiniMax-H3 (Open-Source 33B)** | HuggingFace [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) (`1280×704@24fps`, INT8 / BF16) | [`MiniMax-H3` License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) — excludes the EU, UK, Republic of Korea, and US (applies to model and outputs); separate authorization required if commercial products/services exceed USD 20M annual revenue (default E2E reference via ComfyUI `MiniMaxH3ImageToVideo` or native `tela_minimax_h3`; swappable for any `720p+` model) |
| **Sfumato `tela`** *(optional Mode B `8 GB+` video runtime)* | [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) | [**BUSL-1.1**](https://github.com/sfumato-ai/tela/blob/main/LICENSE) (source-available; free for personal & commercial use when the highest of annual revenue, total external funding, and annual operating budget is under USD 1M — executed externally as a subprocess binary; BYOMocap wrappers & presets remain MIT) |
| **MiniMax-H3 Acceleration LoRAs (`LightX2V` 8-step / `Pika` Flex Ref2VA)** *(optional)* | Upstream LoRA checkpoints (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`, `pika_h3_flex_ref2va_v1_bf16.safetensors`) | Both upstream model cards specify the [`MiniMax-H3` License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (same EU/UK/KR/US exclusions and USD 20M commercial revenue threshold); obtain weights independently; zero weights distributed in this repo |
| **Wan 2.1 / Wan 2.2** | [`Wan-Video/Wan2.1`](https://github.com/Wan-Video/Wan2.1) / [`Wan2.2`](https://github.com/Wan-Video/Wan2.2) | Apache-2.0 (optional video generator) |
| **Blender** | Blender Foundation (`Blender 5.2 LTS`) | GPL-3.0 (executed externally via CLI; standalone Python scripts in this repo remain MIT) |
| **Mixamo** *(optional Source B)* | Adobe Mixamo (`https://www.mixamo.com/`) | External user-supplied optical-mocap FBX source — **zero raw Mixamo `.fbx` files are distributed in this repository**; users must obtain clips directly under Adobe / Mixamo terms |

## Showcase Media Notice
- `showcase/actor_ref/`, `showcase/keyframes/`, and `showcase/videos/input_*.mp4` are synthetic virtual mocap actor (`Jet`) references, keyframe anchors, and generated studio-style videos produced to verify and demonstrate the Source A (AI video) pipeline.
- `showcase/videos/blender_*.mp4`, `showcase/videos/sidebyside_*.mp4`, `showcase/videos/triptych_*.mp4`, `showcase/videos/hero_*.gif`, and `showcase/charts/ab_keyframes_*.png` demonstrate retargeting output on a demo martial-arts character rig for both Source A (AI video) and Source B (external Mixamo FBX retargeted via `scripts/local/retarget_fbx.py`). Neither raw Mixamo `.fbx` files nor the demo character mesh / `.blend` project file are redistributed in this repository.
