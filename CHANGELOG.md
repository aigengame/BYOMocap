# Changelog

## [0.6.1](https://github.com/aigengame/BYOMocap/compare/v0.6.0...v0.6.1) (2026-12-08)


### Features

* **retarget:** add 3-DOF IK-guided weapon carry & Mixamo locomotion showcase ([#31](https://github.com/aigengame/BYOMocap/issues/31)) ([ecd3574](https://github.com/aigengame/BYOMocap/commit/ecd35743c8809f4982defa15bfec75c7ad5dd4e5))


### Bug Fixes

* **ci:** Windows compatibility, Python 3.12 matrix & headless Blender 5.2 CI ([#29](https://github.com/aigengame/BYOMocap/issues/29)) ([86b8b59](https://github.com/aigengame/BYOMocap/commit/86b8b59c99ba9ebb8892db4ac60d26a00066d87f))

## [0.6.0](https://github.com/aigengame/BYOMocap/compare/v0.5.3...v0.6.0) (2026-12-08)


### ⚠ BREAKING CHANGES

* **contracts:** fail-closed Gate-4, unified ActionRecipe validation, FBX timing_knots & WeaponSocket ([#24](https://github.com/aigengame/BYOMocap/issues/24))

### Features

* **contracts:** fail-closed Gate-4, unified ActionRecipe validation, FBX timing_knots & WeaponSocket ([#24](https://github.com/aigengame/BYOMocap/issues/24)) ([2c73d0d](https://github.com/aigengame/BYOMocap/commit/2c73d0db9da631bfb97f07e3d6238b2c825c46ed))

## [0.5.3](https://github.com/aigengame/BYOMocap/compare/v0.5.2...v0.5.3) (2026-12-08)


### Features

* **retarget:** add generic FBX/Mixamo retargeter for dual-source motion loop ([#15](https://github.com/aigengame/BYOMocap/issues/15)) ([8e4b021](https://github.com/aigengame/BYOMocap/commit/8e4b021b2f23ccb47e3e87daf1cc644da7d51c72))


### Documentation

* **readme:** polish Chinese README terminology and prose ([#12](https://github.com/aigengame/BYOMocap/issues/12)) ([47a4b91](https://github.com/aigengame/BYOMocap/commit/47a4b91288d95b2c0973547d1e22a83e2d753763))
* **readme:** tighten over-expanded term glosses in Chinese README ([#14](https://github.com/aigengame/BYOMocap/issues/14)) ([507c716](https://github.com/aigengame/BYOMocap/commit/507c716f01ca5418ee9856fcc140c67bfe1839b7))

## [0.5.2](https://github.com/aigengame/BYOMocap/compare/v0.5.1...v0.5.2) (2026-12-06)


### Documentation

* remove pre-v1.0 backward-compatibility wording ([#10](https://github.com/aigengame/BYOMocap/issues/10)) ([2792c48](https://github.com/aigengame/BYOMocap/commit/2792c4804e12aae8ccd638d01456dcfe3c9f870c))

## [0.5.1](https://github.com/aigengame/BYOMocap/compare/v0.5.0...v0.5.1) (2026-12-06)


### Features

* **export:** add animation-only --anims-out export and Godot 4 engine contract ([#8](https://github.com/aigengame/BYOMocap/issues/8)) ([8f2b5a2](https://github.com/aigengame/BYOMocap/commit/8f2b5a227d009c4f3611a883e6830f80794f1f50))

## 0.5.0 (2026-12-05)


### Features

* **comfyui:** add dual-mode ComfyUI Custom Nodes, MiniMax-H3 CLI, test rig generator, and E2E verifier ([aa43070](https://github.com/aigengame/BYOMocap/commit/aa430706f378fbb0ab7b9328783815281f42b571))
* **comfyui:** add Pattern B 2-stage FLF2V splicer CLI/node, L4-verified workflow, and canonical 01_models/body_models layout ([dc6c065](https://github.com/aigengame/BYOMocap/commit/dc6c06522ae8890dc9f1693e93d2cba12dd7322d))
* **comfyui:** dual-mode full ComfyUI E2E custom nodes & Colab L4-verified MiniMax-H3 workflows ([c65b1ad](https://github.com/aigengame/BYOMocap/commit/c65b1ad87b8c3ce22c0627ff98549cf20d9b328f))
* **comfyui:** finalize Colab L4-verified full E2E pipeline, OOM/PyTorch fixes, workflows, and dual-mode docs ([ef10260](https://github.com/aigengame/BYOMocap/commit/ef10260ecc8120c767076536473a1dc080edd058))
* **devx:** add uv environment management, PR CI matrix, and release-please ([#5](https://github.com/aigengame/BYOMocap/issues/5)) ([7738af8](https://github.com/aigengame/BYOMocap/commit/7738af836b93da0a492a94ab20a9600aba4fcea1))
* initial release of BYOMocap zero-actor generative 3D motion pipeline ([14c70f1](https://github.com/aigengame/BYOMocap/commit/14c70f13fc3fb41c9f33e42de2fc9ea4086cffdf))


### Bug Fixes

* **pipeline:** address PR [#4](https://github.com/aigengame/BYOMocap/issues/4) adversarial review & sanitization findings ([5afd17c](https://github.com/aigengame/BYOMocap/commit/5afd17c24d24f05b80aaa231fd94884bacdd583f))
* **pr1:** address adversarial review blockers and majors (1A + 2A) ([bef0432](https://github.com/aigengame/BYOMocap/commit/bef04322b988405c4d74062e111a106ad36f54ef))
* **pr2:** address all adversarial review blockers, majors, and minors (B1-B4, M1-M7, m1-m5) ([81f7d3b](https://github.com/aigengame/BYOMocap/commit/81f7d3bb772ad99d27f1bfce56b137d76e00b2e0))


### Documentation

* align orchestration claims to ComfyUI (01-03) + Headless CLI (04-06) with Custom Nodes extensibility ([557dacd](https://github.com/aigengame/BYOMocap/commit/557dacd3920a9a3e3e0c19cde8d9c14ba1da8776))
* **architecture:** separate functional domains, ComfyUI orchestration, and compute topology ([f52def0](https://github.com/aigengame/BYOMocap/commit/f52def04cc42d1b45b4b8a341ffacfc06da786d7))
* **brand:** align BYOMocap to Build Your Own Mocap and Virtual-Actor slogan across READMEs and SVGs ([f5c40d0](https://github.com/aigengame/BYOMocap/commit/f5c40d0f5305e5702b0036370815c0799841103b))
* decouple video model openness from hosted API vs self-hosted access modes ([1ef25be](https://github.com/aigengame/BYOMocap/commit/1ef25beb692a356aa1aae109a200513ab741a8d3))
* list video models without prescribing hosting mode and scope Drive cache to Colab ([41016f2](https://github.com/aigengame/BYOMocap/commit/41016f262332d7aa529f4be2746bd7fbf5f6e166))
* **pipeline:** integrate ComfyUI orchestration, Step 1-7 Quick Start, and video gen workflows ([3f62131](https://github.com/aigengame/BYOMocap/commit/3f62131e8f896f8526664f87d6bce97df1a2d7ea))
* **pipeline:** integrate ComfyUI orchestration, Step 1–7 Quick Start, and AI video generation guide ([a2c00ce](https://github.com/aigengame/BYOMocap/commit/a2c00ce2ba3d3afa37cae9f9c17815e340bf0d3c))
* **readme:** center AI Mocap Pipeline slogan and widen hero banner to 100% ([44f482c](https://github.com/aigengame/BYOMocap/commit/44f482cd44f8bf030e79f1466c8bd10016e1ece6))
* **readme:** define Jet in lead quote (Version B) and deduplicate intro paragraph ([f4fd868](https://github.com/aigengame/BYOMocap/commit/f4fd868dcc6499891267c0d48e42be8db6b4f40d))
* **readme:** define Jet in lead quote and remove duplicate qualifier in following paragraph ([08166ec](https://github.com/aigengame/BYOMocap/commit/08166ec0a0e4706c28a9aceecbb8998f5a678e21))
* **readme:** remove redundant Local CUDA / Colab GPU repetitions ([3b58fcf](https://github.com/aigengame/BYOMocap/commit/3b58fcf94456766e1f6212968eae1d061b3c8d8b))
* **readme:** split intro paragraphs out of blockquote and deduplicate Jet Showcase heading ([7803595](https://github.com/aigengame/BYOMocap/commit/7803595326e67e1d214aeef5c4cc6e27c8dbaadf))
* rename ACTOR_PROXY_SPEC.md to JET_SPEC.md and update all references ([fa45fa0](https://github.com/aigengame/BYOMocap/commit/fa45fa01102d6e7916101a97e84634e24e3b7f42))
* **showcase:** add Section 2 Directing Jet keyframes (I2V & 2-stage FLF2V) and group Jet In Action ([eb16d2f](https://github.com/aigengame/BYOMocap/commit/eb16d2ff95d5ed17c0f8e21115dcb10dd9273b05))
* **showcase:** add Section 2 Directing Jet keyframes and restructure Jet In Action ([956c04f](https://github.com/aigengame/BYOMocap/commit/956c04f23d20e5745e53b3444e8ca5e60a305b83))
* **showcase:** name canonical virtual mocap actor Jet and elevate Jet to Showcase [#1](https://github.com/aigengame/BYOMocap/issues/1) ([5e06f3c](https://github.com/aigengame/BYOMocap/commit/5e06f3c96686ce68959778322e628b15a19eb8ee))
* **step2:** clarify MiniMax-H3 as Showcase reference and Wan JSON as wiring example ([eb3fe2b](https://github.com/aigengame/BYOMocap/commit/eb3fe2b609a85fb8c58767a2f792090bdb969eff))


### Miscellaneous Chores

* **release:** set initial release version to 0.5.0 ([#7](https://github.com/aigengame/BYOMocap/issues/7)) ([f28e28e](https://github.com/aigengame/BYOMocap/commit/f28e28e465c0edd4c983c2f546b70deafc72b219))
