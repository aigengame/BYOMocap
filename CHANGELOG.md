# Changelog

## [0.10.1](https://github.com/aigengame/BYOMocap/compare/v0.10.0...v0.10.1) (2026-12-29)


### Documentation

* **readme:** align subtitle and benchmark heading with About tagline ([#122](https://github.com/aigengame/BYOMocap/issues/122)) ([73cc734](https://github.com/aigengame/BYOMocap/commit/73cc73440ac5c87b5322099faa734afc8f6b45de))
* **showcase:** add 360-deg pole-spin flagship showcase and case study ([#125](https://github.com/aigengame/BYOMocap/issues/125)) ([cc559c7](https://github.com/aigengame/BYOMocap/commit/cc559c7d799ddaf242be89afa405437216bf097f))

## [0.10.0](https://github.com/aigengame/BYOMocap/compare/v0.9.0...v0.10.0) (2026-12-25)


### ⚠ BREAKING CHANGES

* **retarget:** Removed all legacy `Coupled IK` names with zero compatibility aliases:
    - Script: `scripts/local/retarget_coupled_ik.py` -> `scripts/local/retarget_motion.py`
    - ComfyUI node: `BYOMocapBlenderCoupledIK` -> `BYOMocapBlenderIKRetarget` (all 4 `workflows/comfyui/*.json` updated)
    - Solver ID: `solver="coupled_ik"` / `--solver coupled_ik` -> `solver="motion"` / `--solver motion`
    - Classes & constants: `CoupledIKRecipe` -> `MotionActionRecipe`, `COUPLED_IK_RECIPE_KEYS` -> `MOTION_RECIPE_KEYS`, `COUPLED_IK_MAX_SWIVEL_DEG` -> `TWO_HAND_MAX_SWIVEL_DEG`

### Features

* **pipeline:** add declarative 4-stage CLI pipeline orchestrator with RuntimeConfig ([#99](https://github.com/aigengame/BYOMocap/issues/99)) ([#105](https://github.com/aigengame/BYOMocap/issues/105)) ([fff6964](https://github.com/aigengame/BYOMocap/commit/fff69643c35f3a6f8ad5e086890973c3e19792b4))
* **pipeline:** add declarative tela+GEM-SOMA Jet Staff Thrust PipelineRecipe example ([#100](https://github.com/aigengame/BYOMocap/issues/100)) ([#106](https://github.com/aigengame/BYOMocap/issues/106)) ([6f9a7a6](https://github.com/aigengame/BYOMocap/commit/6f9a7a6470f8c400e5239a24b8f457597fd1a3f7))
* **pipeline:** adopt declarative PromptSpec in Jet thrust recipe and add Ref2VA example ([#111](https://github.com/aigengame/BYOMocap/issues/111)) ([ccd07ef](https://github.com/aigengame/BYOMocap/commit/ccd07efa05a57bb0053c95cf4c794a509da20a9a)), closes [#109](https://github.com/aigengame/BYOMocap/issues/109)
* **showcase:** add clean JET_SPEC-compliant Jet v2 leap_slam keyframes and 1080p video ([#114](https://github.com/aigengame/BYOMocap/issues/114)) ([f4e93fe](https://github.com/aigengame/BYOMocap/commit/f4e93fe100ef7da502a16ba9d770c256fe25996a))
* **showcase:** add sparkle-free 16:9 Ref2VA Jet v2 basketball drill clip and demo rig (BYORig64) retarget previews ([#115](https://github.com/aigengame/BYOMocap/issues/115)) ([c9f71af](https://github.com/aigengame/BYOMocap/commit/c9f71af50039be1ab68554728a81a799d4278f72))
* **video:** add model-agnostic PromptSpec contract and pluggable PromptFormatterRegistry ([#108](https://github.com/aigengame/BYOMocap/issues/108)) ([#110](https://github.com/aigengame/BYOMocap/issues/110)) ([07779b5](https://github.com/aigengame/BYOMocap/commit/07779b5471addca335048f2f17ce2a77789630bf))
* **video:** add multi-stage FLF2V splice, Ref2VA, and Viggle Swap modes to tela backend ([#98](https://github.com/aigengame/BYOMocap/issues/98)) ([#104](https://github.com/aigengame/BYOMocap/issues/104)) ([f88913d](https://github.com/aigengame/BYOMocap/commit/f88913d6e70b2e3554ecc2e0a4e6fbfa6beb18d6))
* **video:** add pluggable VideoBackend registry with tela single-stage I2V ([#97](https://github.com/aigengame/BYOMocap/issues/97)) ([#103](https://github.com/aigengame/BYOMocap/issues/103)) ([7fbe074](https://github.com/aigengame/BYOMocap/commit/7fbe074f1b0205e0cb17cbeed74f82450346534e))


### Bug Fixes

* **video:** align LightX2V 8-step LoRA filename, add Jet v2 thrust anchor, and sync example prompt ([#102](https://github.com/aigengame/BYOMocap/issues/102)) ([#107](https://github.com/aigengame/BYOMocap/issues/107)) ([edb465d](https://github.com/aigengame/BYOMocap/commit/edb465d106955b8897cebcc488d3bff294a0e745))


### Documentation

* **pipeline:** document Mode B 8 GB CLI composition, sync glossary/docs/SVG, and upgrade bilingual README ([#101](https://github.com/aigengame/BYOMocap/issues/101)) ([#117](https://github.com/aigengame/BYOMocap/issues/117)) ([2906f80](https://github.com/aigengame/BYOMocap/commit/2906f80c4adac66242a0217e25553d2db102df38))


### Code Refactoring

* **retarget:** replace Coupled IK terminology with IK Retargeting and Weapon IK ([#118](https://github.com/aigengame/BYOMocap/issues/118)) ([#119](https://github.com/aigengame/BYOMocap/issues/119)) ([3095562](https://github.com/aigengame/BYOMocap/commit/3095562d946a77af8561c1e7a682872491ccb0a4))

## [0.9.0](https://github.com/aigengame/BYOMocap/compare/v0.8.0...v0.9.0) (2026-12-22)


### ⚠ BREAKING CHANGES

* **colab:** Retired `--rclone-conf`, `--remote`, `--remote-root`, `--blender-remote`, `GemSomaOptions.{remote,rclone_conf}`, and `BYOMocapFlowHMR.rclone_remote`; legacy options now fail closed.

### Features

* **colab:** reuse Google Drive model caches across fresh Colab runtimes without repeated manual approval ([#92](https://github.com/aigengame/BYOMocap/issues/92)) ([ddf8eed](https://github.com/aigengame/BYOMocap/commit/ddf8eed06a361f799a46a6f8f518b02a9d2a1a45))


### Documentation

* link English/Chinese READMEs and published GitHub Releases to /byomocap/ ([#93](https://github.com/aigengame/BYOMocap/issues/93)) ([0ec6e60](https://github.com/aigengame/BYOMocap/commit/0ec6e605649fd537d185fe6889f67c1db1277fa0))


### Code Refactoring

* **colab:** retire rclone paths and standardize model cache on --drive-root ([#90](https://github.com/aigengame/BYOMocap/issues/90)) ([4d4e63f](https://github.com/aigengame/BYOMocap/commit/4d4e63f18d43f0bec5005321633e3df87018df87))

## [0.8.0](https://github.com/aigengame/BYOMocap/compare/v0.7.0...v0.8.0) (2026-12-21)


### ⚠ BREAKING CHANGES

* **extraction:** Replaces ambiguous --also-latest / --skip-latest CLI flags and coupled also_latest/use_latest booleans with canonical --checkpoint base|rl_smooth|both and --skip-rl-smooth, isolating upstream flowhmr_latest.ckpt at the model-loader boundary (zero pre-v1.0 compat shims).
* **contracts:** Removes all legacy Gate-4 / gate4 / G1-G4 / OVERALL_HARD_PASS contracts, CLI flags, stdout markers, scorecard JSON keys, and Blender G4_* datablocks in favor of Motion Quality Gate (QualityGateContract) with zero backward-compatibility shims (pre-v1.0 clean-cut).

### Bug Fixes

* address PR [#75](https://github.com/aigengame/BYOMocap/issues/75) promotion review findings (scorecard validation, benchmarks, and docs) ([#76](https://github.com/aigengame/BYOMocap/issues/76)) ([227f6a8](https://github.com/aigengame/BYOMocap/commit/227f6a88668a3416f5f15c80ae4238a564dade76))
* **colab:** constrain Option B PyTorch &lt;2.16 and preflight torch.jit.load ([#79](https://github.com/aigengame/BYOMocap/issues/79)) ([#82](https://github.com/aigengame/BYOMocap/issues/82)) ([0758b0e](https://github.com/aigengame/BYOMocap/commit/0758b0edff08ef146b3bc9ae8b44beaafbbf99e9))
* **colab:** drop legacy singular scorecard key from E2E summary ([#77](https://github.com/aigengame/BYOMocap/issues/77)) ([497069e](https://github.com/aigengame/BYOMocap/commit/497069e72f868d218e622561649a1373d406a689))
* **colab:** load verified DINOv3 Torch Hub cache offline without GitHub lookups ([#85](https://github.com/aigengame/BYOMocap/issues/85)) ([1cceece](https://github.com/aigengame/BYOMocap/commit/1cceece8419fa98defaa9688e7bb3f12a33ee431))
* **ik:** search every palm window before seeding arm continuity ([#86](https://github.com/aigengame/BYOMocap/issues/86)) ([0931a79](https://github.com/aigengame/BYOMocap/commit/0931a79203b1696dc31954edc1d9fb2b77389c23)), closes [#80](https://github.com/aigengame/BYOMocap/issues/80)


### Documentation

* **domain:** establish CONTEXT.md, AGENTS.md, and replace Domain 1/2/3 & Layer-2 terms ([#71](https://github.com/aigengame/BYOMocap/issues/71)) ([#73](https://github.com/aigengame/BYOMocap/issues/73)) ([2b89c83](https://github.com/aigengame/BYOMocap/commit/2b89c83b8287d69e7c7a8f04bf1d5809b4851f36))
* **readme:** unify 3D extraction benchmarks with GEM-SOMA telemetry and trim changelog prose ([#70](https://github.com/aigengame/BYOMocap/issues/70)) ([0110b4d](https://github.com/aigengame/BYOMocap/commit/0110b4d16a74d354c227d75e345d61b1edefd292))


### Code Refactoring

* **contracts:** replace Gate-4, G1-G4, and OVERALL_HARD_PASS with Motion Quality Gate ([#72](https://github.com/aigengame/BYOMocap/issues/72)) ([#74](https://github.com/aigengame/BYOMocap/issues/74)) ([cd1395d](https://github.com/aigengame/BYOMocap/commit/cd1395dc73c2abf16e1e5aa7936f050d3c4aed45))
* **extraction:** replace --also-latest with --checkpoint base|rl_smooth|both ([#78](https://github.com/aigengame/BYOMocap/issues/78)) ([6aa62b7](https://github.com/aigengame/BYOMocap/commit/6aa62b71c47eab19fd17136710e0f63c0a78407b))

## [0.7.0](https://github.com/aigengame/BYOMocap/compare/v0.6.1...v0.7.0) (2026-12-16)


### ⚠ BREAKING CHANGES

* **hygiene:** full-repo zero bare literals, ComfyUI generic defaults, AST guard & EN/ZH docs (#49 Slice 4) ([#65](https://github.com/aigengame/BYOMocap/issues/65))
* **core:** require --rig-profile on generate_test_rig and neutralize core staff naming ([#61](https://github.com/aigengame/BYOMocap/issues/61)) (#62)
* **strategies:** extract 7 combat weapon strategies to polearm_combat_plugin and consolidate strategy_params ([#57](https://github.com/aigengame/BYOMocap/issues/57)) (#60)
* **plugins:** Built-in posture_modifier 'overhead_torso_align' is removed from core; pass --plugin scripts/examples/polearm_combat_plugin.py and use 'polearm:overhead_torso_align'.
* **configs:** configs/defaults/, core single_hand_carry, and core combat Gate-4 defaults (linear_thrust, horizontal_sweep, vertical_cleave, guard_stance) are removed; load external combat contracts via --contract-pack or '<pack.json>#<name>'.
* **domain3:** typed Domain 3 contracts, Gate-4/policy defaults SSOT & zero bare literals (Issue #49 Slice 3) ([#54](https://github.com/aigengame/BYOMocap/issues/54))
* **domain2:** CanonicalMotion v3 clean-cut, typed Domain 2 config SSOT & zero bare literals (#49 Slice 2) ([#53](https://github.com/aigengame/BYOMocap/issues/53))
* **configs:** separate generic rig_profiles templates from concrete weapon examples ([#51](https://github.com/aigengame/BYOMocap/issues/51)) (#52)
* **contracts:** pure-stdlib contract_schemas SSOT and data-driven TestRig54 (#49 Slice 1) ([#50](https://github.com/aigengame/BYOMocap/issues/50))
* **contract:** upgrade CanonicalMotion v3 to 22-bone topology and align RigProfile contract (#42 Slice 1) ([#43](https://github.com/aigengame/BYOMocap/issues/43))

### Features

* **benchmark:** live Colab L4 2x2 E2E benchmark, real camera/contact fixtures, and promoted defaults ([#36](https://github.com/aigengame/BYOMocap/issues/36) Slice 5) ([#41](https://github.com/aigengame/BYOMocap/issues/41)) ([fdcc8da](https://github.com/aigengame/BYOMocap/commit/fdcc8da4ebc36a3d0535f44b43fb44f0c3ed7fa5))
* **benchmark:** refresh 22-bone Colab L4 GEM-SOMA fixtures, enforce 22-joint contract & sync EN/ZH docs ([#42](https://github.com/aigengame/BYOMocap/issues/42) Slice 4) ([#47](https://github.com/aigengame/BYOMocap/issues/47)) ([6b33f11](https://github.com/aigengame/BYOMocap/commit/6b33f112af4beeba46c3d9bf5b4e8eca55c44321))
* **comfyui:** add pluggable BYOMocapExtract3D node, 01_models/gem_soma cache, and docs ([#35](https://github.com/aigengame/BYOMocap/issues/35)) ([99b8607](https://github.com/aigengame/BYOMocap/commit/99b8607252ac6cc34e49fb7e176f05d68829d68b))
* **contract:** upgrade CanonicalMotion v3 to 22-bone topology and align RigProfile contract ([#42](https://github.com/aigengame/BYOMocap/issues/42) Slice 1) ([#43](https://github.com/aigengame/BYOMocap/issues/43)) ([f176cd0](https://github.com/aigengame/BYOMocap/commit/f176cd0ad4b9007dc3e1cdb4d04961f00d45018e))
* **extraction:** add GEM-SOMA GPU runner, A/B comparator, and Colab L4 benchmark ([#34](https://github.com/aigengame/BYOMocap/issues/34)) ([37f2c31](https://github.com/aigengame/BYOMocap/commit/37f2c310db31d2d55e1faa4d2d9f5a6fbcf749ca))
* **extraction:** add pluggable ExtractionBackend registry and CanonicalMotion v3 contract ([#33](https://github.com/aigengame/BYOMocap/issues/33)) ([f2231a0](https://github.com/aigengame/BYOMocap/commit/f2231a0eb5d3c65398520c53f745976cc3a67fde))
* **grounding:** add native foot_contact_prob contract, GEM-X extractor, and C1 weighted leg IK ([#36](https://github.com/aigengame/BYOMocap/issues/36) Slice 4) ([#40](https://github.com/aigengame/BYOMocap/issues/40)) ([6065d06](https://github.com/aigengame/BYOMocap/commit/6065d06f57357706500c6a6c6b7b199c26618811))
* **ik:** declarative ActionRecipe clavicle_mode with twist-free 2-DOF swing & auto-clavicle compensation ([#42](https://github.com/aigengame/BYOMocap/issues/42) Slice 3) ([#46](https://github.com/aigengame/BYOMocap/issues/46)) ([4ba664b](https://github.com/aigengame/BYOMocap/commit/4ba664b26a658920bea8c67b91bbb8e6bc2df582))
* **motion:** add FPS-invariant speed-adaptive zero-phase denoise strategy ([#36](https://github.com/aigengame/BYOMocap/issues/36) slice 1) ([#37](https://github.com/aigengame/BYOMocap/issues/37)) ([15a8103](https://github.com/aigengame/BYOMocap/commit/15a81038f950fd6880b5848cb84760390a234c49))
* **motion:** add pluggable 2D weapon-axis prior extractor ([#36](https://github.com/aigengame/BYOMocap/issues/36) slice 2) ([#38](https://github.com/aigengame/BYOMocap/issues/38)) ([57899f0](https://github.com/aigengame/BYOMocap/commit/57899f0b2c85a60ada71e217a68453317a2f38c6))
* **qa:** add virtual camera contract and SourceCam overlay QA ([#36](https://github.com/aigengame/BYOMocap/issues/36) slice 3) ([#39](https://github.com/aigengame/BYOMocap/issues/39)) ([fb37cd5](https://github.com/aigengame/BYOMocap/commit/fb37cd5b6a278fb2cf59fd77b24250dbd3beebbd))
* **rig:** align TestRig54 to strict BYORig64 superset contract with automated Blender guard ([#42](https://github.com/aigengame/BYOMocap/issues/42) Slice 2) ([#44](https://github.com/aigengame/BYOMocap/issues/44)) ([7d8ef07](https://github.com/aigengame/BYOMocap/commit/7d8ef07a974b77c78ff0ee9787c6410c2183d255))


### Bug Fixes

* address PR [#66](https://github.com/aigengame/BYOMocap/issues/66) promotion review P1/P2 findings, wire validation, and docs ([#68](https://github.com/aigengame/BYOMocap/issues/68)) ([6eca2d4](https://github.com/aigengame/BYOMocap/commit/6eca2d492cc5e1d4845e714dcec24ed92c286c5c))
* **ci:** fix cross-platform tests, headless Blender EGL/EEVEE QA controls, and dev CI ([#67](https://github.com/aigengame/BYOMocap/issues/67)) ([f434bc6](https://github.com/aigengame/BYOMocap/commit/f434bc61d33dc5305932af2d5c63a01a2cd89db0))


### Documentation

* **jet:** document 22-bone clavicle guardrail in JET_SPEC.md ([#48](https://github.com/aigengame/BYOMocap/issues/48)) ([6582568](https://github.com/aigengame/BYOMocap/commit/65825681dfc2c8960b00e9a85013b86f83fcdeb6))


### Code Refactoring

* **configs:** retire configs/defaults, split generic humanoid policy & topology Gate-4 baselines, and add runtime JSON layering ([#55](https://github.com/aigengame/BYOMocap/issues/55)) ([#58](https://github.com/aigengame/BYOMocap/issues/58)) ([e0356dd](https://github.com/aigengame/BYOMocap/commit/e0356dd11060d6ae8224336e5b1848d18cf71b55))
* **configs:** separate generic rig_profiles templates from concrete weapon examples ([#51](https://github.com/aigengame/BYOMocap/issues/51)) ([#52](https://github.com/aigengame/BYOMocap/issues/52)) ([f9e316d](https://github.com/aigengame/BYOMocap/commit/f9e316db4b25ec53d904ca5243012e7770e94d8b))
* **contracts:** pure-stdlib contract_schemas SSOT and data-driven TestRig54 ([#49](https://github.com/aigengame/BYOMocap/issues/49) Slice 1) ([#50](https://github.com/aigengame/BYOMocap/issues/50)) ([3d8bf6f](https://github.com/aigengame/BYOMocap/commit/3d8bf6f2b8d2760317cf6e7889d11c3232630326))
* **core:** require --rig-profile on generate_test_rig and neutralize core staff naming ([#61](https://github.com/aigengame/BYOMocap/issues/61)) ([#62](https://github.com/aigengame/BYOMocap/issues/62)) ([33aac91](https://github.com/aigengame/BYOMocap/commit/33aac919bd325f4767fd6b15b07080748a6a1ed4))
* **domain2:** CanonicalMotion v3 clean-cut, typed Domain 2 config SSOT & zero bare literals ([#49](https://github.com/aigengame/BYOMocap/issues/49) Slice 2) ([#53](https://github.com/aigengame/BYOMocap/issues/53)) ([89db0fb](https://github.com/aigengame/BYOMocap/commit/89db0fbf4aee95f758fcd78dbb516de38ae19b67))
* **domain3:** typed Domain 3 contracts, Gate-4/policy defaults SSOT & zero bare literals (Issue [#49](https://github.com/aigengame/BYOMocap/issues/49) Slice 3) ([#54](https://github.com/aigengame/BYOMocap/issues/54)) ([36f86dd](https://github.com/aigengame/BYOMocap/commit/36f86ddbd7d3f8118cdd8dd568e8934a71b7de0e))
* **hygiene:** full-repo zero bare literals, ComfyUI generic defaults, AST guard & EN/ZH docs ([#49](https://github.com/aigengame/BYOMocap/issues/49) Slice 4) ([#65](https://github.com/aigengame/BYOMocap/issues/65)) ([c7e9ff1](https://github.com/aigengame/BYOMocap/commit/c7e9ff1da453ebac40a3e8cc8ae1bb7accaff265))
* **plugins:** expose generic pre_weapon_solve modifier hook and extract overhead_torso_align to polearm_combat_plugin ([#56](https://github.com/aigengame/BYOMocap/issues/56)) ([#59](https://github.com/aigengame/BYOMocap/issues/59)) ([6348d72](https://github.com/aigengame/BYOMocap/commit/6348d72b94795a47786fbd75929dc8623a0608d5))
* **strategies:** extract 7 combat weapon strategies to polearm_combat_plugin and consolidate strategy_params ([#57](https://github.com/aigengame/BYOMocap/issues/57)) ([#60](https://github.com/aigengame/BYOMocap/issues/60)) ([fb68aa6](https://github.com/aigengame/BYOMocap/commit/fb68aa64bc742321d46be2ec32e51d669542a439))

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
