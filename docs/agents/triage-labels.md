# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the live label strings configured in `aigengame/BYOMocap`.

| Label in mattpocock/skills | Label in our tracker | Status | Meaning |
| --- | --- | --- | --- |
| `needs-triage` | `needs-triage` | Live | Maintainer needs to evaluate this issue |
| `needs-info` | `needs-info` | Live | Waiting on reporter for more information |
| `ready-for-agent` | `ready-for-agent` | Live | Fully specified, ready for an AFK agent |
| `ready-for-human` | `ready-for-human` | Live | Requires human implementation |
| `wontfix` | `wontfix` | Live | Will not be actioned |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding live label string from this table. Additional repo scope labels (`area: proxy-actor`, `area: colab-extraction`, `area: hand-fusion`, `area: blender-ik`, `area: rig-profile`, `area: comfyui-workflow`, `upstream-models`) and standard labels (`bug`, `documentation`, `duplicate`, `enhancement`, `good first issue`, `help wanted`, `invalid`, `question`) may be combined alongside triage labels.
