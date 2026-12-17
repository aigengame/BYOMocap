# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings present in `aigengame/BYOMocap`.

| Label in mattpocock/skills | Label in our tracker | Status | Meaning |
| --- | --- | --- | --- |
| `needs-triage` | *(unconfigured)* | Not created in repo | Maintainer needs to evaluate this issue |
| `needs-info` | *(unconfigured)* | Not created in repo | Waiting on reporter for more information |
| `ready-for-agent` | *(unconfigured)* | Not created in repo | Fully specified, ready for an AFK agent |
| `ready-for-human` | *(unconfigured)* | Not created in repo | Requires human implementation |
| `wontfix` | `wontfix` | Live | Will not be actioned |

When a role is marked *(unconfigured)*, do not pass it to `gh issue edit --add-label` until maintainers create the label in GitHub (existing live labels in this tracker include standard labels `bug`, `documentation`, `duplicate`, `enhancement`, `good first issue`, `help wanted`, `invalid`, `question`, `wontfix`, plus scope labels `area: proxy-actor`, `area: colab-extraction`, `area: hand-fusion`, `area: blender-ik`, `area: rig-profile`, `area: comfyui-workflow`, `upstream-models`).

Edit the mapping column once maintainers create or map additional triage labels.
