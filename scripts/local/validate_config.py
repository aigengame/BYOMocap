#!/usr/bin/env python3
"""BYOMocap — Blender-Free Declarative Config Validator CLI (`validate_config.py`).

Validates downstream and bundled `RigProfile`, `SourceProfile`, `HumanoidRetargetPolicy`,
`QualityGateContract` JSON packs, and `ActionRecipe` JSON files fail-closed without requiring
Blender (`bpy`), enabling fast CI checks in downstream game repositories.

Precedence validated for recipes:
  `HumanoidRetargetPolicy (SSOT)` -> `--policy <file.json>` (ordered) -> `ActionRecipe (--recipe)`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import contract_schemas as cs
import retarget_strategies as strat


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BYOMocap Blender-Free Declarative Config Validator")
    ap.add_argument(
        "--rig-profile",
        action="append",
        default=[],
        help="RigProfile JSON file(s) to validate fail-closed",
    )
    ap.add_argument(
        "--source-profile",
        action="append",
        default=[],
        help="SourceProfile JSON file(s) to validate fail-closed",
    )
    ap.add_argument(
        "--policy",
        action="append",
        default=[],
        help="HumanoidRetargetPolicy JSON override(s) to validate and layer onto SSOT before recipe validation",
    )
    ap.add_argument(
        "--contract-pack",
        action="append",
        default=[],
        help="QualityGateContract JSON file(s) (single contract or named pack) to validate and register",
    )
    ap.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Optional StrategyPlugin .py file(s) exporting register(registry) for custom recipe validation",
    )
    ap.add_argument(
        "--recipe",
        action="append",
        default=[],
        help="ActionRecipe JSON file(s) (single dict or list of dicts) to validate against policy & registry",
    )
    ap.add_argument(
        "--solver",
        default="coupled_ik",
        choices=cs.VALID_SOLVERS,
        help="Target retargeter solver contract for --recipe validation (coupled_ik | fbx)",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable validation summary JSON to stdout",
    )
    return ap


def _require_nonempty_paths(paths: Sequence[str | Path], flag_name: str) -> list[str]:
    cleaned: list[str] = []
    for raw in paths:
        s = str(raw).strip()
        if not s:
            raise ValueError(f"{flag_name} path must be a non-empty file path.")
        cleaned.append(s)
    return cleaned


def validate_configs(
    *,
    rig_profiles: Sequence[str | Path] = (),
    source_profiles: Sequence[str | Path] = (),
    policies: Sequence[str | Path] = (),
    contract_packs: Sequence[str | Path] = (),
    plugins: Sequence[str | Path] = (),
    recipes: Sequence[str | Path] = (),
    solver: str = "coupled_ik",
) -> dict[str, Any]:
    """Validate all provided BYOMocap config artifacts fail-closed and return a structured summary."""
    if not any((rig_profiles, source_profiles, policies, contract_packs, plugins, recipes)):
        raise ValueError(
            "Provide at least one artifact to validate (--rig-profile, --source-profile, "
            "--policy, --contract-pack, --plugin, or --recipe)."
        )

    rig_paths = _require_nonempty_paths(rig_profiles, "--rig-profile")
    source_paths = _require_nonempty_paths(source_profiles, "--source-profile")
    policy_paths = _require_nonempty_paths(policies, "--policy")
    pack_paths = _require_nonempty_paths(contract_packs, "--contract-pack")
    plugin_paths = _require_nonempty_paths(plugins, "--plugin")
    recipe_paths = _require_nonempty_paths(recipes, "--recipe")

    validated_rigs: list[dict[str, Any]] = []
    for rp in rig_paths:
        prof = cs.RigProfile.from_json_file(rp)
        validated_rigs.append(
            {
                "path": str(Path(rp).expanduser()),
                "name": prof.name,
                "weapon_enabled": prof.weapon_spec.enabled,
            }
        )

    validated_sources: list[dict[str, Any]] = []
    for sp in source_paths:
        src = cs.SourceProfile.from_json_file(sp)
        validated_sources.append(
            {
                "path": str(Path(sp).expanduser()),
                "name": src.name,
                "body_bone_count": len(src.body_map),
            }
        )

    effective_policy = cs.load_humanoid_policy_json(policy_paths)
    registry = strat.create_default_registry(plugins=plugin_paths, contract_packs=pack_paths)
    if policy_paths:
        registry.get_denoise_strategy(effective_policy.denoise.mode)

    validated_recipes: list[dict[str, Any]] = []
    for rec_path in recipe_paths:
        p = Path(rec_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"ActionRecipe JSON not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = [raw] if isinstance(raw, dict) else list(raw) if isinstance(raw, list) else None
        if items is None or not items:
            raise ValueError(f"ActionRecipe JSON {p} must be a non-empty object or list of objects.")
        actions: list[str] = []
        parsed_recipes: list[Any] = []
        for idx, item in enumerate(items):
            try:
                parsed = strat.parse_action_recipe(
                    item,
                    solver=solver,
                    registry=registry,
                    base_policy=effective_policy,
                    recipe_dir=p.resolve().parent,
                )
            except Exception as exc:
                raise ValueError(f"{p}[{idx}]: {exc}") from exc
            parsed_recipes.append(parsed)
            actions.append(parsed.action)
        if solver == "fbx":
            try:
                cs.validate_fbx_batch_fps(parsed_recipes)
            except Exception as exc:
                raise ValueError(f"{p}: {exc}") from exc
        validated_recipes.append(
            {
                "path": str(p),
                "solver": solver,
                "actions": actions,
            }
        )

    return {
        "ok": True,
        "rig_profiles": validated_rigs,
        "source_profiles": validated_sources,
        "policy_files": [str(Path(p).expanduser()) for p in policy_paths],
        "effective_policy": effective_policy.to_json_dict(),
        "contract_pack_files": [str(Path(p).expanduser()) for p in pack_paths],
        "registered_quality_gates": list(registry.list_quality_gate_contracts()),
        "plugin_files": [str(Path(p).expanduser()) for p in plugin_paths],
        "recipes": validated_recipes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        summary = validate_configs(
            rig_profiles=args.rig_profile,
            source_profiles=args.source_profile,
            policies=args.policy,
            contract_packs=args.contract_pack,
            plugins=args.plugin,
            recipes=args.recipe,
            solver=args.solver,
        )
    except Exception as exc:
        print(f"CONFIG_VALIDATION_FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2), flush=True)
    else:
        print(
            "CONFIG_VALIDATION_OK "
            f"(rigs={len(summary['rig_profiles'])}, "
            f"sources={len(summary['source_profiles'])}, "
            f"policies={len(summary['policy_files'])}, "
            f"contract_packs={len(summary['contract_pack_files'])}, "
            f"recipes={sum(len(r['actions']) for r in summary['recipes'])})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
