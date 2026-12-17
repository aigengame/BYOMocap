#!/usr/bin/env python3
"""Quantitative A/B Benchmark & Scorecard Comparator for BYOMocap Extraction Backends.

Compares two or more `CanonicalMotion v3` extraction runs (e.g., `flowhmr_wilor` vs
`gem_soma`) on the exact same Jet clip across:
  1. Motion Recovery Domain raw extraction metrics (floor drift, floor span, pelvis lunge span,
     body jitter, wrist speed P95, hand valid ratios, palm-thumb orthogonality).
  2. Retargeting Domain optional Blender Coupled-IK Motion Quality Gate scorecards
     (`gameplay_contract`, `biomechanics`, `weapon_lock`, `overall_pass`).
Outputs both machine-readable JSON and a Markdown benchmark table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import motion_contract as mc  # noqa: E402

# ---------------------------------------------------------------------------
# Telemetry Unit & Percentile Constants (Category 3)
# ---------------------------------------------------------------------------

EDGE_WINDOW_MAX_FRAMES = 8  # Max start/end frame window used for median floor-drift comparison
METERS_TO_CM = 100.0  # SI meters to centimeters conversion factor
METERS_TO_MM = 1000.0  # SI meters to millimeters conversion factor
RATIO_TO_PERCENT = 100.0  # Unit ratio [0..1] to percentage [0..100] conversion factor
PERCENTILE_P95 = 95  # 95th percentile for foot-skate and wrist-speed telemetry
HAND_VALID_CONF_THRESH = 0.5  # Minimum hand confidence counted as valid in telemetry summary


def _fmt_opt(val: Any, *, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def compute_recovery_metrics_from_motion(
    motion: mc.CanonicalMotion,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """Compute FPS-normalized Motion Recovery Domain telemetry from a `CanonicalMotion`."""
    pos = motion.joint_pos_world
    T = motion.num_frames
    fps = float(motion.fps)

    i_hips = motion.joint_index("hips")
    i_fl = motion.joint_index("foot.L")
    i_fr = motion.joint_index("foot.R")
    i_hl = motion.joint_index("hand.L")
    i_hr = motion.joint_index("hand.R")

    ank_y = np.minimum(pos[:, i_fl, 1], pos[:, i_fr, 1])
    k_edge = min(EDGE_WINDOW_MAX_FRAMES, max(1, T // 4))
    floor_drift_cm = abs(float(np.median(ank_y[-k_edge:]) - np.median(ank_y[:k_edge]))) * METERS_TO_CM
    floor_span_cm = float(ank_y.max() - ank_y.min()) * METERS_TO_CM

    pel_xz = pos[:, i_hips, [0, 2]]
    pelvis_lunge_m = float(np.linalg.norm(pel_xz - pel_xz[0], axis=-1).max())

    if T >= 3:
        acc_body = np.diff(pos, n=2, axis=0)
        rms_acc_m_f2 = float(np.sqrt(np.mean(np.sum(acc_body ** 2, axis=-1))))
        body_jitter_mm_f2 = rms_acc_m_f2 * METERS_TO_MM
        body_jitter_mps2 = rms_acc_m_f2 * (fps ** 2)
    else:
        body_jitter_mm_f2 = 0.0
        body_jitter_mps2 = 0.0

    if T >= 2:
        foot_vel_l_cm_f = np.linalg.norm(np.diff(pos[:, i_fl, [0, 2]], axis=0), axis=-1) * METERS_TO_CM
        foot_vel_r_cm_f = np.linalg.norm(np.diff(pos[:, i_fr, [0, 2]], axis=0), axis=-1) * METERS_TO_CM
        planted_skate_p95_cm_f = float(np.percentile(np.minimum(foot_vel_l_cm_f, foot_vel_r_cm_f), PERCENTILE_P95))
        planted_skate_p95_cm_s = planted_skate_p95_cm_f * fps
        wrist_vel = np.linalg.norm(np.diff(pos[:, [i_hl, i_hr], :], axis=0), axis=-1) * fps
        wrist_speed_p95_mps = float(np.percentile(wrist_vel, PERCENTILE_P95))
    else:
        planted_skate_p95_cm_f = 0.0
        planted_skate_p95_cm_s = 0.0
        wrist_speed_p95_mps = 0.0

    hand_valid_l = (
        float(np.mean(motion.hand_conf[:, 0] > HAND_VALID_CONF_THRESH))
        if motion.hand_conf is not None
        else 0.0
    )
    hand_valid_r = (
        float(np.mean(motion.hand_conf[:, 1] > HAND_VALID_CONF_THRESH))
        if motion.hand_conf is not None
        else 0.0
    )

    palm_thumb_orth_max: float | None = None
    if motion.palm_normal_world is not None and motion.thumb_axis_world is not None:
        dots = np.abs(np.sum(motion.palm_normal_world * motion.thumb_axis_world, axis=-1))
        palm_thumb_orth_max = round(float(np.max(dots)), 4)

    return {
        "label": label or motion.backend,
        "backend": motion.backend,
        "source_skeleton": motion.source_skeleton,
        "license_tier": motion.license_tier,
        "schema_version": motion.schema_version,
        "T": T,
        "fps": round(fps, 2),
        "floor_drift_cm": round(floor_drift_cm, 2),
        "floor_span_cm": round(floor_span_cm, 2),
        "planted_skate_p95_cm_s": round(planted_skate_p95_cm_s, 2),
        "planted_skate_p95_cm_f": round(planted_skate_p95_cm_f, 3),
        "pelvis_lunge_span_m": round(pelvis_lunge_m, 4),
        "body_jitter_mps2": round(body_jitter_mps2, 2),
        "body_jitter_mm_f2": round(body_jitter_mm_f2, 2),
        "wrist_speed_p95_mps": round(wrist_speed_p95_mps, 2),
        "hand_valid_ratio_L": round(hand_valid_l, 4),
        "hand_valid_ratio_R": round(hand_valid_r, 4),
        "palm_thumb_orth_max": palm_thumb_orth_max,
    }


_SCORECARD_PILLAR_KEYS: tuple[str, ...] = ("gameplay_contract", "biomechanics", "weapon_lock")


def _require_scorecard_bool(mapping: dict[str, Any], key: str, *, field_path: str, source: Path) -> bool:
    if key not in mapping:
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard ({source}): missing required boolean field '{field_path}'."
        )
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard ({source}): field '{field_path}' must be a JSON boolean, "
            f"got {type(val).__name__} ({val!r})."
        )
    return val


def _parse_quality_gate_scorecard(sc: Any, *, source: Path) -> dict[str, Any]:
    if not isinstance(sc, dict):
        raise ValueError(
            f"Malformed Motion Quality Gate scorecard ({source}): expected top-level JSON object, got {type(sc).__name__}."
        )
    overall_pass = _require_scorecard_bool(sc, "overall_pass", field_path="overall_pass", source=source)
    pillar_dicts: dict[str, dict[str, Any]] = {}
    pillar_pass: dict[str, bool] = {}
    for section in _SCORECARD_PILLAR_KEYS:
        sec_obj = sc.get(section)
        if not isinstance(sec_obj, dict):
            raise ValueError(
                f"Malformed Motion Quality Gate scorecard ({source}): missing or non-object section '{section}'."
            )
        pillar_dicts[section] = sec_obj
        pillar_pass[section] = _require_scorecard_bool(sec_obj, "pass", field_path=f"{section}.pass", source=source)
    bio = pillar_dicts["biomechanics"]
    wlock = pillar_dicts["weapon_lock"]
    return {
        "overall_pass": overall_pass,
        "gameplay_pass": pillar_pass["gameplay_contract"],
        "biomechanics_pass": pillar_pass["biomechanics"],
        "weapon_lock_pass": pillar_pass["weapon_lock"],
        "max_ge_R_cm": wlock.get("max_ge_R_cm"),
        "max_ge_L_cm": wlock.get("max_ge_L_cm"),
        "max_wb_R_deg": bio.get("max_wb_R_deg"),
        "max_wb_L_deg": bio.get("max_wb_L_deg"),
        "min_sole_cm": bio.get("min_sole_cm"),
        "min_chest_cm": bio.get("min_chest_cm"),
    }


def compute_recovery_metrics(
    npz_path: str | Path,
    *,
    label: str | None = None,
    meta_path: str | Path | None = None,
    scorecard_path: str | Path | None = None,
) -> dict[str, Any]:
    motion = mc.load_canonical_motion(npz_path)
    row = compute_recovery_metrics_from_motion(motion, label=label)

    if meta_path is not None:
        mp = Path(meta_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Comparison metadata JSON not found: {mp}")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        for k in ("infer_runtime_s", "total_runtime_s", "peak_vram_gb", "postprocessed"):
            if k in meta and meta[k] is not None:
                row[k] = meta[k]

    if scorecard_path is not None:
        sp = Path(scorecard_path)
        if not sp.is_file():
            raise FileNotFoundError(f"Comparison Motion Quality Gate scorecard JSON not found: {sp}")
        try:
            sc = json.loads(sp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed Motion Quality Gate scorecard JSON ({sp}): {exc}") from exc
        row["quality_gate"] = _parse_quality_gate_scorecard(sc, source=sp)
    return row


def format_markdown_table(rows: list[dict[str, Any]], *, clip_name: str = "") -> str:
    header = f"### Extraction A/B Comparison{f' — `{clip_name}`' if clip_name else ''}\n\n"
    has_quality_gate = any(r.get("quality_gate") is not None for r in rows)
    has_runtime = any(r.get("infer_runtime_s") is not None or r.get("total_runtime_s") is not None for r in rows)
    has_vram = any(r.get("peak_vram_gb") is not None for r in rows)

    cols = [
        "Backend",
        "License Tier",
        "T @ FPS",
        "Floor Drift (cm)",
        "Foot Skate P95 (cm/s)",
        "Body Accel RMS (m/s²)",
        "Hand Valid (L / R)",
    ]
    if has_runtime:
        cols.append("Infer / Total (s)")
    if has_vram:
        cols.append("Peak VRAM (GB)")
    if has_quality_gate:
        cols.extend(
            ["Lock R / L (cm)", "Max Wrist R / L (°)", "Min Chest (cm)", "Min Sole (cm)", "Quality Gate"]
        )

    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        vals = [
            f"`{r['label']}` (`{r['source_skeleton']}`)",
            f"`{r['license_tier']}`",
            f"{r['T']} @ {r['fps']}",
            f"{r['floor_drift_cm']:.2f}",
            f"{r['planted_skate_p95_cm_s']:.2f}",
            f"{r['body_jitter_mps2']:.2f}",
            f"{r['hand_valid_ratio_L'] * RATIO_TO_PERCENT:.1f}% / {r['hand_valid_ratio_R'] * RATIO_TO_PERCENT:.1f}%",
        ]
        if has_runtime:
            inf = r.get("infer_runtime_s")
            tot = r.get("total_runtime_s")
            if inf is None and tot is None:
                vals.append("—")
            else:
                vals.append(f"{_fmt_opt(inf)} / {_fmt_opt(tot)}")
        if has_vram:
            vals.append(_fmt_opt(r.get("peak_vram_gb")))
        if has_quality_gate:
            qg = r.get("quality_gate")
            if qg is None:
                vals.extend(["—", "—", "—", "—", "—"])
            else:
                vals.extend(
                    [
                        f"{_fmt_opt(qg.get('max_ge_R_cm'))} / {_fmt_opt(qg.get('max_ge_L_cm'))}",
                        f"{_fmt_opt(qg.get('max_wb_R_deg'))} / {_fmt_opt(qg.get('max_wb_L_deg'))}",
                        _fmt_opt(qg.get("min_chest_cm")),
                        _fmt_opt(qg.get("min_sole_cm")),
                        "**PASS**" if qg.get("overall_pass") else "FAIL",
                    ]
                )
        lines.append("| " + " | ".join(vals) + " |")
    return header + "\n".join(lines) + "\n"


def _parse_entry(spec: str) -> tuple[str, Path, Path | None, Path | None]:
    """Parse `label=npz_path[,meta=meta.json][,scorecard=sc.json]`."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts or "=" not in parts[0]:
        raise ValueError(f"Expected `label=path.npz[,meta=...][,scorecard=...]`, got {spec!r}")
    label, npz_str = parts[0].split("=", 1)
    meta_p: Path | None = None
    sc_p: Path | None = None
    for kv in parts[1:]:
        if "=" not in kv:
            raise ValueError(f"Malformed key=value token {kv!r} in {spec!r}")
        k, v = kv.split("=", 1)
        if k.strip() == "meta":
            meta_p = Path(v.strip())
        elif k.strip() == "scorecard":
            sc_p = Path(v.strip())
        else:
            raise ValueError(f"Unknown comparison entry key {k!r}; expected 'meta' or 'scorecard'")
    return label.strip(), Path(npz_str.strip()), meta_p, sc_p


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BYOMocap — Motion Recovery & Retargeting A/B Benchmark Comparator")
    ap.add_argument("--clip-name", default="", help="Optional clip title for the comparison report")
    ap.add_argument(
        "--entry",
        action="append",
        required=True,
        help="Comparison entry `label=path.npz[,meta=meta.json][,scorecard=scorecard.json]` (pass 2+ times)",
    )
    ap.add_argument("--out-json", default="", help="Optional output JSON report path")
    ap.add_argument("--out-md", default="", help="Optional output Markdown table path")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rows = []
    try:
        for spec in args.entry:
            label, npz_p, meta_p, sc_p = _parse_entry(spec)
            rows.append(compute_recovery_metrics(npz_p, label=label, meta_path=meta_p, scorecard_path=sc_p))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1

    md = format_markdown_table(rows, clip_name=args.clip_name)
    print(md, flush=True)

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps({"clip_name": args.clip_name, "rows": rows}, indent=2), encoding="utf-8")
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
