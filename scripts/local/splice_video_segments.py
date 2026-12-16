#!/usr/bin/env python3
"""Frame-accurate multi-segment MP4 splicer with seam deduplication (Pattern B FLF2V).

Concatenates 2 or more generated slow-motion video segments (e.g. Stage 1 Key-A -> Key-B
and Stage 2 Key-B -> Key-C) while dropping ``--drop-seam-frames`` leading frames (default 1)
from every segment after the first so shared boundary keyframes never duplicate.

Uses ffmpeg filter_complex ``trim=start_frame=N,setpts=PTS-STARTPTS`` + ``concat`` rather
than stream-copy ``-c copy`` so frame cuts are 100% frame-accurate regardless of H.264 GOP
keyframe placement.

Usage:
    python3 scripts/local/splice_video_segments.py \
        --videos seg1_launch_to_apex.mp4 seg2_apex_to_impact.mp4 \
        --out leap_slam_720p_spliced.mp4 \
        --drop-seam-frames 1 \
        --crf 15
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

DEFAULT_VIDEO_FPS = 24.0
DEFAULT_DROP_SEAM_FRAMES = 1
DEFAULT_H264_CRF = 15
FPS_MATCH_TOL = 1e-3
FPS_REPORT_DECIMALS = 4
FFMPEG_STDERR_TAIL_CHARS = 1500


def resolve_ffmpeg_binaries() -> tuple[str, str | None]:
    """Locate ffmpeg (system PATH or imageio_ffmpeg fallback) and optional ffprobe."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required in PATH (or install imageio-ffmpeg) to splice video segments."
        )
    ffprobe = shutil.which("ffprobe")
    return ffmpeg, ffprobe


def _parse_ffprobe_fps(*candidates: str | None, default: float = DEFAULT_VIDEO_FPS) -> float:
    for raw in candidates:
        if not raw:
            continue
        text = str(raw).strip()
        if not text or text.upper() == "N/A":
            continue
        try:
            if "/" in text:
                num_s, den_s = text.split("/", 1)
                num, den = float(num_s), float(den_s)
                if num > 0.0 and den > 0.0:
                    return num / den
            else:
                val = float(text)
                if val > 0.0:
                    return val
        except ValueError:
            continue
    return default


def _parse_positive_int(*candidates: str | int | None) -> int:
    for raw in candidates:
        if raw is None:
            continue
        text = str(raw).strip()
        if text.isdigit():
            val = int(text)
            if val > 0:
                return val
    return 0


def probe_video_info(video: Path, ffmpeg: str, ffprobe: str | None) -> dict:
    """Return width, height, fps, and exact decoded frame count for a video."""
    if ffprobe:
        cmd = [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-count_frames",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames",
            "-of", "json",
            str(video),
        ]
        out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
        streams = json.loads(out).get("streams", [])
        if not streams:
            raise RuntimeError(f"No video stream found in {video}")
        s = streams[0]
        fps = _parse_ffprobe_fps(s.get("avg_frame_rate"), s.get("r_frame_rate"), default=DEFAULT_VIDEO_FPS)
        frames = _parse_positive_int(s.get("nb_read_frames"), s.get("nb_frames"))
        return {
            "width": int(s["width"]),
            "height": int(s["height"]),
            "fps": fps,
            "frames": frames,
        }

    # Fallback when ffprobe is unavailable (e.g. bundled imageio_ffmpeg): use imageio or cv2
    try:
        import imageio.v3 as iio  # type: ignore

        meta = iio.immeta(str(video))
        n_frames = 0
        h = w = 0
        for fr in iio.imiter(str(video)):
            if n_frames == 0:
                h, w = fr.shape[:2]
            n_frames += 1
        return {
            "width": int(w),
            "height": int(h),
            "fps": float(meta.get("fps", DEFAULT_VIDEO_FPS)),
            "frames": int(n_frames),
        }
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"OpenCV failed to open video: {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_VIDEO_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = 0
        while cap.read()[0]:
            n_frames += 1
        cap.release()
        return {"width": w, "height": h, "fps": fps, "frames": n_frames}
    except Exception as exc:
        raise RuntimeError(
            f"Unable to probe {video}: ffprobe, imageio, and opencv are all unavailable ({exc})"
        ) from exc


def splice_videos(
    videos: list[Path],
    out_mp4: Path,
    *,
    drop_seam_frames: int = DEFAULT_DROP_SEAM_FRAMES,
    crf: int = DEFAULT_H264_CRF,
    fps_override: float = 0.0,
) -> dict:
    """Splice >=2 video segments frame-accurately, dropping leading seam frames on segments 2..N."""
    if len(videos) < 2:
        raise ValueError(f"Expected at least 2 video segments to splice, got {len(videos)}")
    if drop_seam_frames < 0:
        raise ValueError(f"drop_seam_frames must be >= 0, got {drop_seam_frames}")

    resolved = [p.resolve() for p in videos]
    for p in resolved:
        if not p.exists():
            raise FileNotFoundError(f"Missing video segment: {p}")

    ffmpeg, ffprobe = resolve_ffmpeg_binaries()
    infos = [probe_video_info(p, ffmpeg, ffprobe) for p in resolved]

    ref_w, ref_h = infos[0]["width"], infos[0]["height"]
    ref_fps = float(fps_override) if fps_override > 0 else float(infos[0]["fps"])
    fps_mismatch = any(abs(float(inf["fps"]) - ref_fps) > FPS_MATCH_TOL for inf in infos)
    if fps_mismatch and fps_override <= 0:
        fps_list = [round(float(inf["fps"]), FPS_REPORT_DECIMALS) for inf in infos]
        raise ValueError(
            f"Input segments have mismatched FPS ({fps_list}); pass --fps explicitly to resample."
        )
    resampling_fps = fps_override > 0 and fps_mismatch

    expected_frames = 0
    for idx, info in enumerate(infos):
        if info["frames"] <= (drop_seam_frames if idx > 0 else 0):
            raise ValueError(
                f"Segment {idx + 1} ({resolved[idx].name}) has only {info['frames']} frames, "
                f"cannot drop {drop_seam_frames} seam frame(s)."
            )
        expected_frames += info["frames"] - (drop_seam_frames if idx > 0 else 0)

    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, info in enumerate(infos):
        chain: list[str] = []
        if idx > 0 and drop_seam_frames > 0:
            chain.append(f"trim=start_frame={drop_seam_frames}")
        if (info["width"], info["height"]) != (ref_w, ref_h):
            chain.append(f"scale={ref_w}:{ref_h}:flags=lanczos")
        if resampling_fps:
            chain.append(f"fps={ref_fps:.6f}")
        chain.append("setsar=1")
        chain.append("setpts=PTS-STARTPTS")
        chain.append("format=yuv420p")
        filter_parts.append(f"[{idx}:v]" + ",".join(chain) + f"[v{idx}]")
        concat_inputs.append(f"[v{idx}]")

    filter_complex = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={len(resolved)}:v=1:a=0[vout]"

    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for p in resolved:
        cmd.extend(["-i", str(p)])
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-r", f"{ref_fps:.6f}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(int(crf)),
        "-movflags", "+faststart",
        str(out_mp4),
    ])

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg splice failed (rc={res.returncode}): {res.stderr[-FFMPEG_STDERR_TAIL_CHARS:]}")

    out_info = probe_video_info(out_mp4, ffmpeg, ffprobe)
    if out_info["frames"] <= 0:
        raise RuntimeError(f"Spliced output {out_mp4} contains 0 decoded frames.")
    if not resampling_fps and out_info["frames"] != expected_frames:
        raise RuntimeError(
            f"Frame-count mismatch after splice: expected {expected_frames}, got {out_info['frames']}."
        )

    seam_indices = []
    acc = infos[0]["frames"]
    for idx in range(1, len(infos)):
        seam_indices.append(acc)
        acc += infos[idx]["frames"] - drop_seam_frames

    meta = {
        "inputs": [str(p) for p in resolved],
        "input_frames": [inf["frames"] for inf in infos],
        "drop_seam_frames": int(drop_seam_frames),
        "seam_frame_indices": seam_indices,
        "expected_frames": int(expected_frames),
        "actual_frames": int(out_info["frames"]),
        "width": int(out_info["width"]),
        "height": int(out_info["height"]),
        "fps": round(float(out_info["fps"]), FPS_REPORT_DECIMALS),
        "output": str(out_mp4),
        "size_bytes": int(out_mp4.stat().st_size),
    }
    print(
        f"[SPLICE-OK] {len(resolved)} segments ({meta['input_frames']}) "
        f"- {drop_seam_frames}f/seam -> {out_mp4.name} "
        f"({meta['actual_frames']}f {meta['width']}x{meta['height']} @ {meta['fps']:.2f}fps, "
        f"seams={seam_indices})",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Frame-accurately splice multi-stage FLF2V video segments with seam deduplication."
    )
    ap.add_argument("--videos", nargs="+", required=True, help="Ordered list of >=2 input MP4 segments")
    ap.add_argument("--out", required=True, help="Output spliced MP4 path")
    ap.add_argument(
        "--drop-seam-frames",
        type=int,
        default=DEFAULT_DROP_SEAM_FRAMES,
        help="Leading frames to drop from segments 2..N to remove duplicated boundary keyframes (default: 1)",
    )
    ap.add_argument("--crf", type=int, default=DEFAULT_H264_CRF, help="H.264 CRF quality (default: 15)")
    ap.add_argument("--fps", type=float, default=0.0, help="Optional output FPS override (default: match segment 1)")
    ap.add_argument("--out-meta", default="", help="Optional JSON metadata output path")
    args = ap.parse_args()

    meta = splice_videos(
        [Path(v) for v in args.videos],
        Path(args.out),
        drop_seam_frames=args.drop_seam_frames,
        crf=args.crf,
        fps_override=args.fps,
    )
    if args.out_meta:
        mp = Path(args.out_meta).resolve()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
