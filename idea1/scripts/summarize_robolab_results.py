#!/usr/bin/env python3
"""Summarize RoboLab-120 evaluation records and categorize failure modes.

Reads episode directories produced by `python -m rua_harness.benches.run --bench robolab`
without modifying any raw records or evaluation definitions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any


EPISODE_DIR_RE = re.compile(r"^(?P<task>.+)_s(?P<seed>\d+)-.+$")
FRAME_RE = re.compile(r"^(?P<prefix>.+?)_(?P<cam>over_shoulder|wrist|head|left|right)\.(?:jpg|jpeg|png)$")


def render_episode_video(ep_dir: Path, task: str, seed: int, status: str, fps: float = 2.0) -> str | None:
    """Stitch per-cell over_shoulder/wrist JPEGs in frames/ (or pictures/) into replay.mp4."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    frames_dir = ep_dir / "frames"
    grouped: dict[str, dict[str, Path]] = defaultdict(dict)
    if frames_dir.is_dir():
        for p in sorted(frames_dir.iterdir()):
            m = FRAME_RE.match(p.name)
            if m:
                grouped[m.group("prefix")][m.group("cam")] = p

    composed_frames: list[Any] = []
    if grouped:
        for prefix in sorted(grouped.keys()):
            cams = grouped[prefix]
            imgs = []
            for cam_name in ("over_shoulder", "wrist", "head", "left", "right"):
                if cam_name in cams:
                    img = cv2.imread(str(cams[cam_name]))
                    if img is not None:
                        imgs.append((cam_name, img))
            if not imgs:
                continue
            target_h = max(im.shape[0] for _, im in imgs)
            tiles = []
            for cam_name, im in imgs:
                if im.shape[0] != target_h:
                    scale = target_h / im.shape[0]
                    im = cv2.resize(im, (int(round(im.shape[1] * scale)), target_h))
                cv2.putText(im, cam_name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                tiles.append(im)
            canvas = np.concatenate(tiles, axis=1)
            banner = np.zeros((32, canvas.shape[1], 3), dtype=np.uint8)
            label = f"{task} | s{seed} | {prefix} | {status}"
            cv2.putText(banner, label[:110], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            composed_frames.append(np.concatenate([banner, canvas], axis=0))
    else:
        pics_dir = ep_dir / "pictures"
        if pics_dir.is_dir():
            for p in sorted(pics_dir.glob("*.jpg")):
                im = cv2.imread(str(p))
                if im is not None:
                    composed_frames.append(im)

    if not composed_frames:
        return None

    h, w = composed_frames[0].shape[:2]
    out_path = ep_dir / "replay.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 0.5), (w, h))
    if not writer.isOpened():
        return None
    try:
        for frame in composed_frames:
            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
    finally:
        writer.release()
    return str(out_path) if out_path.is_file() and out_path.stat().st_size > 0 else None


def load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def classify_failure(record: dict[str, Any], ep_dir: Path) -> str:
    verdict = record.get("verdict") or {}
    end = str(record.get("end") or "")
    env_end = str(verdict.get("env_end_reason") or "")
    failure = str(verdict.get("failure") or "")

    if failure or verdict.get("infrastructure_valid") is not True:
        return f"infra_failure:{failure or end or 'invalid'}"
    if end in ("error", "gateway_error"):
        return f"runtime_{end}"
    if "budget" in end.lower() or "turn" in end.lower() or "limit" in end.lower() or "timeout" in end.lower():
        return "budget_or_turn_limit"
    if "step" in env_end.lower() or "time" in env_end.lower():
        return "sim_step_or_time_limit"

    # Light read-only heuristic scan of transcript/events if available
    text_blobs: list[str] = []
    for fname in ("events.jsonl", "conversation.json", "trace.jsonl", "server.log"):
        fpath = ep_dir / fname
        if fpath.is_file():
            try:
                text_blobs.append(fpath.read_text(encoding="utf-8", errors="ignore")[-8000:].lower())
            except Exception:
                pass
    joined = "\n".join(text_blobs)
    if "sam3" in joined and ("unavailable" in joined or "error" in joined or "no mask" in joined):
        return "perception_or_sam3_issue"
    if "dropped" in joined or "blocked" in joined or "notexecuted" in joined:
        return "motion_blocked_or_dropped"
    return f"goal_not_met:{end or env_end or 'unknown'}"


def collect_latest_episodes(results_dir: Path) -> dict[tuple[str, int], tuple[Path, dict[str, Any] | None]]:
    grouped: dict[tuple[str, int], list[Path]] = defaultdict(list)
    if results_dir.is_dir():
        for child in sorted(results_dir.iterdir()):
            if not child.is_dir():
                continue
            m = EPISODE_DIR_RE.match(child.name)
            if not m:
                continue
            key = (m.group("task"), int(m.group("seed")))
            grouped[key].append(child)

    selected: dict[tuple[str, int], tuple[Path, dict[str, Any] | None]] = {}
    for key, dirs in grouped.items():
        # Prefer the newest valid episode; otherwise fall back to the newest directory.
        chosen: tuple[Path, dict[str, Any] | None] | None = None
        for d in reversed(dirs):
            rec = load_json_safe(d / "result.json")
            if rec is not None:
                v = rec.get("verdict") or {}
                if v.get("infrastructure_valid") is True and not v.get("failure"):
                    chosen = (d, rec)
                    break
        if chosen is None:
            latest = dirs[-1]
            chosen = (latest, load_json_safe(latest / "result.json"))
        selected[key] = chosen
    return selected


def load_expected_queue(queue_file: Path | None) -> list[tuple[str, int]]:
    if queue_file is None or not queue_file.is_file():
        return []
    pairs: list[tuple[str, int]] = []
    for line in queue_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].isdigit():
            pairs.append((parts[0], int(parts[1])))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True, help="Directory holding <TASK>_s<SEED>-* folders")
    ap.add_argument("--queue-file", type=Path, default=None, help="Optional episodes.queue file for missing check")
    ap.add_argument("--out-json", type=Path, required=True, help="Path to write JSON summary")
    ap.add_argument("--out-md", type=Path, required=True, help="Path to write Markdown failure report")
    ap.add_argument("--save-video", choices=("none", "failed", "all"), default="all",
                    help="Stitch per-cell frames into replay.mp4 (default: all)")
    ap.add_argument("--video-fps", type=float, default=2.0, help="Replay MP4 framerate (default: 2.0)")
    args = ap.parse_args()

    selected = collect_latest_episodes(args.results_dir)
    expected = load_expected_queue(args.queue_file)
    all_keys = sorted(set(selected.keys()) | set(expected))

    rows: list[dict[str, Any]] = []
    failure_reasons = Counter()
    by_seed: dict[int, dict[str, int]] = defaultdict(lambda: {"valid": 0, "success": 0, "infra_fail": 0, "missing": 0})
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for task, seed in all_keys:
        if (task, seed) not in selected:
            by_seed[seed]["missing"] += 1
            row = {
                "task": task,
                "seed": seed,
                "status": "missing",
                "success": None,
                "infrastructure_valid": False,
                "failure_category": "missing",
                "turns": None,
                "seconds": None,
                "end": None,
                "env_end_reason": None,
                "record_dir": None,
            }
            rows.append(row)
            by_task[task].append(row)
            failure_reasons["missing"] += 1
            continue

        ep_dir, rec = selected[(task, seed)]
        if rec is None:
            by_seed[seed]["infra_fail"] += 1
            row = {
                "task": task,
                "seed": seed,
                "status": "infra_fail",
                "success": None,
                "infrastructure_valid": False,
                "failure_category": "missing_or_corrupt_result_json",
                "turns": None,
                "seconds": None,
                "end": None,
                "env_end_reason": None,
                "record_dir": str(ep_dir),
            }
            rows.append(row)
            by_task[task].append(row)
            failure_reasons["missing_or_corrupt_result_json"] += 1
            continue

        verdict = rec.get("verdict") or {}
        valid = verdict.get("infrastructure_valid") is True and not verdict.get("failure")
        success = bool(verdict.get("success")) if valid else None
        turns = rec.get("turns") or rec.get("replies")
        seconds = rec.get("seconds") or rec.get("elapsed_s")

        if not valid:
            by_seed[seed]["infra_fail"] += 1
            category = classify_failure(rec, ep_dir)
            failure_reasons[category] += 1
            status = "infra_fail"
        elif success:
            by_seed[seed]["valid"] += 1
            by_seed[seed]["success"] += 1
            category = None
            status = "success"
        else:
            by_seed[seed]["valid"] += 1
            category = classify_failure(rec, ep_dir)
            failure_reasons[category] += 1
            status = "failed"

        video_path = None
        if args.save_video == "all" or (args.save_video == "failed" and status != "success"):
            video_path = render_episode_video(ep_dir, task, seed, status, fps=args.video_fps)

        row = {
            "task": task,
            "seed": seed,
            "status": status,
            "success": success,
            "infrastructure_valid": valid,
            "failure_category": category,
            "progress": rec.get("progress"),
            "step": rec.get("step"),
            "step_limit": rec.get("step_limit"),
            "turns": turns,
            "cells": rec.get("cells"),
            "robot_calls": rec.get("robot_calls"),
            "tokens": rec.get("tokens"),
            "seconds": round(float(seconds), 1) if isinstance(seconds, (int, float)) else None,
            "end": rec.get("end"),
            "env_end_reason": verdict.get("env_end_reason"),
            "video_path": video_path,
            "record_dir": str(ep_dir),
        }
        rows.append(row)
        by_task[task].append(row)

    total_valid = sum(s["valid"] for s in by_seed.values())
    total_success = sum(s["success"] for s in by_seed.values())
    total_infra = sum(s["infra_fail"] for s in by_seed.values())
    total_missing = sum(s["missing"] for s in by_seed.values())
    overall_sr = (100.0 * total_success / total_valid) if total_valid else 0.0

    failed_rows = [r for r in rows if r["status"] != "success"]
    task_summary = []
    for task, trows in sorted(by_task.items()):
        v_rows = [r for r in trows if r["infrastructure_valid"]]
        s_count = sum(1 for r in v_rows if r["success"])
        task_summary.append({
            "task": task,
            "success": s_count,
            "valid": len(v_rows),
            "total": len(trows),
            "success_rate_pct": round(100.0 * s_count / len(v_rows), 1) if v_rows else None,
            "failures": [r["failure_category"] for r in trows if r["failure_category"]],
        })
    task_summary.sort(key=lambda x: (x["success_rate_pct"] if x["success_rate_pct"] is not None else -1.0, x["task"]))

    summary = {
        "results_dir": str(args.results_dir),
        "total_expected_or_found": len(all_keys),
        "valid_episodes": total_valid,
        "success_episodes": total_success,
        "failed_valid_episodes": total_valid - total_success,
        "infra_failed_episodes": total_infra,
        "missing_episodes": total_missing,
        "overall_success_rate_pct": round(overall_sr, 2),
        "by_seed": {
            str(seed): {
                **counts,
                "success_rate_pct": round(100.0 * counts["success"] / counts["valid"], 2) if counts["valid"] else 0.0,
            }
            for seed, counts in sorted(by_seed.items())
        },
        "failure_reason_counts": dict(failure_reasons.most_common()),
        "task_summary": task_summary,
        "failed_episodes": failed_rows,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# RoboLab-120 Evaluation & Failure Report",
        "",
        f"- **Results Dir**: `{args.results_dir}`",
        f"- **Valid Episodes**: {total_valid} / {len(all_keys)} (Infra Failed: {total_infra}, Missing: {total_missing})",
        f"- **Overall Success Rate**: **{overall_sr:.2f}%** ({total_success}/{total_valid})",
        "",
        "## Per-Seed Breakdown",
        "",
        "| Seed | Success | Valid | Success Rate | Infra Fail | Missing |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for seed, counts in sorted(by_seed.items()):
        sr = (100.0 * counts["success"] / counts["valid"]) if counts["valid"] else 0.0
        md_lines.append(
            f"| {seed} | {counts['success']} | {counts['valid']} | {sr:.2f}% | {counts['infra_fail']} | {counts['missing']} |"
        )

    md_lines += [
        "",
        "## Failure Category Counts",
        "",
        "| Failure Category | Count |",
        "| :--- | :---: |",
    ]
    if failure_reasons:
        for reason, cnt in failure_reasons.most_common():
            md_lines.append(f"| `{reason}` | {cnt} |")
    else:
        md_lines.append("| *(none)* | 0 |")

    md_lines += [
        "",
        "## Failed / Incomplete Episodes",
        "",
        "| Task | Seed | Status | Category | Turns | Seconds | End | Record Dir |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :--- |",
    ]
    for r in failed_rows:
        md_lines.append(
            f"| `{r['task']}` | {r['seed']} | {r['status']} | `{r['failure_category']}` | "
            f"{r['turns']} | {r['seconds']} | `{r['end']}` | `{r['record_dir']}` |"
        )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Valid: {total_valid}/{len(all_keys)} | Success: {total_success}/{total_valid} ({overall_sr:.2f}%) | Failed/Incomplete: {len(failed_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
