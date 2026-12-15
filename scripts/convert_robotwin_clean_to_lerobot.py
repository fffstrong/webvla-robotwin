#!/usr/bin/env python3
"""Convert official RoboTwin 2.0 `demo_clean` (XPolicyLab or legacy ALOHA) HDF5 trajectories to LeRobot v2.0.

Supported official input layouts under `--raw-root`:
1. Official RoboTwin / XPolicyLab `demo_clean.zip` layout:
   - `<raw_root>/demo_clean/<task>/aloha_agilex/data/episode_*.hdf5`
   - `<raw_root>/<task>/aloha_agilex/data/episode_*.hdf5`
   - `<raw_root>/<task>/demo_clean/<task>/aloha_agilex/data/episode_*.hdf5`
   - `<raw_root>/dataset/<task>/demo_clean.zip` (auto-extracted if not yet unzipped)
2. Legacy RoboTwin 2.0 per-embodiment archive (`aloha-agilex_clean_50.zip`):
   - `<raw_root>/<task>/aloha-agilex_clean_50/data/episode*.hdf5` + `instructions/episode*.json`

Image decoding contract:
- Encoded image byte streams (`vision/<cam>/colors` or compressed camera datasets) are decoded
  EXCLUSIVELY via `XPolicyLab.utils.process_data.decode_image_bit` (end-to-end RGB, zero channel swaps).
- `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)` is applied ONLY immediately before `cv2.VideoWriter.write(...)`
  so MP4 containers decode back to exact RGB via PyAV during training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import zipfile

import cv2
import h5py
import numpy as np
import pandas as pd


CAMERA_CANDIDATES = {
    "observation.images.cam_high": ("cam_head", "head_camera", "cam_high"),
    "observation.images.cam_left_wrist": ("cam_left_wrist", "left_camera"),
    "observation.images.cam_right_wrist": ("cam_right_wrist", "right_camera"),
}


def _decode_utf8_items(val) -> list[str]:
    """Recursively unpack HDF5 scalar/array/bytes/JSON payloads into a flat list of non-empty strings."""
    if val is None:
        return []
    if isinstance(val, (bytes, np.bytes_)):
        text = val.decode("utf-8", errors="replace").strip()
        return _decode_utf8_items(text)
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return []
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
            try:
                parsed = json.loads(text)
                return _decode_utf8_items(parsed)
            except json.JSONDecodeError:
                pass
        return [text]
    if isinstance(val, dict):
        for k in ("seen", "instructions", "instruction"):
            if k in val:
                items = _decode_utf8_items(val[k])
                if items:
                    return items
        return []
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _decode_utf8_items(val.item())
        return _decode_utf8_items(val.tolist())
    if isinstance(val, (list, tuple)):
        out: list[str] = []
        for item in val:
            out.extend(_decode_utf8_items(item))
        return out
    text = str(val).strip()
    return [text] if text else []


def _find_sibling_instruction_json(h5_path: Path) -> Path | None:
    """Locate `../instruction/episode_*.json` or `../instructions/episode*.json` next to `data/episode*.hdf5`."""
    stem = h5_path.stem
    ep_match = re.fullmatch(r"episode_?(\d+)", stem, flags=re.IGNORECASE)
    ep_num = int(ep_match.group(1)) if ep_match else None

    candidate_names = [f"{stem}.json", "instructions.json"]
    if ep_num is not None:
        candidate_names.extend([f"episode_{ep_num:07d}.json", f"episode{ep_num}.json", f"episode_{ep_num}.json"])

    search_dirs = [h5_path.parent]
    if h5_path.parent.parent != h5_path.parent:
        search_dirs.extend([
            h5_path.parent.parent / "instruction",
            h5_path.parent.parent / "instructions",
        ])

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in candidate_names:
            cand = d / name
            if cand.is_file():
                return cand
    return None


def _read_instruction(
    h5: h5py.File,
    h5_path: Path,
    rng: np.random.Generator,
    fallback: str,
    allow_task_name_fallback: bool = False,
) -> str:
    """Extract a seen natural-language instruction from HDF5 (`instructions`) or sibling instruction JSON."""
    for key in ("instructions", "seen_instruction", "instruction", "task_instruction"):
        if key in h5:
            candidates = _decode_utf8_items(h5[key][()])
            if candidates:
                return str(candidates[int(rng.integers(0, len(candidates)))])

    json_path = _find_sibling_instruction_json(h5_path)
    if json_path is not None:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            candidates = _decode_utf8_items(payload)
            if candidates:
                return str(candidates[int(rng.integers(0, len(candidates)))])
        except (OSError, json.JSONDecodeError):
            pass

    if allow_task_name_fallback:
        return fallback.replace("_", " ")
    raise ValueError(
        f"No natural-language `instructions` found in {h5_path} (keys={list(h5.keys())}) "
        "or sibling `instruction/*.json`."
    )


def _ensure_2d_f32(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array for {name}, got shape {out.shape}")
    return out


def _pack_bimanual_group(grp: h5py.Group, group_name: str) -> np.ndarray:
    """Pack canonical 14-DoF `[left_arm (6), left_ee (1), right_arm (6), right_ee (1)]` without requiring external `env_cfg/`."""
    required = (
        "left_arm_joint_states",
        "left_ee_joint_states",
        "right_arm_joint_states",
        "right_ee_joint_states",
    )
    missing = [k for k in required if k not in grp]
    if missing:
        raise KeyError(f"Missing keys {missing} in HDF5 group `{group_name}` (available: {list(grp.keys())})")
    parts = [_ensure_2d_f32(grp[k][()], f"{group_name}/{k}") for k in required]
    packed = np.concatenate(parts, axis=1)
    if packed.shape[1] != 14:
        raise ValueError(f"Expected 14-DoF bimanual joint vector in `{group_name}`, got shape {packed.shape}")
    return packed


def _extract_qpos_trajectory(h5: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    """Return `(states [T, 14], actions [T, 14])` in `[left6, left_grip, right6, right_grip]` order."""
    # 1) Official XPolicyLab / RoboTwin 2.0 `demo_clean.zip` format (`state/` + `action/` groups already aligned)
    if "state" in h5 and "action" in h5 and isinstance(h5["state"], h5py.Group) and isinstance(h5["action"], h5py.Group):
        states = _pack_bimanual_group(h5["state"], "state")
        actions = _pack_bimanual_group(h5["action"], "action")
        if states.shape != actions.shape:
            raise ValueError(f"state/action shape mismatch: {states.shape} vs {actions.shape}")
        return states, actions

    # 2) Legacy RoboTwin 2.0 raw collection format (`joint_action/{left_arm,left_gripper,right_arm,right_gripper}` or `vector`)
    if "joint_action" in h5:
        ja = h5["joint_action"]
        if all(k in ja for k in ("left_arm", "left_gripper", "right_arm", "right_gripper")):
            vec = np.concatenate(
                [
                    _ensure_2d_f32(ja["left_arm"][()], "joint_action/left_arm"),
                    _ensure_2d_f32(ja["left_gripper"][()], "joint_action/left_gripper"),
                    _ensure_2d_f32(ja["right_arm"][()], "joint_action/right_arm"),
                    _ensure_2d_f32(ja["right_gripper"][()], "joint_action/right_gripper"),
                ],
                axis=1,
            )
        elif "vector" in ja:
            vec = _ensure_2d_f32(ja["vector"][()], "joint_action/vector")
        else:
            raise KeyError(f"Unsupported `joint_action` keys: {list(ja.keys())}")
        if vec.shape[1] != 14 or len(vec) < 2:
            raise ValueError(f"Expected joint_action [T>=2, 14], got {vec.shape}")
        return vec[:-1], vec[1:]

    # 3) Pre-processed ALOHA HDF5 format (`observations/qpos` + `action`)
    if "observations" in h5 and "qpos" in h5["observations"] and "action" in h5:
        states = _ensure_2d_f32(h5["observations"]["qpos"][()], "observations/qpos")
        actions = _ensure_2d_f32(h5["action"][()], "action")
        if states.shape != actions.shape or states.shape[1] != 14:
            raise ValueError(f"Unexpected ALOHA qpos/action shapes: {states.shape} vs {actions.shape}")
        return states, actions

    raise KeyError(f"Unsupported HDF5 trajectory schema; top-level keys: {list(h5.keys())}")


def _get_decode_image_bit():
    try:
        from XPolicyLab.utils.process_data import decode_image_bit

        return decode_image_bit
    except ImportError as exc:
        raise ImportError(
            "XPolicyLab is required to decode RoboTwin 2.0 / XPolicyLab trajectory image buffers. "
            "Install it with: pip install git+https://github.com/XPolicyLab/XPolicyLab.git"
        ) from exc


def _iter_rgb_frames(h5: h5py.File, candidates: tuple[str, ...], length: int):
    # 1) Official XPolicyLab HDF5 container (`vision/<cam>/colors` encoded bytes -> decode_image_bit ONLY)
    if "vision" in h5:
        decode_image_bit = _get_decode_image_bit()
        for cam in candidates:
            if cam in h5["vision"] and "colors" in h5["vision"][cam]:
                ds = h5["vision"][cam]["colors"]
                for idx in range(length):
                    img = np.asarray(decode_image_bit(ds[idx]))
                    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                        img = np.transpose(img, (1, 2, 0))
                    yield img.astype(np.uint8, copy=False)
                return

    # 2) Legacy RoboTwin HDF5 (`observation/<cam>/rgb` or `observations/images/<cam>`)
    for grp_name in ("observation", "observations"):
        if grp_name in h5:
            grp = h5[grp_name]
            if "images" in grp:
                grp = grp["images"]
            for cam in candidates:
                if cam in grp:
                    node = grp[cam]["rgb"] if isinstance(grp[cam], h5py.Group) and "rgb" in grp[cam] else grp[cam]
                    sample0 = node[0]
                    if isinstance(sample0, np.ndarray) and sample0.ndim == 3:
                        for idx in range(length):
                            yield np.asarray(node[idx], dtype=np.uint8)
                        return
                    decode_image_bit = _get_decode_image_bit()
                    for idx in range(length):
                        yield np.asarray(decode_image_bit(node[idx]), dtype=np.uint8)
                    return

    raise KeyError(f"Could not find camera {candidates} in HDF5 keys {list(h5.keys())}")


def _probe_frame_size(h5: h5py.File) -> tuple[int, int]:
    """Return `(width, height)` of the first decoded frame."""
    first_cands = next(iter(CAMERA_CANDIDATES.values()))
    frame0 = next(_iter_rgb_frames(h5, first_cands, 1))
    h, w = int(frame0.shape[0]), int(frame0.shape[1])
    return w, h


def _write_mp4(frames_iter, out_mp4: Path, fps: int, width: int, height: int) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_mp4}")
    try:
        for rgb in frames_iter:
            if rgb.shape[:2] != (height, width):
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _write_lerobot_meta(
    task_out: Path,
    num_episodes: int,
    total_frames: int,
    fps: int,
    width: int,
    height: int,
    episodes_meta: list[dict],
    tasks_list: list[str],
) -> None:
    meta_dir = task_out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    modality = {
        "state": {
            "left_joints": {"start": 0, "end": 6, "original_key": "observation.state"},
            "left_gripper": {"start": 6, "end": 7, "original_key": "observation.state"},
            "right_joints": {"start": 7, "end": 13, "original_key": "observation.state"},
            "right_gripper": {"start": 13, "end": 14, "original_key": "observation.state"},
        },
        "action": {
            "left_joints": {"start": 0, "end": 6, "original_key": "action"},
            "left_gripper": {"start": 6, "end": 7, "original_key": "action"},
            "right_joints": {"start": 7, "end": 13, "original_key": "action"},
            "right_gripper": {"start": 13, "end": 14, "original_key": "action"},
        },
        "video": {
            "cam_high": {"original_key": "observation.images.cam_high"},
            "cam_left_wrist": {"original_key": "observation.images.cam_left_wrist"},
            "cam_right_wrist": {"original_key": "observation.images.cam_right_wrist"},
        },
        "annotation": {
            "human.action.task_description": {"original_key": "task_index"},
        },
    }
    (meta_dir / "modality.json").write_text(json.dumps(modality, indent=2) + "\n", encoding="utf-8")

    vid_feat = {
        "dtype": "video",
        "shape": [3, height, width],
        "names": ["channels", "height", "width"],
        "info": {
            "video.height": height,
            "video.width": width,
            "video.codec": "mp4v",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": fps,
            "video.channels": 3,
            "has_audio": False,
        },
    }
    joint_names = [
        "left_joint_0", "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4", "left_joint_5", "left_gripper",
        "right_joint_0", "right_joint_1", "right_joint_2", "right_joint_3", "right_joint_4", "right_joint_5", "right_gripper",
    ]
    info = {
        "codebase_version": "v2.0",
        "robot_type": "aloha_agilex",
        "total_episodes": num_episodes,
        "total_frames": total_frames,
        "total_tasks": len(tasks_list),
        "total_videos": num_episodes * 3,
        "total_chunks": 1,
        "chunks_size": max(1000, num_episodes),
        "fps": fps,
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.cam_high": vid_feat,
            "observation.images.cam_left_wrist": vid_feat,
            "observation.images.cam_right_wrist": vid_feat,
            "observation.state": {"dtype": "float32", "shape": [14], "names": {"motors": joint_names}},
            "action": {"dtype": "float32", "shape": [14], "names": {"motors": joint_names}},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for idx, t in enumerate(tasks_list):
            f.write(json.dumps({"task_index": idx, "task": t}, ensure_ascii=False) + "\n")

    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for ep in episodes_meta:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")


def _episode_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 10**9, path.name)


def convert_single_dataset(
    h5_files: list[Path],
    out_dir: Path,
    task_label: str,
    fps: int,
    width: int | None,
    height: int | None,
    max_episodes: int | None,
    seed: int = 42,
    allow_task_name_fallback: bool = False,
) -> None:
    h5_files = sorted(h5_files, key=_episode_sort_key)
    if max_episodes is not None:
        h5_files = h5_files[:max_episodes]
    if not h5_files:
        raise FileNotFoundError(
            f"No HDF5 files found for task `{task_label}`. "
            "Check `--raw-root` or download data first with `python scripts/download_robotwin_clean.py`."
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)

    rng = np.random.default_rng(seed)
    task_to_idx: dict[str, int] = {}
    tasks_list: list[str] = []
    episodes_meta: list[dict] = []
    global_index = 0
    resolved_w = width
    resolved_h = height

    for ep_idx, h5_path in enumerate(h5_files):
        with h5py.File(h5_path, "r") as h5:
            if resolved_w is None or resolved_h is None:
                probe_w, probe_h = _probe_frame_size(h5)
                resolved_w = resolved_w or probe_w
                resolved_h = resolved_h or probe_h

            instruction = _read_instruction(
                h5,
                h5_path=h5_path,
                rng=rng,
                fallback=task_label,
                allow_task_name_fallback=allow_task_name_fallback,
            )
            if instruction not in task_to_idx:
                task_to_idx[instruction] = len(tasks_list)
                tasks_list.append(instruction)
            t_idx = task_to_idx[instruction]

            states, actions = _extract_qpos_trajectory(h5)
            length = len(states)

            for vid_key, cands in CAMERA_CANDIDATES.items():
                mp4_path = out_dir / f"videos/chunk-000/{vid_key}/episode_{ep_idx:06d}.mp4"
                _write_mp4(_iter_rgb_frames(h5, cands, length), mp4_path, fps=fps, width=resolved_w, height=resolved_h)

        rows = {
            "observation.state": [s.tolist() for s in states],
            "action": [a.tolist() for a in actions],
            "timestamp": [float(i) / float(fps) for i in range(length)],
            "frame_index": list(range(length)),
            "episode_index": [ep_idx] * length,
            "index": list(range(global_index, global_index + length)),
            "task_index": [t_idx] * length,
        }
        pq_path = out_dir / f"data/chunk-000/episode_{ep_idx:06d}.parquet"
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(pq_path, index=False)
        episodes_meta.append({"episode_index": ep_idx, "tasks": [instruction], "length": length})
        global_index += length

    _write_lerobot_meta(
        out_dir,
        num_episodes=len(h5_files),
        total_frames=global_index,
        fps=fps,
        width=resolved_w or 320,
        height=resolved_h or 240,
        episodes_meta=episodes_meta,
        tasks_list=tasks_list,
    )
    print(f"[convert] {task_label}: {len(h5_files)} episodes ({global_index} frames, {len(tasks_list)} unique instructions) -> {out_dir}")


def _list_h5_in_dir(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(list(d.glob("*.hdf5")) + list(d.glob("*.h5")), key=_episode_sort_key)


def discover_h5_for_task(raw_root: Path, task: str | None, task_config: str = "demo_clean", embodiment: str = "aloha_agilex") -> list[Path]:
    """Locate HDF5 episode files across all official RoboTwin 2.0 / XPolicyLab directory & zip layouts."""
    emb_variants = [embodiment]
    for alt in ("aloha_agilex", "aloha-agilex_clean_50", "arx_x5"):
        if alt not in emb_variants:
            emb_variants.append(alt)

    candidate_dirs: list[Path] = []
    if task is None:
        # Single-dataset mode: `--raw-root` already points to a task or data folder
        for emb in emb_variants:
            candidate_dirs.extend([
                raw_root / "data",
                raw_root,
                raw_root / emb / "data",
                raw_root / emb,
                raw_root / task_config / emb / "data",
                raw_root / task_config / "data",
                raw_root / task_config,
            ])
    else:
        for base in (raw_root, raw_root / "dataset"):
            for emb in emb_variants:
                candidate_dirs.extend([
                    # 1) Official `download_xpolicylab_data.sh` & unzipped `demo_clean.zip` at root:
                    base / task_config / task / emb / "data",
                    base / task_config / task / emb,
                    base / task / emb / "data",
                    base / task / emb,
                    # 2) `demo_clean.zip` unzipped inside `<raw_root>/<task>/` or `<raw_root>/<task>/demo_clean/`:
                    base / task / task_config / task / emb / "data",
                    base / task / task_config / emb / "data",
                    base / task / task / emb / "data",
                    # 3) Direct `<task>/demo_clean/data` or `<task>/data` layouts:
                    base / task_config / task / "data",
                    base / task / task_config / "data",
                    base / task / task_config,
                    base / task / "data",
                    base / task,
                ])

    for cand in candidate_dirs:
        files = _list_h5_in_dir(cand)
        if files:
            return files

    # Auto-extract if the user downloaded official `.zip` archives without unzipping them yet
    if task is not None:
        zip_candidates = [
            raw_root / "dataset" / task / f"{task_config}.zip",
            raw_root / task / f"{task_config}.zip",
            raw_root / "dataset" / task / "aloha-agilex_clean_50.zip",
            raw_root / task / "aloha-agilex_clean_50.zip",
        ]
        for zp in zip_candidates:
            if zp.is_file():
                extract_dir = raw_root / "_extracted" / task_config / task
                print(f"[convert] Auto-extracting {zp} -> {extract_dir} ...", flush=True)
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(extract_dir)
                found = sorted(list(extract_dir.rglob("*.hdf5")) + list(extract_dir.rglob("*.h5")), key=_episode_sort_key)
                if found:
                    return found

    # Final recursive fallback scoped to the task directory
    search_roots = [raw_root] if task is None else [
        p for p in (raw_root / task_config / task, raw_root / task, raw_root / "dataset" / task) if p.is_dir()
    ]
    for sr in search_roots:
        found = sorted(list(sr.rglob("*.hdf5")) + list(sr.rglob("*.h5")), key=_episode_sort_key)
        if found:
            return found

    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert official RoboTwin 2.0 demo_clean HDF5 to LeRobot v2.0")
    parser.add_argument("--raw-root", type=Path, required=True, help="Root folder containing RoboTwin 2.0 demo_clean data")
    parser.add_argument("--output-root", type=Path, default=Path("data/RoboTwin_LeRobot"), help="Output LeRobot dataset root")
    parser.add_argument("--task-config", default="demo_clean", help="RoboTwin split subfolder/archive name (default: demo_clean)")
    parser.add_argument("--embodiment", default="aloha_agilex", help="Embodiment folder name (default: aloha_agilex)")
    parser.add_argument("--tasks", default="all", help="Comma-separated tasks, 'all' for all 50 tasks, or 'single' for one dataset dir")
    parser.add_argument("--env-cfg-type", default="aloha_agilex", help="Compatibility flag for XPolicyLab callers")
    parser.add_argument("--max-episodes", type=int, default=50, help="Max episodes per task (RoboTwin Clean standard = 50)")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=None, help="Optional target video width (defaults to native HDF5 frame width)")
    parser.add_argument("--height", type=int, default=None, help="Optional target video height (defaults to native HDF5 frame height)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for sampling seen episode instructions")
    parser.add_argument("--allow-task-name-fallback", action="store_true", help="Allow falling back to task name if instructions are absent")
    args = parser.parse_args()

    if args.tasks == "single":
        files = discover_h5_for_task(args.raw_root, task=None, task_config=args.task_config, embodiment=args.embodiment)
        convert_single_dataset(
            files,
            args.output_root,
            task_label=args.raw_root.name,
            fps=args.fps,
            width=args.width,
            height=args.height,
            max_episodes=args.max_episodes if args.max_episodes > 0 else None,
            seed=args.seed,
            allow_task_name_fallback=args.allow_task_name_fallback,
        )
        return

    from examples.Robotwin.train_files.data_registry.data_config import DATASET_NAMED_MIXTURES

    all_50 = [entry[0].split("/", 1)[1] for entry in DATASET_NAMED_MIXTURES["robotwin_clean_50_web_vla"]]
    selected = all_50 if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    for idx, task in enumerate(selected):
        files = discover_h5_for_task(args.raw_root, task=task, task_config=args.task_config, embodiment=args.embodiment)
        convert_single_dataset(
            files,
            args.output_root / "Clean" / task,
            task_label=task,
            fps=args.fps,
            width=args.width,
            height=args.height,
            max_episodes=args.max_episodes if args.max_episodes > 0 else None,
            seed=args.seed + idx,
            allow_task_name_fallback=args.allow_task_name_fallback,
        )


if __name__ == "__main__":
    main()
