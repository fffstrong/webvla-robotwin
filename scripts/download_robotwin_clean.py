#!/usr/bin/env python3
"""Download official RoboTwin 2.0 `demo_clean.zip` archives from Hugging Face (`TianxingChen/RoboTwin2.0`)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import zipfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import hf_hub_download  # noqa: E402

ROBOTWIN_50_TASKS = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block", "handover_mic",
    "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad",
    "open_laptop", "open_microwave", "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket", "place_cans_plasticbox",
    "place_container_plate", "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad", "place_object_basket",
    "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler", "put_bottles_dustbin",
    "put_object_cabinet", "rotate_qrcode", "scan_object", "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three",
    "stack_blocks_two", "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
]


def _download_and_extract_one(
    task: str,
    output_root: Path,
    cache_dir: Path,
    repo_id: str,
    archive_name: str,
    keep_archives: bool,
) -> str:
    task_config = archive_name[:-4] if archive_name.endswith(".zip") else "demo_clean"
    dest_task_dir = output_root / task_config / task
    existing = list(dest_task_dir.rglob("*.hdf5")) + list(dest_task_dir.rglob("*.h5"))
    if len(existing) >= 50:
        return f"[skip] {task}: {len(existing)} episodes already present under {dest_task_dir}"

    zip_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=f"dataset/{task}/{archive_name}",
            local_dir=str(cache_dir),
        )
    )
    extract_base = output_root / task_config
    extract_base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip path in {zip_path}: {info.filename}")
        zf.extractall(extract_base)

    # Normalize if archive already carried a leading `demo_clean/` folder
    nested_dup = extract_base / task_config / task
    if nested_dup.is_dir() and not dest_task_dir.is_dir():
        shutil.move(str(nested_dup), str(dest_task_dir))

    if not keep_archives and zip_path.is_file():
        zip_path.unlink(missing_ok=True)

    found = list(dest_task_dir.rglob("*.hdf5")) + list(dest_task_dir.rglob("*.h5"))
    return f"[ok] {task}: extracted {len(found)} HDF5 episodes -> {dest_task_dir}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official RoboTwin 2.0 demo_clean dataset archives")
    parser.add_argument("--output-root", type=Path, default=Path("data/RoboTwin2.0_raw"), help="Extraction root directory")
    parser.add_argument("--tasks", type=str, default="all", help="'all' for all 50 tasks, or comma-separated task names")
    parser.add_argument("--repo-id", type=str, default="TianxingChen/RoboTwin2.0")
    parser.add_argument("--archive-name", type=str, default="demo_clean.zip")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-archives", action="store_true", help="Keep downloaded .zip archives in cache")
    args = parser.parse_args()

    tasks = ROBOTWIN_50_TASKS if args.tasks.strip() == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    cache_dir = args.output_root / ".download_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                _download_and_extract_one,
                task,
                args.output_root,
                cache_dir,
                args.repo_id,
                args.archive_name,
                args.keep_archives,
            ): task
            for task in tasks
        }
        for fut in as_completed(futures):
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
