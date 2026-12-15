"""RoboTwin 2.0 Clean 50-task & XPolicyLab runtime LeRobot data registry."""
import os

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform


def _qpos_norm_mode(default: str = "mean_std") -> str:
    mode = str(os.getenv("ROBOTWIN_QPOS_NORMALIZATION_MODE", default) or default).strip().lower()
    if mode not in {"min_max", "q99", "mean_std"}:
        raise ValueError(f"Unsupported ROBOTWIN_QPOS_NORMALIZATION_MODE={mode!r}")
    return mode


def _joint_norm_modes(prefix: str, mode: str) -> dict:
    return {
        f"{prefix}.left_joints": mode,
        f"{prefix}.right_joints": mode,
        f"{prefix}.left_gripper": "binary",
        f"{prefix}.right_gripper": "binary",
    }


class AgilexData50Config:
    video_keys = ["video.cam_high", "video.cam_left_wrist", "video.cam_right_wrist"]
    state_keys = ["state.left_joints", "state.right_joints", "state.left_gripper", "state.right_gripper"]
    action_keys = ["action.left_joints", "action.right_joints", "action.left_gripper", "action.right_gripper"]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(50))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        mode = _qpos_norm_mode()
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                binary_threshold=0.49,
                normalization_modes=_joint_norm_modes("state", mode),
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                binary_threshold=0.49,
                normalization_modes=_joint_norm_modes("action", mode),
            ),
        ])


ROBOT_TYPE_CONFIG_MAP = {
    "robotwin50_web_vla": AgilexData50Config(),
}

ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "robotwin50_web_vla": EmbodimentTag.NEW_EMBODIMENT,
}

DATASET_NAMED_MIXTURES = {
    "robotwin_clean_50_web_vla": [
        ("Clean/adjust_bottle", 1.0, "robotwin50_web_vla"),
        ("Clean/beat_block_hammer", 1.0, "robotwin50_web_vla"),
        ("Clean/blocks_ranking_rgb", 1.0, "robotwin50_web_vla"),
        ("Clean/blocks_ranking_size", 1.0, "robotwin50_web_vla"),
        ("Clean/click_alarmclock", 1.0, "robotwin50_web_vla"),
        ("Clean/click_bell", 1.0, "robotwin50_web_vla"),
        ("Clean/dump_bin_bigbin", 1.0, "robotwin50_web_vla"),
        ("Clean/grab_roller", 1.0, "robotwin50_web_vla"),
        ("Clean/handover_block", 1.0, "robotwin50_web_vla"),
        ("Clean/handover_mic", 1.0, "robotwin50_web_vla"),
        ("Clean/hanging_mug", 1.0, "robotwin50_web_vla"),
        ("Clean/lift_pot", 1.0, "robotwin50_web_vla"),
        ("Clean/move_can_pot", 1.0, "robotwin50_web_vla"),
        ("Clean/move_pillbottle_pad", 1.0, "robotwin50_web_vla"),
        ("Clean/move_playingcard_away", 1.0, "robotwin50_web_vla"),
        ("Clean/move_stapler_pad", 1.0, "robotwin50_web_vla"),
        ("Clean/open_laptop", 1.0, "robotwin50_web_vla"),
        ("Clean/open_microwave", 1.0, "robotwin50_web_vla"),
        ("Clean/pick_diverse_bottles", 1.0, "robotwin50_web_vla"),
        ("Clean/pick_dual_bottles", 1.0, "robotwin50_web_vla"),
        ("Clean/place_a2b_left", 1.0, "robotwin50_web_vla"),
        ("Clean/place_a2b_right", 1.0, "robotwin50_web_vla"),
        ("Clean/place_bread_basket", 1.0, "robotwin50_web_vla"),
        ("Clean/place_bread_skillet", 1.0, "robotwin50_web_vla"),
        ("Clean/place_burger_fries", 1.0, "robotwin50_web_vla"),
        ("Clean/place_can_basket", 1.0, "robotwin50_web_vla"),
        ("Clean/place_cans_plasticbox", 1.0, "robotwin50_web_vla"),
        ("Clean/place_container_plate", 1.0, "robotwin50_web_vla"),
        ("Clean/place_dual_shoes", 1.0, "robotwin50_web_vla"),
        ("Clean/place_empty_cup", 1.0, "robotwin50_web_vla"),
        ("Clean/place_fan", 1.0, "robotwin50_web_vla"),
        ("Clean/place_mouse_pad", 1.0, "robotwin50_web_vla"),
        ("Clean/place_object_basket", 1.0, "robotwin50_web_vla"),
        ("Clean/place_object_scale", 1.0, "robotwin50_web_vla"),
        ("Clean/place_object_stand", 1.0, "robotwin50_web_vla"),
        ("Clean/place_phone_stand", 1.0, "robotwin50_web_vla"),
        ("Clean/place_shoe", 1.0, "robotwin50_web_vla"),
        ("Clean/press_stapler", 1.0, "robotwin50_web_vla"),
        ("Clean/put_bottles_dustbin", 1.0, "robotwin50_web_vla"),
        ("Clean/put_object_cabinet", 1.0, "robotwin50_web_vla"),
        ("Clean/rotate_qrcode", 1.0, "robotwin50_web_vla"),
        ("Clean/scan_object", 1.0, "robotwin50_web_vla"),
        ("Clean/shake_bottle", 1.0, "robotwin50_web_vla"),
        ("Clean/shake_bottle_horizontally", 1.0, "robotwin50_web_vla"),
        ("Clean/stack_blocks_three", 1.0, "robotwin50_web_vla"),
        ("Clean/stack_blocks_two", 1.0, "robotwin50_web_vla"),
        ("Clean/stack_bowls_three", 1.0, "robotwin50_web_vla"),
        ("Clean/stack_bowls_two", 1.0, "robotwin50_web_vla"),
        ("Clean/stamp_seal", 1.0, "robotwin50_web_vla"),
        ("Clean/turn_switch", 1.0, "robotwin50_web_vla")
    ],
}

_xpl_dataset = os.getenv("STARVLA_XPOLICY_DATASET_NAME", "").strip()
if _xpl_dataset:
    DATASET_NAMED_MIXTURES[os.getenv("STARVLA_XPOLICY_DATA_MIX", "xpolicylab_runtime")] = [
        (_xpl_dataset, 1.0, "robotwin50_web_vla"),
    ]
