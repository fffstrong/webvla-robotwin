"""Shared dual-arm 14-DoF slot layout and prompt formatter for RoboTwin 2.0."""
import numpy as np

ROBOT_ID = "arx_x5_14D_3camera"
ACTION_EXPERT_ID = 5
NUM_ACTION_EXPERTS = 7
ACTION_SLOTS = np.asarray([102, 103, 104, 105, 106, 107, 109, 110, 111, 112, 113, 114, 128, 129])
STATE_SLOTS = np.asarray([102, 103, 104, 105, 106, 107, 109, 110, 111, 112, 113, 114, 134, 135])


def instruction_prompt(instruction: str, robot_id: str = ROBOT_ID, fps: float = 15) -> str:
    return (
        f"Robot: {robot_id}. Instruction: {instruction}. FPS: {float(fps):g}. "
        "Camera views in image order: [head, left_wrist, right_wrist]."
    )
