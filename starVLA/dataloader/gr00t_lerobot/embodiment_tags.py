# SPDX-License-Identifier: Apache-2.0
from enum import Enum


class EmbodimentTag(Enum):
    ARX_X5 = "arx_x5"
    NEW_EMBODIMENT = "new_embodiment"


EMBODIMENT_TAG_MAPPING = {
    EmbodimentTag.ARX_X5.value: 31,
    EmbodimentTag.NEW_EMBODIMENT.value: 31,
}

ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "custom_robot_config": EmbodimentTag.NEW_EMBODIMENT,
}
