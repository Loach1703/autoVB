"""保留原固定大小选择工具的导入路径。"""

from ..active_space.fixed_size import (
    TWO_ELECTRON_TYPES, ZERO_ELECTRON_TYPES, ActiveSpaceCandidate,
    nbo_space_contribution, select_fixed_active_space,
)

__all__ = [
    "TWO_ELECTRON_TYPES", "ZERO_ELECTRON_TYPES", "ActiveSpaceCandidate",
    "nbo_space_contribution", "select_fixed_active_space",
]
