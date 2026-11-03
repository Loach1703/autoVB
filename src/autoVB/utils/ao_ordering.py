"""区分 Gaussian 与 GAMESS 的笛卡尔 AO 分量顺序，并统一为 XMVB 顺序。"""

import re
from collections.abc import Sequence
from typing import TypeVar
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_ScalarT = TypeVar("_ScalarT", bound=np.generic)

_TARGET: dict[str, list[str]] = {
    "d": "xx xy xz yy yz zz".split(),
    "f": "xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz".split(),
}
_SOURCE: dict[str, dict[str, list[str]]] = {
    "gamess": {
        "d": "xx yy zz xy xz yz".split(),
        "f": "xxx yyy zzz xxy xxz xyy yyz xzz yzz xyz".split(),
    },
    "gaussian": {
        "d": "xx yy zz xy xz yz".split(),
        "f": "xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz".split(),
    },
}


def reorder_cartesian_orbitals(
    matrix: NDArray[_ScalarT],
    d_indices: Sequence[int] = (),
    f_indices: Sequence[int] = (),
    *,
    source: str,
) -> NDArray[_ScalarT]:
    """将源程序的 D/F 分量重排为 XMVB 顺序，保持轨道行和数值类型不变。

    Args:
        matrix: 二维轨道系数矩阵，每行一条轨道，每列一个 AO。
        d_indices: 各笛卡尔 D 壳的起始 AO 编号，从 1 开始。
        f_indices: 各笛卡尔 F 壳的起始 AO 编号，从 1 开始。
        source: 源程序约定，支持 ``gaussian`` 和 ``gamess``。

    Returns:
        重排后的新矩阵；不修改输入矩阵。

    Raises:
        KeyError: 源程序约定不受支持。
        ValueError: 指定的壳层超出系数矩阵的列范围。
    """
    orders = _SOURCE[source]
    permutation = np.arange(matrix.shape[1])
    for angular, starts in (("d", d_indices), ("f", f_indices)):
        order = np.array([orders[angular].index(label) for label in _TARGET[angular]])
        for start in starts:
            offset = start - 1
            if offset < 0 or offset + len(order) > matrix.shape[1]:
                raise ValueError(f"{angular.upper()} shell at AO {start} exceeds orbital matrix width")
            permutation[offset:offset + len(order)] = offset + order
    return matrix[:, permutation]


def cartesian_shell_indices_from_fch(path: Path) -> tuple[list[int], list[int], int]:
    """从 FCH 实际壳层计算 fch2inp 输出的笛卡尔 AO 位置。

    SP 壳占四个位置；负编号的 D/F 等球谐壳按笛卡尔展开长度计数。
    直接使用文件中的壳层信息，不根据基组名称重建，适用于 ECP 基组。

    Args:
        path: 含 ``Shell types`` 数组的 FCH 文件路径。

    Returns:
        D 壳起始编号列表、F 壳起始编号列表和笛卡尔基函数总数。
        两个编号列表均从 1 开始。

    Raises:
        ValueError: 壳层数组缺失、不完整或含非法整数。
    """
    text = Path(path).read_text()
    match = re.search(r"^Shell types\s+I\s+N=\s*(\d+)\s*$", text, re.M)
    if match is None:
        raise ValueError(f"Cannot find Shell types in {path}")
    count = int(match[1])
    tokens = text[match.end():].split()[:count]
    if len(tokens) != count:
        raise ValueError(f"Incomplete Shell types in {path}")
    try:
        shells = [int(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(f"Invalid Shell types in {path}") from exc
    d_indices: list[int] = []
    f_indices: list[int] = []
    offset = 0
    for shell in shells:
        angular = abs(shell)
        if angular == 2:
            d_indices.append(offset + 1)
        elif angular == 3:
            f_indices.append(offset + 1)
        offset += 4 if shell == -1 else (angular + 1) * (angular + 2) // 2
    return d_indices, f_indices, offset
