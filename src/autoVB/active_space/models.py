"""活性空间选择使用的轨道数据，不依赖 Gaussian 解析器。"""

from dataclasses import dataclass, field

import numpy as np

from .fixed_size import TWO_ELECTRON_TYPES


@dataclass
class NBOHybridInfo:
    """
    NBO 杂化信息，如 s(42.15%) p1.37(57.72%) d0.00(0.13%)
    """
    raw_text: str = ""
    s_percent: float | None = None
    p_ratio: float | None = None
    p_percent: float | None = None
    d_ratio: float | None = None
    d_percent: float | None = None
    f_ratio: float | None = None
    f_percent: float | None = None


@dataclass
class NBOContribution:
    """
    单个贡献项，例如 (66.28%) 0.8141* O 1 ...
    """
    contribution_percent: float
    coefficient: float
    atom_symbol: str
    atom_index: int
    hybrid: NBOHybridInfo
    coefficient_vector: list[float] = field(default_factory=list)


@dataclass
class NBOOrbital:
    """
    一个完整 NBO 轨道块的信息。
    """
    index: int
    occupancy: float
    orbital_type: str
    orbital_number: int = 1
    atoms: list[tuple[str, int]] = field(default_factory=list)
    connection: list[int] = field(default_factory=list)
    raw_header: str = ""
    raw_text: str = ""
    orbital_vector: np.ndarray = field(default_factory=lambda: np.array([]))
    contributions: list[NBOContribution] = field(default_factory=list)
    spin: str = ""

    def __str__(self):
        return f"Orbital {self.index}: {self.orbital_type}({self.orbital_number}) Atom(s): {self.atoms} Occupancy: {self.occupancy}\n"

    __repr__ = __str__


@dataclass
class NBOBondAntibondPair:
    """
    成键 NBO 与对应反键 NBO 的配对信息。
    """
    bond: NBOOrbital
    antibond: NBOOrbital
    key: tuple[int, tuple[int, ...]]
    # 修正后的占据数
    rectified_occupancy: float = 2.0

    def __str__(self):
        return f"Bond: {self.bond.index} {self.bond.connection} {self.bond.occupancy} Antibond: {self.antibond.index} {self.antibond.connection} {self.antibond.occupancy}, Rectified occupancy: {self.rectified_occupancy:.5f}\n"

    __repr__ = __str__


def pair_bonds(orbitals: list[NBOOrbital]) -> list[NBOBondAntibondPair]:
    """同一对原子可能有多个键，使用 orbital_number 区分。"""
    bonds = {}
    antibonds = {}
    for orb in orbitals:
        key = (orb.orbital_number, tuple(sorted(orb.connection)))
        if orb.orbital_type == "BD":
            bonds[key] = orb
        elif orb.orbital_type == "BD*":
            antibonds[key] = orb
    pairs = []
    for key, bond in bonds.items():
        anti = antibonds.get(key)
        if anti is not None:
            total = bond.occupancy + anti.occupancy
            value = bond.occupancy / (total / 2) if total else 0.0
            pairs.append(NBOBondAntibondPair(bond, anti, key, value))
    return sorted(pairs, key=lambda pair: pair.bond.index)


def rectified_occupations(
    orbitals: list[NBOOrbital], pairs: list[NBOBondAntibondPair],
) -> dict[int, float]:
    """把每对 BD/BD* 的总占据数归一到 2，其他轨道沿用原始值。"""
    values = {orb.index: orb.occupancy for orb in orbitals}
    values.update({pair.bond.index: pair.rectified_occupancy for pair in pairs})
    return values


@dataclass
class NBOData:
    """轨道编号和原子编号从 1 开始。数组按 orbitals 的行顺序排列。

    occupations 可提供 .37 的高精度占据数，自动规则仍使用轨道记录中的值。
    occupied_indices 指定占据轨道编号，省略时按 BD、LP、CR 类型推断。
    atom_contributions 仅供旧的 aoa_bond 模式使用，按轨道编号记录主要贡献原子。
    """

    orbitals: list[NBOOrbital]
    occupations: np.ndarray | None = None
    occupied_indices: list[int] | None = None
    atom_contributions: dict[int, list[int]] | None = None
    coefficients: np.ndarray | None = None
    pnbo_coefficients: np.ndarray | None = None
    beta_orbitals: list[NBOOrbital] | None = None
    beta_occupations: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.orbitals:
            raise ValueError("NBOData requires at least one orbital.")
        ids = set()
        for orb in self.orbitals:
            if type(orb.index) is not int or orb.index < 1 or orb.index in ids:
                raise ValueError("NBO indices must be unique positive integers.")
            ids.add(orb.index)
            if not orb.connection or any(type(i) is not int or i < 1 for i in orb.connection):
                raise ValueError(f"Invalid atom connection for NBO {orb.index}.")
            if not np.isfinite(orb.occupancy):
                raise ValueError(f"Invalid occupancy for NBO {orb.index}.")
        if self.occupations is not None:
            self.occupations = np.asarray(self.occupations, dtype=float)
            if self.occupations.shape != (len(ids),) or not np.isfinite(self.occupations).all():
                raise ValueError("Provide one finite occupation per NBO.")
        if self.occupied_indices is not None:
            occupied = set(self.occupied_indices)
            if len(occupied) != len(self.occupied_indices) or not occupied <= ids:
                raise ValueError("Occupied indices must refer to distinct NBOs.")

    @property
    def occupied(self) -> list[int]:
        if self.occupied_indices is not None:
            return self.occupied_indices
        return [orb.index for orb in self.orbitals if orb.orbital_type in TWO_ELECTRON_TYPES]


@dataclass
class ActiveSpaceResult:
    """aoi 为从 1 开始的 NBO 编号，active_atoms 按轨道展开并保留重复原子。"""

    nae: int
    nao: int
    aoi: list[int]
    active_atoms: list[int]
    method: str
