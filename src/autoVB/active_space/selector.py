"""从内存中的 NBO 信息选择活性空间。公开接口的原子和轨道编号均从 1 开始。"""

import logging
from collections import Counter
from math import isfinite

import numpy as np

from .automatic import automatic_candidates
from .fixed_size import (
    ActiveSpaceCandidate, TWO_ELECTRON_TYPES, nbo_space_contribution, select_fixed_active_space,
)
from .models import ActiveSpaceResult, NBOData, pair_bonds, rectified_occupations

logger = logging.getLogger(__name__)


class ActiveSpaceSelector:
    """一次选择所需的索引。保留原 NBO 编号，允许只传入部分轨道。"""

    def __init__(self, data: NBOData, spin: int):
        if type(spin) is not int or spin < 0:
            raise ValueError("spin must be a non-negative integer (2S).")
        self.data = data
        self.spin = spin
        self.by_id = {orb.index: orb for orb in data.orbitals}
        self.occ = {orb.index: orb.occupancy for orb in data.orbitals}
        if data.occupations is not None:
            self.occ = dict(zip(self.by_id, map(float, data.occupations), strict=True))

    def result(self, indices: list[int], method: str) -> ActiveSpaceResult:
        if len(set(indices)) != len(indices):
            raise ValueError(f"Active Orbital Indices contains duplicated values: {indices}.")
        atoms = []
        nae = -self.spin
        for index in indices:
            if type(index) is not int or index not in self.by_id:
                raise ValueError(f"Unknown NBO index {index}. AOI uses one-based NBO indices.")
            orb = self.by_id[index]
            electrons, _ = nbo_space_contribution(orb.orbital_type, len(orb.connection))
            nae += electrons
            atoms.extend(orb.connection)
        nao = len(atoms)
        if nae <= 0 or nao <= 0 or self.spin > min(nae, 2 * nao - nae):
            raise ValueError(f"Invalid active space ({nae} electrons / {nao} orbitals) for spin={self.spin}.")
        return ActiveSpaceResult(nae, nao, list(indices), atoms, method)

    def fixed(self, nae: int, nao: int) -> list[int]:
        candidates = []
        for index in self.data.occupied:
            orb = self.by_id[index]
            if orb.orbital_type in TWO_ELECTRON_TYPES:
                counts = nbo_space_contribution(orb.orbital_type, len(orb.connection))
                candidates.append(ActiveSpaceCandidate(index - 1, self.occ[index], *counts))
        return [i + 1 for i in select_fixed_active_space(candidates, nae, nao, self.spin)]

    def by_atoms(self, aoa: list[int], bond_first: bool, nolp: bool) -> list[int]:
        # 原子可重复指定。每个局域轨道消耗一次对应原子。
        remaining = Counter(aoa)
        occupied = self.data.occupied
        order = [occupied[i] for i in np.argsort([self.occ[j] for j in occupied])]
        if bond_first:
            order.sort(key=lambda i: len(self.by_id[i].connection) == 1)
        selected = []
        for index in order:
            centers = self.by_id[index].connection
            if nolp and len(centers) == 1:
                continue
            needed = Counter(centers)
            if needed <= remaining:
                selected.append(index)
                remaining -= needed
                if not remaining:
                    return selected
        raise ValueError(f"Uncovered active atoms: {list(remaining.elements())}. Check AOA and NOLP.")

    def by_bonds(self, bonds: list[list[int]]) -> list[int]:
        # 旧工作流按系数平方和得到主要贡献原子。无系数时使用调用方的连接信息。
        contributions = self.data.atom_contributions
        order = sorted(self.data.occupied, key=self.occ.__getitem__)
        selected = []
        for pair in bonds:
            for index in order:
                atoms = contributions[index] if contributions is not None else self.by_id[index].connection
                if index not in selected and set(atoms) == set(pair):
                    selected.append(index)
                    break
            else:
                raise ValueError(f"No suitable orbital found for active atom pair {pair}.")
        return selected

    def threshold(self, value: float, rectified: bool = False) -> ActiveSpaceResult:
        values = self.occ
        lower = 0.01 if self.spin else 0.02
        if rectified:
            orbitals = self.data.orbitals
            values = rectified_occupations(orbitals, pair_bonds(orbitals))
            lower = 1.0
        indices = [i for i, occ in values.items() if lower < occ <= value]
        if not indices:
            raise ValueError("No active orbitals selected by the occupation threshold.")
        return self.result(indices, "rethre" if rectified else "threshold")

    def iterative(self, maximum: float) -> ActiveSpaceResult:
        if not self.data.occupied:
            raise ValueError("No occupied orbitals available for iterative selection.")
        limit = min(min(self.occ[i] for i in self.data.occupied) + 0.002, maximum)
        result = self.threshold(limit)
        for _ in range(1000):
            if result.nao < 14:
                break
            limit -= 0.002
            result = self.threshold(limit)
        result.method = "iterative"
        return result

    def automatic(self, nolp: bool) -> ActiveSpaceResult:
        result = None
        reasons: dict[int, list[str]] = {}
        for reasons in automatic_candidates(self.data.orbitals, self.spin, nolp):
            if not reasons:
                return self.iterative(2.0)
            result = self.result(sorted(reasons), "auto")
            if result.nae < 14 or result.nao < 14:
                break
        if result is None:
            raise ValueError("No automatic selection thresholds available.")
        for i in result.aoi:
            orb = self.by_id[i]
            logger.info("Selected NBO orbital %s: %s(%s) occ=%.5f, atoms: %s, reason: %s",
                        i, orb.orbital_type, orb.orbital_number, orb.occupancy,
                        orb.connection, "; ".join(reasons[i]))
        return result


def select_active_space(
    data: NBOData, *, spin: int = 0, nae: int = 0, nao: int = 0,
    aoa: list[int] | None = None, aoi: list[int] | None = None,
    aoa_bond: list[list[int]] | None = None, threshold: float = 0, rethre: float = 0,
    bond_first: bool = False, nolp: bool = False,
) -> ActiveSpaceResult:
    """按 AOA、AOA_BOND、AOI、固定大小、占据数阈值、自动规则的优先级选择。

    spin 为 2S。AOI 和 AOA 均从 1 开始。显式给出轨道或原子时，
    同时提供的 nae、nao 用于核对大小。开壳层选择使用 alpha 轨道。
    """
    if any(type(n) is not int or n < 0 for n in (nae, nao)) or bool(nae) != bool(nao):
        raise ValueError("Provide both nae and nao as positive integers or omit both.")
    if any(not isfinite(t) or t < 0 for t in (threshold, rethre)):
        raise ValueError("Occupation thresholds must be finite and non-negative.")
    if aoa and aoa_bond:
        raise ValueError("aoa and aoa_bond cannot both be set.")
    selector = ActiveSpaceSelector(data, spin)
    if aoa:
        result = selector.result(selector.by_atoms(aoa, bond_first, nolp), "aoa")
    elif aoa_bond:
        result = selector.result(selector.by_bonds(aoa_bond), "aoa_bond")
    elif aoi:
        result = selector.result(aoi, "aoi")
    elif nae and nao:
        result = selector.result(selector.fixed(nae, nao), "fixed")
    elif threshold:
        result = selector.threshold(threshold)
    elif rethre:
        result = selector.threshold(rethre, rectified=True)
    else:
        result = selector.automatic(nolp)
    if nae and (result.nae, result.nao) != (nae, nao):
        raise ValueError(
            "Active space derived from active orbital indices does not match expected values: "
            f"derived ({result.nae} electrons / {result.nao} orbitals) vs "
            f"expected ({nae} electrons / {nao} orbitals)."
        )
    if result.nae >= 14 or result.nao >= 14:
        logger.warning("Large active space: %s electrons / %s orbitals.", result.nae, result.nao)
    logger.info("Selected active space: %s electrons / %s orbitals, AOI %s", result.nae, result.nao, result.aoi)
    return result
