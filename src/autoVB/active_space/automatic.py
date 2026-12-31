"""按占据数和 BD/BD* 配对关系自动选择 NBO。"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
import logging

from .models import NBOOrbital, pair_bonds


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Limits:
    bd: float
    paired_bd: float
    paired_star: float
    strong_star: float
    lp: float


def _thresholds(spin: int) -> Iterator[_Limits]:
    """按原工作流逐项收紧阈值，每次调整后都重新判断空间大小。"""
    if spin:
        current = _Limits(0.98, 0.995, 0.03, 0.06, 0.98)
        limit = _Limits(0.95, 0.95, 0.075, 0.15, 0.95)
    else:
        current = _Limits(1.96, 1.99, 0.06, 0.12, 1.96)
        limit = _Limits(1.9, 1.9, 0.15, 0.3, 1.9)
    yield current
    while current != limit:
        if current.lp > limit.lp:
            current = replace(current, lp=max(limit.lp, round(current.lp - 0.005, 10)))
            yield current
        if current.paired_bd > limit.paired_bd or current.paired_star < limit.paired_star:
            current = replace(
                current,
                paired_bd=max(limit.paired_bd, round(current.paired_bd - 0.003, 10)),
                paired_star=min(limit.paired_star, round(current.paired_star + 0.001, 10)),
            )
            yield current
        if current.strong_star < limit.strong_star:
            current = replace(current, strong_star=min(limit.strong_star, round(current.strong_star + 0.1, 10)))
            yield current
        if current.bd > limit.bd:
            current = replace(current, bd=max(limit.bd, round(current.bd - 0.005, 10)))
            yield current


def automatic_candidates(
    orbitals: list[NBOOrbital], spin: int, nolp: bool,
) -> Iterator[dict[int, list[str]]]:
    """逐轮返回命中的轨道与原因。同一轨道只计一次。"""
    bonds = [orb for orb in orbitals if orb.orbital_type == "BD"]
    pairs = pair_bonds(orbitals)
    lone_pairs = [orb for orb in orbitals if orb.orbital_type in ("LP", "LP*")]
    for t in _thresholds(spin):
        selected: dict[int, list[str]] = {}
        for orb in bonds:
            if len(bonds) <= 5:
                selected.setdefault(orb.index, []).append("BD-small: BD count<=5")
            if 0 < orb.occupancy < t.bd:
                selected.setdefault(orb.index, []).append(f"BD<{t.bd:.3f}")
        for pair in pairs:
            bond, anti = pair.bond, pair.antibond
            if 0 < bond.occupancy < t.paired_bd and anti.occupancy > t.paired_star:
                selected.setdefault(bond.index, []).append(
                    f"BD-BD*: BD<{t.paired_bd:.3f} and BD*>{t.paired_star:.3f}"
                )
            if anti.occupancy > t.strong_star:
                selected.setdefault(bond.index, []).append(f"BD*>{t.strong_star:.3f}")
        if not nolp:
            for orb in lone_pairs:
                if 0 < orb.occupancy < t.lp:
                    selected.setdefault(orb.index, []).append(f"LP/LP*<{t.lp:.3f}")
        logger.debug("NBO thresholds %s, selected %s", t, selected)
        yield selected
