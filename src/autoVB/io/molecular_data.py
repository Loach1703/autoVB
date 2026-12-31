"""在 Gaussian/FCH 入口加载可选依赖，将 PySCF 分子转换为静态数据。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..models import MolecularData

if TYPE_CHECKING:
    from pyscf import gto


def require_gto():
    """仅在需要构建分子时加载 PySCF。"""
    try:
        from pyscf import gto
    except ModuleNotFoundError as exc:
        if exc.name != "pyscf":
            raise
        raise ImportError("This operation requires PySCF. Install pyscf or autoVB[gaussian].") from exc
    return gto


def load_mol_from_fch(path: str | Path) -> gto.Mole:
    """保留 GVB 和 FCH 导出工具需要的完整 PySCF 对象。"""
    try:
        from mokit.lib.gaussian import load_mol_from_fch as load
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in {"mokit", "pyscf"}:
            raise
        raise ImportError(
            "Reading FCH requires MOKIT and PySCF. Install autoVB[gaussian] or autoVB[gvb], "
            "then run 'conda install -c mokit -c conda-forge mokit'."
        ) from exc
    return load(path)


def as_molecular_data(mol: MolecularData | gto.Mole) -> MolecularData:
    """兼容原来的 Mole 调用方式。坐标统一为埃，保留 ECP 修正后的电子数。"""
    if isinstance(mol, MolecularData):
        return mol
    return MolecularData(
        symbols=[mol.atom_pure_symbol(i) for i in range(mol.natm)],
        coordinates=mol.atom_coords(unit="ANG"),
        charge=mol.charge,
        spin=mol.spin,
        nelectron=mol.nelectron,
        ao_labels=list(mol.ao_labels(fmt=False)),
        atom_ao_slices=[(int(start), int(end)) for _, _, start, end in mol.aoslice_by_atom()],
    )
