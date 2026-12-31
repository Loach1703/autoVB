"""验证公开选择接口，所有轨道数据都来自内存。"""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autoVB import ActiveSpaceResult, NBOData, NBOOrbital, select_active_space


def orbital(index, kind, occ, *atoms, number=1):
    return NBOOrbital(index, occ, kind, orbital_number=number, connection=list(atoms))


def test_public_api_is_independent_of_workflow_and_external_software(tmp_path):
    script = """
import sys
for name in ("mokit", "pyscf", "pyssian", "rdkit"):
    sys.modules[name] = None
from autoVB.active_space import NBOData, NBOOrbital, select_active_space
data = NBOData([NBOOrbital(14, 1.91, "BD", connection=[4, 6])])
assert select_active_space(data).aoi == [14]
assert not {"autoVB.main", "autoVB.nbo.nbo", "autoVB.io.readers"} & sys.modules.keys()
"""
    source = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-c", script], env=dict(os.environ, PYTHONPATH=str(source)),
                   cwd=tmp_path, check=True, timeout=30)
    assert not list(tmp_path.iterdir())


def test_fixed_space_respects_sparse_indices_and_high_precision_occupations():
    data = NBOData(
        [orbital(20, "BD", 1.90, 3, 4), orbital(14, "BD", 1.90, 1, 2),
         orbital(32, "LP", 1.98, 4), orbital(42, "BD*", 0.10, 1, 2)],
        occupations=np.array([1.89999, 1.90001, 1.98, 0.10]),
    )
    result = select_active_space(data, nae=4, nao=3)
    assert result == ActiveSpaceResult(4, 3, [20, 32], [3, 4, 4], "fixed")
    assert select_active_space(data, aoi=[14, 32]).aoi == [14, 32]
    with pytest.raises(ValueError, match="No exact combination"):
        select_active_space(data, nae=6, nao=6)


def test_automatic_and_rectified_rules_use_matching_bond_numbers():
    bonds = [orbital(i, "BD", 1.98, 1, 2, number=i) for i in range(1, 7)]
    data = NBOData(bonds + [orbital(8, "BD*", 0.1, 2, 1, number=3),
                           orbital(10, "LP", 1.95, 3)])
    assert select_active_space(data).aoi == [3, 10]
    assert select_active_space(data, nolp=True).aoi == [3]
    assert select_active_space(data, rethre=1.93).aoi == [3]
    assert select_active_space(data, threshold=1.96).aoi == [8, 10]


def test_automatic_tightening_and_fallback():
    data = NBOData([orbital(i, "BD", 1.958, i, i + 1) for i in range(1, 8)]
                   + [orbital(8, "BD", 1.84, 9, 10)])
    assert select_active_space(data).aoi == [8]
    result = select_active_space(NBOData([orbital(7, "LP", 1.998, 2)]))
    assert (result.method, result.aoi) == ("iterative", [7])


def test_atom_priority_repeated_centers_and_contributions():
    data = NBOData([orbital(1, "LP", 1.7, 1), orbital(2, "LP", 1.8, 2),
                    orbital(3, "BD", 1.9, 1, 2)],
                   atom_contributions={1: [2], 2: [1], 3: [1, 2]})
    assert select_active_space(data, aoa=[1, 2]).aoi == [1, 2]
    assert select_active_space(data, aoa=[1, 2], bond_first=True).aoi == [3]
    assert select_active_space(data, aoa=[1, 1, 2], bond_first=True).active_atoms == [1, 2, 1]
    assert select_active_space(data, aoa_bond=[[1]]).aoi == [2]
    with pytest.raises(ValueError, match="Uncovered"):
        select_active_space(data, aoa=[1], nolp=True)


def test_spin_correction_and_explicit_aoi():
    data = NBOData([orbital(1, "BD", 0.90, 1, 2), orbital(3, "LP", 0.97, 3)])
    assert select_active_space(data, spin=1, nae=3, nao=3).aoi == [1, 3]
    assert select_active_space(data, spin=1, aoi=[3, 1]).nae == 3
    with pytest.raises(ValueError, match="Invalid active space"):
        select_active_space(data, spin=0, nae=3, nao=3)
    with pytest.raises(ValueError, match="does not match"):
        select_active_space(data, aoi=[1], nae=4, nao=3)


@pytest.mark.parametrize("options", [{"aoi": [0]}, {"aoi": [1, 1]}, {"nae": 4}, {"spin": -1}])
def test_invalid_requests(options):
    with pytest.raises(ValueError):
        select_active_space(NBOData([orbital(1, "BD", 1.92, 1, 2)]), **options)
