"""验证分子数据转换，以及未安装可选计算依赖时的 NBO 分析。"""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autoVB import MolecularData
from autoVB.io.molecular_data import as_molecular_data
from autoVB.utils.utils import get_orbital_atom_contribution, pyscf_to_xyz


def test_molecular_data_preserves_atom_mapping_and_spin():
    mol = SimpleNamespace(
        natm=2, charge=1, spin=1, nelectron=3,
        atom_pure_symbol=["Li", "H"].__getitem__,
        atom_coords=lambda unit: {"ANG": np.array([[0, 0, 0], [0, 0, 1.6]])}[unit],
        ao_labels=lambda fmt: [(0, "Li", "1s", ""), (0, "Li", "2s", ""), (1, "H", "1s", "")],
        aoslice_by_atom=lambda: np.array([[0, 2, 0, 2], [2, 3, 2, 3]]),
    )
    data = as_molecular_data(mol)
    assert as_molecular_data(data) is data
    assert (data.nelectron, data.charge, data.spin, data.nbf) == (3, 1, 1, 3)
    assert data.to_xyz() == pyscf_to_xyz(mol)
    assert data.atom_ao_slices == [(0, 2), (2, 3)]
    orbitals = np.array([[0.1, 0.4, 0.8], [0.9, 0.3, 0.0]])
    assert get_orbital_atom_contribution(orbitals, data) == [[2, 1], [1]]
    assert get_orbital_atom_contribution(orbitals, mol) == get_orbital_atom_contribution(orbitals, data)


def test_inconsistent_ao_mapping_rejected():
    with pytest.raises(ValueError, match="AO labels"):
        MolecularData(["H"], np.zeros((1, 3)), 0, 1, 1, [(1, "H", "1s", "")], [(0, 1)])


def test_nbo_to_xmi_without_mokit_or_pyscf(tmp_path):
    (tmp_path / "h2.out").write_text(
        "(Occupancy) Bond orbital/ Coefficients/ Hybrids\n"
        "1. (2.00000) BD ( 1) H 1 - H 2\n"
        "2. (0.00000) BD*( 1) H 1 - H 2\n"
    )
    (tmp_path / "h2.37").write_text("H2\nNBO\n---\n0.707 0.707\n0.707 -0.707\n2 0\n")
    script = """
import sys
sys.modules["mokit"] = sys.modules["pyscf"] = None
sys.modules["rdkit"] = sys.modules["pyssian"] = None
from pathlib import Path
import numpy as np
from autoVB import MolecularData, VBSettings, XMVBNBO, autoVBInputData
from autoVB.cli import autovb, nbo, xmi, autovb_test
from autoVB.gvb.gvb import XMVBGVB
from autoVB.vbkit.fch2vb import fch2vb_impl
from autoVB.io.molecular_data import require_gto, load_mol_from_fch
from autoVB.io.writers import write_xmi_file
for operation in (require_gto, lambda: load_mol_from_fch("h2.fch")):
    try:
        operation()
    except ImportError as error:
        assert "autoVB[gaussian]" in str(error)
    else:
        raise AssertionError("Missing optional dependency was not reported")
mol = MolecularData(["H", "H"], np.array([[0, 0, 0], [0, 0, 0.74]]), 0, 0, 2,
                    [(0, "H", "1s", ""), (1, "H", "1s", "")], [(0, 1), (1, 2)])
params = autoVBInputData("h2", Path("h2.out"), "h2", "vbscf", "sto-3g", mol.to_xyz(),
                         vbsettings=VBSettings(nae=2, nao=2, atom_slice=True, active_order="seq"))
model = XMVBNBO("h2", mol, params)
assert model.get_aoi(auto_set=True) == (2, 2, [0])
model.split_inactive_active_orbitals([0])
np.testing.assert_allclose(model.get_atom_sliced_orbital(model.orbital_matrix[0], 2), [0, 0.707])
write_xmi_file("h2.xmi", model.get_xmidata(), params.xmi_passthrough)
Path("h2.36").write_text("H2\\nPNBO\\n---\\n1 0\\n0 1\\n")
np.testing.assert_equal(model.nbo_parser.pnbo_orbital_matrix, np.eye(2))
"""
    source = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True,
                   env=dict(os.environ, PYTHONPATH=str(source)), timeout=30)
    text = (tmp_path / "h2.xmi").read_text().lower()
    assert "$gus" in text and "nae=2" in text and "nao=2" in text
