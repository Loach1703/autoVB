"""用内存中的轨道生成 XMI，不依赖量化软件。"""

from dataclasses import replace

import numpy as np
import pytest

from autoVB import (
    MolecularData, NBOData, NBOOrbital, VBSettings, generate_xmi, select_active_space,
)
from autoVB.io.readers import autoVBInputParser


@pytest.fixture
def hydrogen():
    molecule = MolecularData(
        ["H", "H"], np.array([[0, 0, 0], [0, 0, 0.74]]), 0, 0, 2,
        [(0, "H", "1s", ""), (1, "H", "1s", "")], [(0, 1), (1, 2)],
    )
    data = NBOData(
        [NBOOrbital(42, 0.01, "BD*", connection=[1, 2]),
         NBOOrbital(14, 1.99, "BD", connection=[1, 2])],
        coefficients=np.array([[0.71, -0.71], [0.70, 0.70]]),
    )
    return molecule, data


@pytest.mark.parametrize("dialect", ["4", "open", "2026"])
def test_memory_generation_and_roundtrip(hydrogen, dialect, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, data = hydrogen
    config = VBSettings(xmitype=dialect, atom_slice=True)
    selection = select_active_space(data)
    assert selection.aoi == [14]
    text = generate_xmi(mol, data, basis="sto-3g", settings=config, selection=selection)
    assert not list(tmp_path.iterdir())
    assert "0.7000000000" in text and "0.7100000000" not in text
    assert config.active_order == "default" and not config.aoi
    output = tmp_path / "job.inp"
    written = generate_xmi(mol, data, basis="sto-3g", settings=config, output=output)
    assert written == output.read_text()
    assert text.splitlines()[1:] == written.splitlines()[1:]
    settings = autoVBInputParser(output).input_data.vbsettings
    assert (settings.nae, settings.nao) == (2, 2)


def test_sparse_noncontiguous_occupied_orbitals(hydrogen):
    mol, data = hydrogen
    mol = replace(mol, symbols=["He", "He"], nelectron=4,
                  ao_labels=[(0, "He", "1s", ""), (1, "He", "1s", "")])
    data = NBOData(
        [NBOOrbital(11, 1.98, "LP", connection=[1]), *data.orbitals],
        coefficients=np.array([[0.81, 0], [0, 0.17], [0.63, 0.63]]),
        occupied_indices=[14, 11],
    )
    text = generate_xmi(mol, data, basis="test", settings=VBSettings(aoi=[11]))
    assert text.index("0.6300000000") < text.index("0.8100000000")
    assert "0.1700000000" not in text


def test_open_shell_and_pnbo(hydrogen):
    mol, data = hydrogen
    mol = replace(mol, nelectron=1, spin=1, charge=1)
    data = replace(data, coefficients=None, pnbo_coefficients=np.eye(2))
    text = generate_xmi(mol, data, basis="sto-3g", settings=VBSettings(guess="pnbo"))
    assert "ncharge=1" in text and "nmul=2" in text and "nae=1" in text


def test_d_order_is_explicit():
    mol = MolecularData(["He"], np.zeros((1, 3)), 0, 0, 2,
                        [(0, "He", "3d", x) for x in ("xx", "xy", "xz", "yy", "yz", "zz")],
                        [(0, 6)])
    data = NBOData([NBOOrbital(7, 1.98, "LP", connection=[1])],
                   coefficients=np.array([[1, 4, 6, 2, 3, 5]]))
    text = generate_xmi(mol, data, basis="test", ao_order="gaussian")
    direct = generate_xmi(mol, data, basis="test", ao_order="xmvb")
    assert text.index("2.0000000000") < text.index("4.0000000000")
    assert direct.index("2.0000000000") > direct.index("4.0000000000")


@pytest.mark.parametrize("coefficients", [None, [[1, 2]], [[1, 2], [3, np.nan]], [[1j, 0], [0, 1]]])
def test_invalid_coefficients_never_write(hydrogen, coefficients, tmp_path):
    mol, data = hydrogen
    with pytest.raises(ValueError, match="coefficient"):
        generate_xmi(mol, replace(data, coefficients=coefficients), basis="sto-3g", output=tmp_path / "job.xmi")
    assert not list(tmp_path.iterdir())


def test_incomplete_or_mismatched_orbitals(hydrogen):
    mol, data = hydrogen
    with pytest.raises(ValueError, match="occupied"):
        generate_xmi(mol, replace(data, occupied_indices=[]), basis="sto-3g")
    with pytest.raises(ValueError, match="pnbo_coefficients"):
        generate_xmi(mol, data, basis="sto-3g", settings=VBSettings(guess="pnbo"))
    with pytest.raises(ValueError, match="connections"):
        stale = replace(select_active_space(data), active_atoms=[1, 1])
        generate_xmi(mol, data, basis="sto-3g", selection=stale)


@pytest.mark.parametrize("options, expected", [
    ({}, [1, 2]),
    ({"aoa": [2, 1]}, [2, 1]),
    ({"active_order": "none"}, [2, 1]),
    ({"aoa": [2, 1], "active_order": "rumer"}, [1, 2]),
])
def test_memory_default_order_matches_workflow(hydrogen, options, expected):
    mol, data = hydrogen
    # 故意反转成键轨道的连接顺序，区分 Rumer 顺序和输入顺序。
    data.orbitals[1].connection = [2, 1]
    text = generate_xmi(mol, data, basis="sto-3g", settings=VBSettings(**options))
    labels = [line.split()[-1] for line in text.splitlines() if "Localization in atom" in line]
    assert labels == [f"{atom}H" for atom in expected]
