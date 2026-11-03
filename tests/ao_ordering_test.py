from types import SimpleNamespace

import numpy as np
import pytest

from autoVB.gvb.gvb import XMVBGVB
from autoVB.nbo.nbo import XMVBNBO
from autoVB.utils.ao_ordering import (
    cartesian_shell_indices_from_fch, reorder_cartesian_orbitals,
)
from autoVB.vbkit import fch2vb


# 用多项式分量编号独立验证排序，不从实现中的置换表生成期望值。
GAUSSIAN_F = [301, 307, 310, 304, 302, 303, 306, 309, 308, 305]
GAMESS_F = [301, 307, 310, 302, 303, 304, 308, 306, 309, 305]
D = [201, 204, 206, 202, 203, 205]


@pytest.mark.parametrize("model_type,source_f", [(XMVBNBO, GAUSSIAN_F), (XMVBGVB, GAMESS_F)])
def test_workflow_reorders_d_and_f_from_its_actual_source(model_type, source_f):
    model = model_type.__new__(model_type)
    source = np.array([[11, *D, 12, *source_f, 13], [21, *D, 22, *source_f, 23]])
    model.orbital_matrix = source.copy()
    model.dxx_indices = [2]
    model.fxxx_indices = [9]
    model._change_orbital_order()
    expected = [[a, *range(201, 207), b, *range(301, 311), c]
                for a, b, c in [(11, 12, 13), (21, 22, 23)]]
    np.testing.assert_array_equal(model.orbital_matrix, expected)
    np.testing.assert_array_equal(source[0, 8:18], source_f)


def test_shell_positions_use_cartesian_expansion_and_actual_fch(tmp_path):
    path = tmp_path / "mixed.fch"
    # 按笛卡尔展开计数：SP=4、球谐 D=6、球谐 F=10、S=1、D=6、G=15、F=10。
    path.write_text("Shell types                                I   N=           7\n -1 -2 -3 0 2 -4 3\n")
    assert cartesian_shell_indices_from_fch(path) == ([5, 22], [11, 43], 52)


def vec(matrix):
    return "$VEC\n" + "\n".join(
        f"{i:2d}{j // 5 + 1:3d}" + "".join(f"{v:15.8E}" for v in row[j:j+5])
        for i, row in enumerate(matrix, 1) for j in range(0, len(row), 5)
    ) + "\n$END\n"


def test_fch2vb_reads_gamess_with_d_and_f_reordering(tmp_path, monkeypatch):
    path = tmp_path / "guess.fch"
    # 两个 D 壳、一个由 fch2inp 展开的球谐 F 壳，以及一个 SP 壳。
    path.write_text("Shell types                                I   N=           4\n 2 -2 -3 -1\n")
    matrix = np.array([[*D, *D, *GAMESS_F, 401, 402, 403, 404]], dtype=float)
    path.with_suffix(".inp").write_text(vec(matrix))
    calls = []
    monkeypatch.setattr(fch2vb.subprocess, "run", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(fch2vb, "load_mol_from_fch", lambda p: SimpleNamespace(nelectron=2, charge=0, spin=0))
    monkeypatch.setattr(fch2vb, "pyscf_to_xyz", lambda mol: "He 0 0 0")
    output = fch2vb.fch2vb_impl(path, norb=1)
    assert calls[0][0][0] == ["fch2inp", str(path)]
    gus = output.read_text().split("$gus\n", 1)[1].split("$end", 1)[0]
    coefficients = []
    for line in gus.splitlines()[2:]:
        if not line.strip() or line.startswith("#"):
            continue
        coefficients.extend(float(v) for v in line.split()[::2])
    np.testing.assert_array_equal(coefficients, [*range(201,207), *range(201,207),
                                               *range(301,311), 401,402,403,404])


def test_shell_out_of_bounds_is_reported():
    with pytest.raises(ValueError, match="exceeds"):
        reorder_cartesian_orbitals(np.zeros((2, 5)), [1], source="gamess")
