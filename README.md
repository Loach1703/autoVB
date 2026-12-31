# autoVB

[![PyPI version](https://img.shields.io/pypi/v/autovb.svg)](https://pypi.org/project/autovb/)
[![Python versions](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/autovb/)
[![Unit tests](https://github.com/Loach1703/autoVB/actions/workflows/tests.yml/badge.svg?branch=dev)](https://github.com/Loach1703/autoVB/actions/workflows/tests.yml?query=branch%3Adev)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Loach1703/autoVB/blob/main/LICENSE)

`autoVB` is a Python workflow tool for preparing and running XMVB valence-bond calculations.
It can select an active space, prepare initial guesses, generate XMVB input files, run calculations, and produce result summaries and SVG plots.

The full documentation is available in [UserGuide.md](https://github.com/Loach1703/autoVB/blob/main/UserGuide.md) and [UserGuide_en.md](https://github.com/Loach1703/autoVB/blob/main/UserGuide_en.md).

## Installation

Use Python 3.11 or newer. Install the published package from PyPI with

```bash
python -m pip install autovb
autovb --help
```

The base package includes NumPy and RDKit. It supports active-space selection,
in-memory XMI generation, Rumer ordering, file conversion and SVG drawing.
For an editable installation from a source checkout, run `python -m pip install -e .`.

| Additional functionality | Installation |
| --- | --- |
| Gaussian/FCH workflow | `python -m pip install "autovb[gaussian]"` |
| GVB workflow | `python -m pip install "autovb[gvb]"` |
| PNG rendering | `python -m pip install "autovb[visualization]"` |
| Interactive HTML | `python -m pip install "autovb[visualization-html]"` |

The Gaussian and GVB extras install PySCF and Pyssian. Gaussian-style `.autovb` and
`.gjf` inputs use Pyssian. Reading FCH files, including via `nbo_file`, `nbo2xmi` or
`fch2vb`, also requires MOKIT. Install MOKIT separately in the same environment.

```bash
conda install -c mokit -c conda-forge mokit
```

## External programs for calculations

- Gaussian and `formchk` for the default NBO workflow
- XMVB (`xmvb`) for VB calculations
- MOKIT (`automr`) and GAMESS (`rungms`) when using `guess=gvb`

Example environment configuration:

```bash
export GAUSS_EXE=/share/apps/gaussian/g16/g16
export PATH=/share/apps/gaussian/16/formchk:$PATH
export PATH=/share/apps/xmvb/latest/bin:$PATH
export PATH=/share/apps/mokit/bin:$PATH
export GMS=/share/apps/gamess/rungms
```

Adjust these paths for your local installation. Add them to `~/.bashrc` or the corresponding shell startup file if they should persist between sessions.

## Active-space selection in Python

Call `select_active_space` with in-memory NBO records. This API only needs NumPy at runtime.
It does not read files or start Gaussian or XMVB.

```python
from autoVB import NBOData, NBOOrbital, select_active_space

data = NBOData(orbitals=[
    NBOOrbital(index=14, occupancy=1.91, orbital_type="BD", connection=[1, 2]),
    NBOOrbital(index=16, occupancy=1.94, orbital_type="LP", connection=[3]),
    NBOOrbital(index=18, occupancy=0.09, orbital_type="BD*", connection=[1, 2]),
])
result = select_active_space(data, nae=4, nao=3)
print(result.nae, result.nao, result.aoi, result.active_atoms)
# 4 3 [14, 16] [1, 2, 3]
```

Omit `nae` and `nao` for automatic selection. Atom and NBO numbers start at 1.
Use `result.aoi` directly in autoVB input with the same orbital numbering.

## Generate XMI from memory

`generate_xmi` returns a string. Pass `output="H2.xmi"` to write the same text to disk.
This example uses illustrative coefficients. Use actual NBO coefficients for calculations.

```python
import numpy as np
from autoVB import MolecularData, NBOData, NBOOrbital, VBSettings, generate_xmi

mol = MolecularData(
    symbols=["H", "H"],
    coordinates=np.array([[0, 0, 0], [0, 0, 0.74]]),
    charge=0, spin=0, nelectron=2,
    ao_labels=[(0, "H", "1s", ""), (1, "H", "1s", "")],
    atom_ao_slices=[(0, 1), (1, 2)],
)
nbo = NBOData(
    orbitals=[NBOOrbital(14, 2.0, "BD", connection=[1, 2])],
    coefficients=np.array([[0.55, 0.55]]),
)
text = generate_xmi(
    mol, nbo, basis="sto-3g", name="H2",
    settings=VBSettings(xmitype="2026", atom_slice=True),
)
```

- Include every occupied orbital as well as any virtual orbitals you select. Each coefficient row matches one entry in `orbitals`, even when NBO numbers are sparse. Each column represents one AO. Use `occupied_indices` for explicit one-based occupied NBO numbers. Open shells require (N + 2S) / 2 occupied alpha records.
- Supply `ao_order="gaussian"` (default), `"gamess"` or `"xmvb"` for Cartesian D/F components. The last option preserves the supplied order. For `guess="pnbo"`, supply `pnbo_coefficients`.
- To reuse a selection, pass `selection=select_active_space(nbo, spin=mol.spin)`. Otherwise the API selects orbitals using `settings`. By default, `generate_xmi` follows the supplied AOA order and uses Rumer ordering when AOA is absent. Set `active_order="none"` to keep the expanded NBO order.
- This API generates a single input. Use `orb="oeo_direct"` for direct OEO. Use the regular workflow for a preceding HAO calculation.

## Command-Line Tools

Run `<command> --help` to see all options.

| Command | Purpose |
| --- | --- |
| `autovb` | Run the complete autoVB workflow from an `.autovb`, `.gjf`, or `.xmi` input. |
| `xyz2nbo` | Generate a Gaussian NBO `.gjf` input from an `.xyz` file. |
| `nbo2xmi` | Generate an XMVB `.xmi` input from an NBO `.fch`/`.chk` result. |
| `fch2vb` / `fch2xmi` | Convert `.fch` orbitals into a minimal XMVB `.xmi` initial guess. |
| `xmoview` / `xmo2svg` / `draw_xmo` | View XMO structures as 2D SVG, 3D PNG, or interactive HTML (`-f svg/png/html`). |
| `xmo2png` | Alias for `xmoview` with PNG as the default output format. |
| `xmo2html` | Alias for `xmoview` with interactive HTML as the default output format. |
| `xmo2json` | Convert an XMVB `.xmo` output into a JSON summary. |
| `xmo2xmi` | Replace an `.xmi` initial guess with the matching `.orb` file. |

Typical examples:

```bash
autovb C6H6.autovb
xyz2nbo C6H6.xyz 6-31g*
nbo2xmi C6H6.fch 6-31g*
fch2xmi C6H6.fch -o C6H6_guess.xmi
xmoview C6H6_vb.xmo
xmoview C6H6_vb.xmo -f png
xmo2html C6H6_vb.xmo
xmo2json C6H6_vb.xmo
```

See [UserGuide.md](https://github.com/Loach1703/autoVB/blob/main/UserGuide.md) for input syntax, active-space selection, GVB/BOVB workflows, plotting options, and detailed examples.

For the optional PyVista renderer, install `pip install -e '.[visualization]'`, then run
`xmoview C6H5NH2_nbo_vb.xmo -f png`.
The output is `C6H5NH2_nbo_vb.png`; a working EGL/OSMesa or desktop OpenGL backend is required even for off-screen rendering.

For an offline interactive HTML, install `pip install -e '.[visualization-html]'` and use
`xmoview C6H5NH2_nbo_vb.xmo -f html --view optimized3d -m 6`.

All drawing aliases share defaults: top 6 structures, CC/Lowdin weights displayed (ranked by Lowdin), 3 panels per row, and hidden atom/connection labels. SVG hides ordinary hydrogens by default; PNG/HTML show all hydrogens by default. Use `--show-hydrogens` or `--hide-hydrogens` to override; active hydrogens remain visible. Use `-o figure.svg/png/html` for a custom output name; its extension determines the format. `--layout` controls SVG layout and `--view` controls the PNG/HTML camera (default: `optimized3d`); `--projection` remains a compatibility alias. HTML uses Rank tabs and rejects grid/size/transparent-background options.

PNG/HTML retain the original element colors by default (`--color-scheme element`). Use `--color-scheme highlight` for a light-gray framework and bright-red active electron-pair lines, dots and charge-change labels; atom spheres retain their element colors. For example: `xmo2png molecule.xmo --color-scheme highlight` or `xmo2html molecule.xmo --color-scheme highlight`.

PNG includes one shared atom-color legend below the grid; HTML shows the same visible-element colors in its upper-right corner. Only visible elements are listed, using the atom sphere colors for either color scheme. Use `--hide-legend` to hide this key; structure weights are retained. SVG has no atom-color legend.

Charge-change labels are larger and bold in SVG/PNG/HTML and use the full minus sign `−`. Add `--circle-charges` to draw an outline circle around each complete charge label; circles are off by default. `--hide-charges` hides both text and circles.

### 代码组织

- `active_space/`：独立的 NBO 活性空间数据模型和选择算法。
- `models.py`：公共参数、输入数据和透传数据模型，不依赖主工作流。
- `main.py`：Gaussian、NBO/GVB、XMVB 等计算阶段的工作流编排。
- `cli/`：命令行参数解析、调用工具和显示结果。
- `vbkit/`：可独立调用的小工具，包括格式转换、初猜更新、JSON/数据集导出和绘图。
- `io/`：文件解析、文本格式转换和结果序列化；`draw_xmo/` 提供具体绘图实现。

Python 调用建议从 `autoVB.models` 导入公共模型，从 `autoVB.vbkit` 的具体工具模块导入功能函数，例如 `from autoVB.vbkit.xmi2xmi import xmi2xmi_file`。原有 `autoVB.main` 模型导入和 CLI 模块中的工具函数导入继续兼容。


## Citation

If you use autoVB in a publication, cite the software using [CITATION.cff](https://github.com/Loach1703/autoVB/blob/dev/CITATION.cff)
and include the version you used. To check the installed version, run
`python -c "import autoVB; print(autoVB.__version__)"`.

## License

[MIT](https://github.com/Loach1703/autoVB/blob/main/LICENSE)
