# autoVB User Guide

---
## 1. Introduction
`autoVB`(v0.1.5) is an intelligent automation tool for XMVB calculations that operates directly from molecular structures. It automatically calls Gaussian for NBO calculations, intelligently chooses the active space, supplies reliable initial guesses, generates XMVB input files, runs the calculations, and delivers visual result analysis—all without manual intervention, thereby greatly reducing the complexity of valence bond theory computations.
If you are not familiar with valence bond theory, refer to the [XMVB tutorial](https://xmvb.xmu.edu.cn/xmvb-course-cn/).

### 1.1 Environment Configuration
Run `pip install .` in the source directory to install NumPy, RDKit and the base tools, including SVG drawing and Rumer ordering. Gaussian-style input requires Pyssian. Use `pip install '.[gaussian]'` for Gaussian/FCH or `pip install '.[gvb]'` for GVB. Both extras add Pyssian and PySCF. Install MOKIT separately with `conda install -c mokit -c conda-forge mokit`. Setting `nbo_file` skips Gaussian execution but still requires MOKIT and PySCF to read the FCH file.

The Python API `XMVBNBO(filename, mol, input_data)` accepts either `autoVB.MolecularData` or a PySCF Mole. With `MolecularData`, analysis of matching Gaussian NBO `.out` and `.37` files requires neither MOKIT nor PySCF. Only `guess=pnbo` needs the additional `.36` file. Supply coordinates in angstroms, 2S as `mol.spin`, multiplicity as `input_data.spin`, and the basis name as `input_data.basis`. AO labels and atom slices must match the coefficient matrix.

Before running `autoVB`, make sure the following executables are available: Gaussian, `formchk`, and `xmvb`. When using `guess=gvb`, MOKIT's `automr` and GAMESS's `rungms` must also be available. A typical configuration is shown below:
```bash
# Specify the full path to the Gaussian executable (or its directory)
export GAUSS_EXE=/share/apps/gaussian/g16/g16
# Add the XMVB and formchk directories to PATH (adjust these example paths as needed)
export PATH=/share/apps/xmvb/latest/bin:$PATH
export PATH=/share/apps/gaussian/16/formchk:$PATH
# MOKIT automr and GAMESS rungms are required when guess=gvb
export PATH=/share/apps/mokit/bin:$PATH
export GMS=/share/apps/gamess/rungms
```

Add the configuration to `~/.bashrc`, `~/.profile`, or `~/.zshrc` to make it persistent:
```bash
echo 'export GAUSS_EXE=/share/apps/gaussian/g16/g16' >> ~/.bashrc
echo 'export PATH=/share/apps/xmvb/latest/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

Note: `find_executable_in_env` and `find_tool` in `autoVB` search environment variables and `PATH` first. If `GAUSS_EXE` is set, make sure it points to the correct executable or directory. Otherwise, add `g16`, `formchk`, and `xmvb` to `PATH`.

## 2. Input Files
### 2.1 Input File Examples
Two input formats are supported. The default format closely resembles a Gaussian `.gjf` file:

```bash
%mem=4GB
%nprocshared=4
#p vbscf(4,4)/cc-pVDZ

autovb{}

0 1
C   -3.329219900   2.091826940   0.000000000
H   -2.839967430   1.120094350  -0.000000040
H   -4.414989510   2.089928580   0.000000000
C   -2.624068780   3.231943550   0.000000010
H   -3.149818500   4.187367240   0.000000030
C   -1.168018280   3.297558130   0.000000020
H   -0.642289190   2.342122530   0.000000040
C   -0.462840870   4.437656730   0.000000010
H   -0.952055180   5.409407090  -0.000000040
H    0.622929910   4.439514340  -0.000000010
```

The other format resembles an XMVB `.xmi` input file. Use the `.xmi` file extension to select this format. If the extension is incorrect, `autoVB` will also attempt to identify the format automatically. See the [XMVB documentation](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#input) for details:
```bash
C4H6
$ctrl
vbscf
nao=4
nae=4
basis=cc-pvdz
$end

$actorb
1
4
6
8
$end

$geo
C   -3.329219900   2.091826940   0.000000000
H   -2.839967430   1.120094350  -0.000000040
H   -4.414989510   2.089928580   0.000000000
C   -2.624068780   3.231943550   0.000000010
H   -3.149818500   4.187367240   0.000000030
C   -1.168018280   3.297558130   0.000000020
H   -0.642289190   2.342122530   0.000000040
C   -0.462840870   4.437656730   0.000000010
H   -0.952055180   5.409407090  -0.000000040
H    0.622929910   4.439514340  -0.000000010
$end
```

### 2.2 Route Section (the line beginning with `#`)
The route section must use the format `# method(nae,nao)/basis-set` or `# method/basis-set`. For `.xmi` input files, these parameters are specified in the `$ctrl` block instead.

#### 2.2.1 Method
Currently supported methods include `vbscf`, `vbpt2`, `lam-dfvb`, `blw`, and `tbvbscf`. Active-space selection options are not available for `blw`.

#### 2.2.2 Explicit Active-Space Specification
The numbers of active electrons and active orbitals can be declared explicitly in parentheses after the method name, for example, `vbscf(4,4)`. If they are omitted, `autoVB` determines the active space automatically. Values specified here override the corresponding settings in `autovb{}`.

#### 2.2.3 Basis Set
The basis set used for the calculation. Any basis set supported by both Gaussian and XMVB can be used.

#### 2.2.4 Geometry Optimization
The `opt` option has not yet been implemented.

### 2.3 Title-Line Control Parameters
In the title line of the input file, use the `autovb{...}` syntax to control the valence bond calculation. Note that `nae` and `nao` values specified in the `#` route section override the values given here.

#### 2.3.1 Active-Space Selection Parameters

During automatic active-space selection, `autoVB` reads the orbital types, occupation numbers, and atomic connectivity from the Gaussian NBO results. It then determines the active orbitals according to the following priority:

1. If `aoa` is provided, related NBOs are searched for on the specified atoms. If `aoa_bond` is provided, bonding orbitals are searched for on the specified atom pairs.
2. If `aoi` is provided, the specified NBO indices are used directly.
3. If only `nae` and/or `nao` are provided, occupied NBOs are selected in ascending order of NBO occupation number.
4. If `threshold` is provided, orbitals satisfying `1 < occ <= threshold` are selected first.
5. If none of the parameters above are provided, the default rules are used. These rules select low-occupation `BD` orbitals, bonding/antibonding pairs for which the `BD` occupation is low and the corresponding `BD*` occupation is significant, and low-occupation `LP` orbitals. The default thresholds are `BD < 1.96`, `BD < 1.99 and BD* > 0.06`, and `LP < 1.96`. If `nolp` is enabled, `LP` orbitals are skipped.

The default rules automatically tighten the thresholds according to the resulting numbers of active electrons and orbitals to avoid an excessively large active space. If the active space remains too large, the program issues a warning and recommends specifying `aoa`, `aoi`, or `nae`/`nao` manually.

##### 2.3.1.1 nae=n
Explicitly specifies the number of active electrons. If omitted, `autoVB` selects the active space automatically from the NBO occupation numbers.

##### 2.3.1.2 nao=n
Explicitly specifies the number of active orbitals. If omitted, `autoVB` selects the active space automatically from the NBO occupation numbers.

##### 2.3.1.3 aoa/aat=(n1, n2, ...)
Specifies the Active Orbital Atom sequence, with `aat` as an alias, i.e., the indices of the atoms involved in the active space. For example, `aoa=(1,2,3,4)` or `aat=(1,2,3,4)` automatically searches for NBOs on atoms 1 through 4 and uses them as active orbitals. Atom indices are one-based integers in the range `[1, number of atoms]`. For an `.xmi` input file, this parameter uses the data in the `$actorb` block; see the [input file examples](#21-input-file-examples).

##### 2.3.1.4 aoi=(n1, n2, ...)
Specifies the Active Orbital Indices. The one-based indices of the NBOs used in the active space are given directly. For example, `aoi=(1,2,3,4)` selects NBOs 1 through 4 as active orbitals.

##### 2.3.1.5 threshold=n
Specifies the NBO occupation-number threshold used to select active orbitals automatically. The value must be greater than or equal to 1.

##### 2.3.1.6 rethre=n
Selects orbitals according to rectified occupation numbers. For an NBO bonding/antibonding pair, the occupation numbers are rectified so that their sum is 2.

##### 2.3.1.7 active_order=n
Controls how the active orbitals are reordered. The default is `rumer`; when [aoa](#2313-aoan1-n2-) is specified, the default is `aoa`. The available options are:

**aoa**: Follow the user-specified `aoa` sequence.

**rumer**: Follow the topological order of the selected active-space atoms while attempting to minimize crossings.

**seq**: Sort in descending numerical order.

**none**: Do not reorder the active orbitals.

##### 2.3.1.8 aoa_bond=(n1, n2, ...)
Specifies the atom sequence for bonding active orbitals. For example, `aoa_bond=(1,2,3,4)` indicates bonds between atoms 1 and 2 and between atoms 3 and 4; these two bonds are then selected for the active space. If an odd number of indices is supplied, the final atom is interpreted as a lone pair. Atom indices are one-based integers in the range `[1, number of atoms]`. This option cannot handle an intended active space containing more than one lone pair correctly, because two lone-pair atoms would be interpreted as a bond. Therefore, this option is not recommended in that case.

##### 2.3.1.9 bond_first
A sub-option of [aoa](#2313-aoan1-n2-). When enabled, bonding orbitals are searched before lone pairs. It can be enabled when the intended active space does not contain low-occupation lone pairs.

##### 2.3.1.10 nolp
Excludes lone pairs from active-space selection. It is supported by both [aoa](#2313-aoan1-n2-) selection and the parameter-free default selection. Unlike [bond_first](#2319-bond_first), which may still select a lone pair when no suitable bonding orbital is available, `nolp` always excludes lone pairs.

#### 2.3.2 NBO Calculation Parameters
##### 2.3.2.1 nbo=n
Specifies the method used to calculate the NBOs. The default is `hf`. Different methods may produce different active-space sizes and initial guesses. Methods other than `hf` and common DFT functionals such as B3LYP have not been validated and are not recommended.

##### 2.3.2.2 nbo_file=n
Reads an existing NBO calculation. Here, `n` is a file name including its extension, and the file must be in the same working directory as the input file. Molecular information is read from the `.fch` file, NBO output information from the `.out` file, NBO coefficients from the `.37` file, and PNBO coefficients from the `.36` file. `autoVB` does not run an NBO calculation when this option is used.

Note: `autoVB` currently ignores coordinates in the NBO output and uses the coordinates supplied in the `autoVB` input file. Make sure the coordinates used for the NBO calculation are identical to those in the `autoVB` input file.

#### 2.3.3 XMVB Calculation Parameters
##### 2.3.3.1 str=n/stru=n
Specifies the types of valence bond structures generated by XMVB. Available values include `"full"`, `"cov"`, `"ion(a,b,c)"`, and `"ion(a-b)"`. The default is `"full"`. See the [XMVB documentation](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#str-options) for details.

##### 2.3.3.2 int=n/inte=n
Specifies the integral method used by XMVB. Available values are `libcint`, `ri`, and `cosx`. The default is `libcint`. See the [XMVB documentation](https://xmvb.xmu.edu.cn/docs/xmvb/content.html) for details.

##### 2.3.3.3 iscf=n
Specifies the orbital-optimization method used by XMVB. Available values are `2`, `5`, and `6`. The default is `5`. See the [XMVB documentation](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#iscf-n) for details.

With `xmitype=2026`, `iscf=7/8/9` are also supported; the default remains `5`. Explicit `7/8/9` settings are retained through BLW, HAO, and BOVB stages without forcing an eigensolver option.

With `xmitype=open`, only integers `7`, `8`, and `9` are accepted, with a default of `8`. Explicitly supplying any other value raises `ValueError`.

##### 2.3.3.4 sort
Sorts the valence bond structures according to their structure coefficients.

##### 2.3.3.5 guess=n
Specifies the initial guess used by XMVB and how the active space is selected. Available values are `nbo`, `pnbo`, and `gvb`. The default is `nbo`.

**nbo**: Use NBOs both as the initial guess and as the basis for active-space selection.

**pnbo**: Use NBOs for active-space selection and PNBOs as the initial guess. PNBOs are nonorthogonal and strictly localized.

**gvb**: Use GVB orbitals both as the initial guess and as the basis for active-space selection.

##### 2.3.3.6 atom_slice
Truncates each molecular orbital to a single atom by setting basis-function coefficients on all other atoms to zero, thereby producing a localized initial guess. XMVB generally performs this truncation automatically, so this option is usually unnecessary.

##### 2.3.3.7 novb
Prepares the final VB input without running the final VB calculation. HAO preparation for `orb=oeo` and BLW initial-guess calculations for `guess=blw` still run and require XMVB. Without XMVB, use a regular initial guess with `orb=hao/mixed/oeo_direct`.

##### 2.3.3.8 nogvb
Skips the GVB calculation and reads existing MOKIT output.

##### 2.3.3.9 bovb_stream
Applies only to the BOVB method. When enabled, autoVB first runs a VBSCF calculation using the `xxx_vb` base name, then uses the resulting `.orb` initial guess to generate `xxx_bovb.xmi` and run BOVB. Currently, only the first-stage VBSCF output is parsed and written to `xxx_vb.json`; the BOVB `.xmo` file is retained but is not yet parsed or converted to JSON or SVG. This option is ignored when `novb` is also enabled.

##### 2.3.3.10 xmitype=n
A string selecting the XMI output type: `4` (default), `2026`, or `open`. `4` retains the existing format. `2026` embeds `&geo ... &end` inside `$ctrl`, writes the total charge as `charge=`, and maps `int=libcint` to `int=exact`. Explicit `exact`, `lr` and other integral values are retained. Other control and passthrough options are preserved without additional checks against the target program's supported features. `open` defaults to `iscf=8`, accepts only `iscf=7/8/9`, and writes exactly one `eigensolver=davidson` option in `$ctrl`, replacing any existing passthrough solver setting. This ISCF setting is retained for BLW initial guesses and both BOVB stages instead of being forced to `5` or `2`. `xmitype` is an autoVB option and is not emitted as an XMVB keyword.

```text
autovb{xmitype=open}
autovb{xmitype=open,iscf=9}
autovb{xmitype=2026}
```


`xmitype` also selects the executable: `4` locates `xmvb` on PATH and passes the processor count with `-n`; `open` uses the executable specified by `AUTOVB_XMVB_CPP_EXE`, or locates `xmvb-cpp.exe` on PATH if unset. CPP calls omit `-n` and set `OMP_NUM_THREADS` from autoVB’s `--nproc`. This applies to BLW, HAO, and final calculations. Execution mapping for `2026` is unchanged for now; its existing invocation remains without a new execution restriction.

The 2026 format uses `$VB` for all VB settings: the method, active-space and orbital definitions, integrals, guess, and optimizer settings. `$CTRL` contains only `BASIS/ECP/CHARGE/NMUL/MOLDEN` and embedded `&GEO/&BAS/&ECP`. Orbital supports, structures, and coefficients are nested `&ORB/&STR/&GUS` blocks inside `$VB`, each closed by `&END`. OEO omits `&ORB`. The obsolete `$VBSCF` and top-level `$ORB/$STR/$GUS` are no longer generated. Formats `4/open` and executable selection are unchanged.

##### 2.3.3.11 orb=n
Selects the orbital expansion mode. The default is `hao`. This option is independent of the initial-guess source `guess` and preserves the selected active space, orbital numbering, and VB structures.

| Value | Orbital domains | Calculation sequence |
| --- | --- | --- |
| `hao` | Preserve the existing localized HAO domains | Direct calculation; unchanged default |
| `mixed` | Expand inactive orbitals over all atoms; retain the active orbital domains | Direct calculation, without an additional HAO stage |
| `oeo` | Expand all orbitals over all atoms | HAO-VBSCF first, then OEO using the resulting `.orb` guess |
| `oeo_direct` | Expand all orbitals over all atoms | Force `atom_slice` for active initial guesses, without an additional HAO stage |

`mixed` writes `orbtyp=hao` and `frgtyp=atom`, expanding only inactive domains in `$orb`. Both OEO modes write `orbtyp=oeo` and omit `$orb`, since the program automatically uses the full basis. HAO precursor inputs retain `$orb`. Explicit `mixed` and OEO modes replace passthrough `orbtyp` and `frgtyp` options while retaining other controls. `orb` itself is not emitted as an XMVB keyword.

`orb=oeo_direct` forces `atom_slice=true`, overriding an explicit `atom_slice=false` regardless of option order. Both NBO and GVB paths zero active initial-guess coefficients outside the corresponding atom. This affects only the initial guess: OEO optimization still uses the full basis, and inactive initial guesses are unaffected by this option.

With `orb=oeo`, autoVB runs HAO-VBSCF using `xxx_vb_hao.xmi`, then reads `xxx_vb_hao.orb` to generate `xxx_vb.xmi`. A detected HAO convergence failure stops the sequence. With `bovb_stream`, the sequence is HAO-VBSCF → OEO-VBSCF → OEO-BOVB. With `guess=blw`, the existing BLW initial-guess calculation precedes these stages. The HAO stage retains the configured ISCF for `xmitype=open` and explicit `iscf=7/8/9` for `xmitype=2026`; otherwise it uses `iscf=5`.

`orb=oeo,novb` runs the HAO precursor, reads its converged `.orb`, and generates the final OEO input `xxx_vb.xmi`, then stops before the final OEO calculation. This combination still requires XMVB. The existing BLW initial-guess calculation behavior for `guess=blw` remains unchanged. OEO energies and orbital structure weights are parsed without assigning delocalized orbitals to individual atoms, so automatic atom-mapped drawing is skipped.

```text
autovb{orb=mixed}
autovb{orb=oeo,xmitype=2026}
autovb{orb=oeo_direct}
autovb{orb=oeo,guess=blw,bovb_stream}
```

The last example requires the BOVB method; `bovb_stream` applies only to BOVB.

#### 2.3.4 Plotting Parameters

##### 2.3.4.1 draw_xmo
`draw_xmo` is an alias for `xmo2svg`. It uses the same projection value, for example, `autovb{draw_xmo=optimized3d}` is equivalent to `autovb{xmo2svg=optimized3d}`. The generated molecular layout is provided for reference and may contain errors.

##### 2.3.4.2 xmo2svg
Parses the `.xmo` file after the XMVB calculation and generates a valence bond structure `.svg` image with the same base name as the `.xmo` file. The syntax is `autovb{xmo2svg=projection-method}`. The following options are supported:

**Not specified (default: `None`)**: Do not generate an `.svg` image.

**`xmo2svg=rdkit`**: Generate a standard two-dimensional layout with RDKit based on molecular connectivity. This option is suitable for ordinary single-fragment molecules and does not preserve features of the input three-dimensional geometry.

**`xmo2svg=pca`**: Project the input three-dimensional coordinates onto a two-dimensional plane using principal component analysis. This option attempts to preserve the overall orientation of the original geometry and is suitable when the drawing should reflect the input conformation.

**`xmo2svg=optimized3d`**: Search multiple viewing directions for a three-dimensional view with less atom overlap, bond compression, and bond crossing, then orthographically project the molecule onto a two-dimensional plane. This option is suitable for nonplanar molecules and generally produces a clearer result than direct PCA projection.

**`xmo2svg=contact`**: Arrange separate molecular fragments primarily according to interfragment atom pairs occurring in the valence bond structures. This option is suitable for reactant complexes, transition states, and other systems containing multiple molecular fragments. For a single-fragment molecule, it uses the standard RDKit two-dimensional layout.

##### 2.3.4.3 hide_svg_labels
Hide the atom numbers in an `xmo2svg` image and the bonded-atom labels that follow each structure weight. Use this parameter together with `xmo2svg`, for example:

```text
autovb{xmo2svg=rdkit,hide_svg_labels}
```

##### 2.3.4.4 svgweight
Selects the structure weights displayed in the `xmo2svg` image. Supported values are `cc`, `lowdin`, `inverse`, `renormalized`, and `both`; the default is `both`. With `both`, the CC and Lowdin weights are shown on separate lines, while structures are still selected and sorted by Lowdin weight. For example:

```text
autovb{xmo2svg=optimized3d,svgweight=both}
```

##### 2.3.4.5 svgbaseline
Selects the valence-bond structure used as the baseline structure for `xmo2svg`. The default is `0`, which keeps the current behavior of selecting the highest-weight structure. A positive integer `x` selects structure `x` as the baseline. For example:

```text
autovb{xmo2svg=optimized3d,svgbaseline=2}
```

##### 2.3.4.6 draw_rumer
Generates a molecular `.svg` image when the selected active-space atoms are ordered topologically according to the Rumer rule.

#### 2.3.5 Other Parameters

##### 2.3.5.1 debug
Enables debug mode and prints additional output.

## 3. Command-Line Tools

After installing `autoVB`, the following commands are available through the Python package script entry points. Run `<command> --help` to see the available options. Unless otherwise noted, run commands in the directory containing the input files.

### 3.1 `autovb`

`autovb` is the main entry point. It runs the complete autoVB workflow from an `.autovb`, Gaussian `.gjf`, or XMVB `.xmi` input, including NBO/GVB guess preparation, active-space selection, XMVB input generation, calculation, result parsing, and plotting.

```bash
autovb <input-file> [--mem MEM] [--nproc NPROC]
```

Arguments:

- `<input-file>`: Input file path.
- `--mem MEM`: Override the memory setting in the input file, for example `4GB`, `8G`, or `4000MB`.
- `--nproc NPROC`: Override the number of parallel processes in the input file.

The `--mem` and `--nproc` options override the memory and CPU settings in the input file. For example:

```bash
autovb C6H6.autovb --mem 8GB --nproc 8
```

#### 3.1.1 Job Submission

After configuring the environment variables, run `autoVB` from a terminal by supplying an input file:
```bash
autovb <input-file>
```
To override `%mem` and `%nprocshared` in the input file, specify the memory and number of CPU cores on the command line:
```bash
autovb <input-file> --mem 8GB --nproc 8
```
Do not run calculations on a login node. Put the command in a SLURM, PBS, or similar job script and submit it to the scheduler. The `examples` directory contains `example_slurm.sh`, which can be adjusted for the local software paths and submitted as follows:
```bash
sbatch example_slurm.sh <input-file>
```

### 3.2 `xyz2nbo`

`xyz2nbo` generates a Gaussian NBO `.gjf` input file from an `.xyz` geometry. It only writes the input file; it does not run Gaussian or NBO automatically.

```bash
xyz2nbo <xyz-file> <basis> [-c CHARGE] [-s SPIN | -m MULTIPLICITY]
```

Arguments:

- `<xyz-file>`: Input `.xyz` file.
- `<basis>`: Gaussian basis set, such as `6-31g*`.
- `-c`/`--charge`: Total molecular charge, default `0`.
- `-s`/`--spin`: Number of unpaired electrons, default `0`.
- `-m`/`--multiplicity`: Spin multiplicity, mutually exclusive with `--spin`, default `1`.

The output is a `.gjf` file with the same base name as the XYZ file.

For example:

```bash
xyz2nbo C6H6.xyz 6-31g*
xyz2nbo radical.xyz 6-31g* --charge 0 --multiplicity 2
```

### 3.3 `nbo2xmi`

`nbo2xmi` generates an XMVB `.xmi` input from an existing Gaussian `.fch` or `.chk` NBO result. It uses the NBO result to select the active space and generate the NBO orbital initial guess.

```bash
nbo2xmi <fch-or-chk> <basis> [options]
```

Arguments:

- `<fch-or-chk>`: An `.fch` or `.chk` file, or a basename that can be completed to one of these files.
- `<basis>`: Basis-set text written to the XMVB input file.
- `-t`/`--threshold`: Active-space selection threshold, default `1.96`.
- `-nae`/`--active_electron`: Explicit number of active electrons, default `0`.
- `-nao`/`--active_orbital`: Explicit number of active orbitals, default `0`.
- `-aoa`/`-aat`/`--active_orbital_atom`: Atom indices involved in the active orbitals; multiple integers can be supplied.

The output is an `.xmi` file with the same base name as the input.

For example:

```bash
nbo2xmi C6H6.fch 6-31g*
nbo2xmi C6H6.fch 6-31g* -nae 6 -nao 6
nbo2xmi C6H6.fch 6-31g* -aoa 1 3 5 7 9 11
```

### 3.4 `xmoview` (Unified Drawing Command)

`xmoview` reads existing XMVB `.xmo` files and exports 2D SVG, 3D PNG or standalone interactive HTML without running chemical calculations.

```bash
xmoview molecule.xmo                         # molecule.svg
xmoview molecule.xmo -f png                  # molecule.png
xmo2html molecule.xmo                        # molecule.html; equivalent to xmoview molecule.xmo -f html
xmoview molecule.xmo -o figures/result.svg   # custom path; infer format from extension
```

`draw_xmo` and `xmo2svg` are aliases for the same command. `xmo2png` uses the same command with PNG as its default format. `xmo2html` defaults to HTML, equivalent to `xmoview -f html`. All entry points accept the same options. An output extension selects the format; conflicting `-f` and `-o` values are rejected.

**Common options:**

| Option | Behavior and default |
| --- | --- |
| `-f, --format {svg,png,html}` | Output format; inferred from `-o` when omitted |
| `-o, --output PATH` | Custom output path; otherwise replace the input extension |
| `-m, --max-structures N/all` | Top 6 structures by default; `all` sorts and displays every structure |
| `--indices 12,35,80` | Original XMO structure indices in the supplied order; mutually exclusive with explicit `-m` |
| `-w, --weight {both,lowdin,cc,inverse,renormalized}` | Default `both`: rank by Lowdin and display both CC and Lowdin weights |
| `--baseline-index N` | Reference structure for charge changes; highest weight in the selected table by default, independent of displayed order |
| `-n, --structures-per-row N` | SVG/PNG grid columns, default 3; not applicable to HTML |
| `--panel-size N` | SVG/PNG panel side length, minimum 128; SVG retains native rectangular dimensions by default, PNG defaults to 640 pixels |
| `--show-hydrogens / --hide-hydrogens` | SVG hides ordinary H by default; PNG/HTML show all H by default. Explicit flags override these defaults; active H remains visible (SVG retains all H if active H requires the full atom mapping) |
| `--show-atom-labels` | Original geometry atom numbers, hidden by default |
| `--show-connection-labels` | Pair/radical atom numbers in legends, hidden by default |
| `--hide-lone-pairs` | Hide active lone-pair dots (shown by default); these do not represent all inactive lone pairs |
| `--hide-charges` | Hide charge changes relative to the reference (shown by default); not absolute formal or partial charges |
| `--circle-charges` | Draw an outline circle around each complete charge label, including `2−`; off by default, supported for SVG/PNG/HTML |
| `--transparent-background` | Transparent SVG/PNG background; not applicable to HTML |

Charge-change labels use the full minus sign `−`, are bold and approximately 50% larger than before. `--circle-charges` affects charge annotations only; `--hide-charges` suppresses both text and circles.

**SVG-only options:**

- `--connectivity {orb,rdkit}`: defaults to `$orb` atom labels; `rdkit` perceives bonds from geometry.
- `--charge N`: total charge for bond-order perception, default 0; independent of charge-label visibility.
- `--layout {rdkit,pca,optimized3d,contact}`: defaults to `rdkit`; alternatives use PCA, optimized 3D projection or fragment-contact layout. Currently `--connectivity rdkit` requires `--layout rdkit`; unsupported combinations are rejected.
- `--condense-hydrogens / --no-condense-hydrogens`: compact NH2 etc. labels, enabled by default. The old `--no-condensed-hydrogens` spelling is retained.
- `--write-individual`: also write each structure as an SVG; the old `--write-individual-svgs` spelling is retained.

**PNG/HTML-only options:**

- `--view {pca,optimized3d}`: initial camera selection, default `optimized3d`; original 3D coordinates are preserved.
- `--color-scheme {element,highlight}`: defaults to `element`, preserving the original element colors. `highlight` uses a light-gray framework (`#C8CDD3`) and bright-red active pair lines/arcs, lone-pair/radical dots and charge-change labels (`#FF3030`). Atom spheres retain element colors; geometry and line widths are unchanged. Supported for PNG/HTML through every command alias.

- `--azimuth`, `--elevation`: manual camera angles override automatic search; the other angle defaults to 35/55 degrees respectively.
- `--hide-legend`: hide the atom-color key (shown by default), while retaining structure weights. PNG appends one shared key below the grid; HTML shows it in the upper-right corner. Only visible elements are listed, with colors matching the atom spheres. Hidden H is omitted; retained active H is included. The key describes atoms only, without bond/electron/charge entries. SVG does not generate an atom-color legend.

```bash
xmo2png molecule.xmo --color-scheme highlight
xmo2html molecule.xmo --color-scheme highlight
```


The compatibility option `--projection` maps to `--layout` for SVG and `--view` for PNG/HTML. Conflicting values and explicitly inapplicable options are rejected, e.g. `--charge` with PNG or `-n` with HTML.

```bash
xmoview R24_vb.xmo --layout optimized3d
xmoview mens_vb.xmo --layout contact
xmoview molecule.xmo -f png --view optimized3d
xmoview molecule.xmo -f html --indices 12,35
```

CLI defaults are now shared: top 6 structures, both weights, 3 panels per row, and hidden atom/connection labels. SVG hides ordinary H by default; PNG/HTML show all H by default. The old SVG defaults (20 structures, Lowdin only and visible labels) must be requested explicitly. PNG filenames no longer receive an automatic `_3d` suffix. The `.autovb` workflow settings `xmo2svg`/`draw_xmo` are unchanged.

The parser detects input-echo outputs and xmvb2026 logs automatically. Echoes provide metadata directly. For xmvb2026, it first looks for a same-stem `.xmi/.inp` beside the log, then a unique local VB input containing `$ctrl`. No additional option is needed. Missing or ambiguous candidates raise an error; `--input-file` overrides automatic matching. Embedded `&geo ... &end` is supported, and the actual input path is recorded. All drawing aliases share this behavior.

```bash
xmoview xmvb-125835346.log
xmo2html xmvb-125835346.log
```

### 3.5 `fch2vb`

`fch2vb` converts a Gaussian `.fch` file to GAMESS `.inp` through MOKIT's `fch2inp`, reads the orbital information, and writes a minimal XMVB `.xmi` containing the molecular geometry and initial-guess orbitals. It does not select an active space; `nae` and `nao` are both written as `0`, with `orbtyp=oeo`.

`fch2xmi` is an alias for `fch2vb`.

Cartesian GAMESS D/F coefficients are reordered to the XMVB component convention. Shell positions come from the actual FCH `Shell types`, counting SP shells and Cartesian expansion of spherical D/F shells rather than reconstructing a named `--basis`. The NBO/PNBO workflow uses the Gaussian/NBO F permutation; GVB uses the GAMESS permutation.

```bash
fch2vb <fch-file> [-o OUTPUT] [--basis BASIS] [--norb N]
fch2xmi <fch-file> [-o OUTPUT] [--basis BASIS] [--norb N]
```

Arguments:

- `<fch-file>`: Gaussian formatted checkpoint file.
- `-o`/`--output`: Output `.xmi` path, defaulting to the `.fch` base name.
- `--basis`: Basis-set text written to XMVB `$ctrl`, default empty.
- `--norb`: Number of orbitals in the initial guess, defaulting to the number of occupied orbitals.

For example:

```bash
fch2vb C4H6.fch --basis cc-pVDZ --norb 15 -o C4H6_guess.xmi
```

### 3.6 `xmo2json`

`xmo2json` converts an XMVB `.xmo` output into a JSON summary containing molecular information, the `orb` section, energies, convergence status, valence-bond structures, and structure weights.

```bash
xmo2json <xmo-file> [-o OUTPUT] [--input-file INPUT]
```

Arguments:

- `<xmo-file>`: Input XMVB `.xmo` file.
- `-o`/`--output`: Output JSON path, defaulting to the `.xmo` base name with a `.json` extension.

For example:

```bash
xmo2json C6H6_vb.xmo
xmo2json C6H6_vb.xmo -o results/C6H6.json
xmo2json xmvb-125835346.log
```

xmvb2026 iteration tables accept `Delta_Energy` and separator lines. Convergence comes from the convergence summary; `Job finished at` is not required. With repeated calculation blocks, energy and weights come from the last block having a convergence/failure summary; trailing incomplete iterations do not replace it. A converged VBSCF block without an explicit energy summary uses its final printed iteration energy, marked `energy_source=last_converged_iteration` in JSON. A subsequent explicit failure does not become an earlier success. External input and output source paths are retained.

### 3.7 `xmo2xmi`

`xmo2xmi` reads an `.xmi` file and replaces its initial-guess orbitals with the same-directory `.orb` file, while keeping the other input sections unchanged.

```bash
xmo2xmi <xmi-file> [-o OUTPUT] [--method METHOD] [--iscf {2,5,6,7,8,9}]
```

Arguments:

- `<xmi-file>`: Input XMVB `.xmi` file; a same-name `.orb` file must also exist.
- `-o`/`--output`: Output `.xmi` path, defaulting to `<input-name>_new.xmi`.
- `--method METHOD`: Replace the method in `$VB` or legacy `$CTRL`, for example `vbpt2` or `bovb`; unchanged by default.
- `--iscf {2,5,6,7,8,9}`: Replace `iscf` in `$VB` or legacy `$CTRL`; unchanged by default.

For example:

```bash
xmo2xmi C6H6_vb.xmi
xmo2xmi C6H6_vb.xmi --method bovb --iscf 5 -o C6H6_bovb.xmi
```

### 3.8 `xmoview -f png/html` (PyVista 3D Rendering)

Install the optional renderer from the source directory with `pip install -e '.[visualization]'`. PyVista renders existing XMO structures as shaded ball-and-stick PNGs without running chemical calculations.

```bash
xmoview C6H5NH2_nbo_vb.xmo -f png -w both -m 3 -n 3
xmoview C6H5NH2_nbo_vb.xmo -f png --view optimized3d -w both -m 3 -n 3
xmoview C6H5NH2_nbo_vb.xmo -f png -m 1 --show-atom-labels --transparent-background -o aniline.png
# Without reinstalling the command entry point: python -m autoVB.cli.xmoview ...
```

- Output defaults to `<stem>.png`, with six highest-Löwdin-weight structures and three panels per row. `-w both` displays CC and Löwdin weights together.
- `--view {pca,optimized3d}` selects the camera mode. The default is `optimized3d`. Explicit `pca` uses the PCA-relative azimuth/elevation of 35°/55°. `optimized3d` searches directions using the SVG geometric score plus sphere/electron-marker occlusion penalties, with a preference for a moderately oblique view. All panels share one camera and the original 3D coordinates remain unchanged.
- `--panel-size` is the panel width/height in pixels (default 640). Explicit `--azimuth` or `--elevation` overrides automatic search; the other angle defaults to 35° or 55°, respectively.
- All hydrogens are shown by default; `--hide-hydrogens` hides ordinary H while retaining active H; `--show-atom-labels` retains original `$geo` numbering. `--show-connection-labels` displays pairing labels.
- `--baseline-index N` selects the reference structure for charge changes (the highest-weight structure by default); `--hide-charges` hides the labels independently of atom labels. Excess electrons are marked `−`, missing electrons `+`, with `2−`/`2+` for two-electron changes.
- Original 3D coordinates are retained. One-/two-center `$orb` labels supply the framework. Red sticks denote active VB pairs; self-pairs use two dots, radicals one dot, and nonlocal pairings dashed arcs. These are schematic marks, not orbital isosurfaces. Charge-change labels are shown by default using the same electron bookkeeping as SVG. They describe redistribution relative to the reference structure, not absolute formal charges or partial charges.
- Off-screen rendering still requires working OpenGL via desktop graphics, EGL or OSMesa. On a displayless node, software Mesa can be installed in an isolated Conda environment; configure its library paths in the rendering environment rather than Gaussian/autoVB calculation settings.

The aniline example uses an existing `C6H5NH2_nbo_vb.xmo` and selects structures 17, 20 and 18. N is blue, C dark gray and H light gray; the third structure contains a cross-ring pairing.

Export a standalone, rotatable HTML scene:

```bash
pip install -e '.[visualization-html]'
xmoview C6H5NH2_nbo_vb.xmo -f html --view optimized3d -w both -m 6 -o aniline.html
```

Open the HTML in a WebGL-capable browser to rotate, zoom and pan, without a Python service or external script downloads. Use the top `Rank 1`, `Rank 2`, etc. tabs to switch structures in a single view. Each structure retains its own camera state; `Reset view` restores the active structure’s initial camera. HTML always shows one structure at a time; explicit `-n` is rejected; grid layout applies only to SVG/PNG. A browser overlay retains ranks, weights, atom labels and charge notes; charge text follows its atom while facing the screen. `--hide-charges` and `--show-atom-labels` also apply. Transparent backgrounds are supported for SVG/PNG.

### 3.9 Command Selection

- Complete workflow from a molecular input: use `autovb`.
- Generate only a Gaussian NBO input: use `xyz2nbo`.
- Generate an XMVB `.xmi` from an NBO `.fch`/`.chk`: use `nbo2xmi`.
- Convert an `.fch` file to a minimal XMVB initial guess: use `fch2vb` or `fch2xmi`.
- Plot an `.xmo` output: use `xmoview`.
- Extract an `.xmo` result summary: use `xmo2json`.
- Replace an `.xmi` initial guess with an `.orb` file: use `xmo2xmi`.

## 4. Examples

### 4.1 Automatic Calculation of Benzene

This example demonstrates how `autoVB` performs the NBO calculation, automatically selects the active space, generates the XMVB input, runs VBSCF, and plots the major valence bond structures without requiring a manually specified active space. The input file is shown below:

```bash
# vbscf/6-31g*

autovb{str=cov}

0 1
 C           0.6995000584   1.2115696411   0.0000000000
 H           1.2460106991   2.1581538376   0.0000000000
 C          -0.6995000584   1.2115696411   0.0000000000
 H          -1.2460106991   2.1581538376   0.0000000000
 C          -1.3990001169   0.0000000000   0.0000000000
 H          -2.4920213982   0.0000000000   0.0000000000
 C          -0.6995000584  -1.2115696411   0.0000000000
 H          -1.2460106991  -2.1581538376   0.0000000000
 C           0.6995000584  -1.2115696411   0.0000000000
 H           1.2460106991  -2.1581538376   0.0000000000
 C           1.3990001169   0.0000000000   0.0000000000
 H           2.4920213982   0.0000000000   0.0000000000
```

This example performs a `VBSCF/6-31G*` calculation on neutral singlet benzene. Because `nae`, `nao`, `aoa`, and `aoi` are not specified, `autoVB` automatically selects the active space from the NBO analysis.

#### 4.1.1 Active-Space Selection

The complete workflow log is available in [`C6H6.out`](../autoVBtest/workshop/C6H6.out). The program first identifies 42 electrons, 21 occupied orbitals, and 81 virtual orbitals. It then selects three low-occupation `BD` orbitals and their corresponding `BD*` orbitals according to the default thresholds:

| NBO orbital | Atoms involved | `BD` occupation | `BD*` occupation |
| --- | --- | ---: | ---: |
| 4 | C1-C11 | 1.66476 | 0.33237 |
| 7 | C3-C5 | 1.66476 | 0.33237 |
| 12 | C7-C9 | 1.66476 | 0.33237 |

Each occupied `BD` orbital enters the active space together with its corresponding `BD*` orbital. The resulting active space therefore contains 6 active electrons in 6 active orbitals, i.e., `(nae, nao)=(6,6)`. Of the 21 occupied NBOs, 3 are active occupied orbitals and the remaining 18 are inactive. The program then orders the active atoms according to the Rumer rule:

```text
[1, 3, 5, 7, 9, 11]
```

These indices correspond to the six carbon atoms in the input file. The generated XMVB input writes `nae=6` and `nao=6` to the `$ctrl` section and writes the atom sequence above to the active-orbital part of `$orb`.

#### 4.1.2 XMVB Results

The XMVB calculation converges successfully. The key results are:

| Item | Result |
| --- | --- |
| Method | VBSCF |
| Basis set | 6-31G* |
| Active space | `(6,6)` |
| Convergence | Converged |
| Iterations | 51 |
| VBSCF energy | -230.56875969 a.u. |
| Number of valence bond structures | 5 |

The five most important structures by weight are:

| Structure | Bonded atom pairs (input atom indices) | CC weight | Lowdin weight |
| ---: | --- | ---: | ---: |
| 2 | 3-5, 7-9, 1-11 | 0.33116 | 0.24809 |
| 5 | 1-3, 5-7, 9-11 | 0.33116 | 0.24809 |
| 1 | 5-7, 3-9, 1-11 | 0.11256 | 0.16794 |
| 3 | 3-5, 1-7, 9-11 | 0.11256 | 0.16794 |
| 4 | 1-3, 7-9, 5-11 | 0.11256 | 0.16794 |

These five structures correspond to the two Kekule forms and three symmetry-equivalent Dewar forms of benzene; the two Kekule structures have the same maximum weight, consistent with the symmetry of the molecule.

#### 4.1.3 Valence Bond Structure Plot

Plotting uses both CC and Lowdin weights by default. Red lines represent active bonds in each valence bond structure.

<img src="examples/c6h6-str5_vb.svg" alt="C6H6 valence bond structures with 5 structures" width="900">

The figure shows five major covalent structures. Structures 2 and 5 are the two Kekule structures and have the highest weights, while structures 1, 3, and 4 are three Dewar-type structures with lower weights. This result shows that, in the full five-structure model, benzene resonance is dominated by the two Kekule structures but also contains a smaller Dewar contribution.

### 4.2 Specified-Structure Valence Bond Calculation

If you want to specify particular valence bond structures, you typically need to use the XMVB `.xmi` input format rather than the standard Gaussian format. This example shows how to specify the two Kekule structures in the input file.

The input file is:

```bash
$ctrl
autovb
vbscf
basis=6-31g*
$end

$str
1:18 19 20 21 22 23 24
1:18 19 24 20 21 22 23
$end

$geo
 C           0.6995000584   1.2115696411   0.0000000000
 H           1.2460106991   2.1581538376   0.0000000000
 C          -0.6995000584   1.2115696411   0.0000000000
 H          -1.2460106991   2.1581538376   0.0000000000
 C          -1.3990001169   0.0000000000   0.0000000000
 H          -2.4920213982   0.0000000000   0.0000000000
 C          -0.6995000584  -1.2115696411   0.0000000000
 H          -1.2460106991  -2.1581538376   0.0000000000
 C           0.6995000584  -1.2115696411   0.0000000000
 H           1.2460106991  -2.1581538376   0.0000000000
 C           1.3990001169   0.0000000000   0.0000000000
 H           2.4920213982   0.0000000000   0.0000000000
$end
```

This is an XMVB `.xmi`-format input file: the `$ctrl` block controls the method, basis set, and image output, the `$str` block gives the connection patterns for two valence bond structures, and the `$geo` block gives the molecular coordinates.

#### 4.2.1 Active-Space Selection

As in the automatic selection in [4.1.1](#411-active-space-selection), the program still selects three pairs of low-occupation `BD`/`BD*` orbitals in benzene, resulting in an active space of `(nae, nao)=(6,6)`.

#### 4.2.2 XMVB Results

The XMVB calculation converges successfully. The key results are:

| Item | Result |
| --- | --- |
| Method | VBSCF |
| Basis set | 6-31G* |
| Active space | `(6,6)` |
| Convergence | Converged |
| Iterations | 49 |
| VBSCF energy | -230.56408042 a.u. |
| Number of valence bond structures | 2 |

The two valence bond structures have almost identical weights and correspond to the two Kekule bonding patterns of benzene:

| Structure | Bonded atom pairs (input atom indices) | CC weight | Lowdin weight |
| ---: | --- | ---: | ---: |
| 1 | 1-3, 5-7, 9-11 | 0.49999 | 0.49999 |
| 2 | 1-11, 3-5, 7-9 | 0.50001 | 0.50001 |

This shows that, under the two-structure restriction, the two Kekule structures contribute almost equally to the valence bond wavefunction. Further comparing with the five-structure result in [4.1.1](#411-active-space-selection):

$$
\Delta E = E_{\text{4.2}} - E_{\text{4.1}} = (-230.56408042) - (-230.56875969) = 0.00467927\ \text{a.u.}
$$

where $E_{\text{4.1}}=-230.56875969$ a.u. is the final energy of the five-structure model (two Kekule structures plus three Dewar structures), and $E_{\text{4.2}}=-230.56408042$ a.u. is the final energy of the two-Kekule model. This difference is about $2.94$ kcal/mol, indicating that the three Dewar structures provide about $2.94$ kcal/mol of resonance stabilization.

#### 4.2.3 Valence Bond Structure Plot

This figure shows the two Kekule structures. Their weights are nearly identical.

<img src="examples/c6h6-str2_vb.svg" alt="Benzene XMVB input format example" width="900">

### 4.3 Specifying the Active Space for a Complex System

This example demonstrates how atom indices can be used to specify the active space when the default automatic selection does not accurately represent the target reaction region. The input file is shown below:

```bash
#p vbscf/6-31g(d)

autovb{str=cov,nolp,aoa=(5,4,2,1,6,7,8,9)}

0 1
C         -0.61461        1.64866       -0.14318
C          0.48763        0.94566       -0.65308
H          0.71579        0.95698       -1.71111
C          1.41105        0.27025        0.26981
O          1.10384        0.15207        1.45186
C         -2.15769        0.56469       -0.13681
C         -1.90990       -0.62090        0.58183
C         -0.95283       -1.51089        0.05185
O         -0.34442       -1.22918       -1.00876
C          2.69763       -0.28811       -0.29293
H         -2.89530        1.24987        0.27046
H         -0.66170       -2.39630        0.63398
H         -1.01367        2.43637       -0.77523
H         -2.26681       -0.75770        1.59602
H         -2.20092        0.45166       -1.21511
H         -0.55594        1.89304        0.91218
H          3.28877       -0.73227        0.50695
H          2.46925       -1.04416       -1.04890
H          3.27747        0.50325       -0.77898
```

This molecule is a Diels-Alder reaction transition state and is calculated at the `VBSCF/6-31G(d)` level. The control parameters have the following meanings:

- `aoa=(5,4,2,1,6,7,8,9)`: Specify the atoms involved in the active space and define their active-orbital ordering.
- `nolp`: Exclude lone pairs during the NBO search so that the oxygen lone pairs are not included in the target active space.
- `str=cov`: Generate only covalent valence bond structures without expanding the ionic structures.

#### 4.3.1 Active-Space Selection

The NBO calculation produces 68 electrons, 34 occupied orbitals, and 121 virtual orbitals. According to the user-specified `aoa` sequence and the `nolp` rule, the program selects 4 occupied active orbitals and adds the corresponding unoccupied orbital for each one. The resulting active space is `(nae, nao)=(8,8)`:

| Item | Result |
| --- | --- |
| Active electrons | 8 |
| Active orbitals | 8 |
| Active occupied orbitals | 4 |
| Inactive occupied orbitals | 30 |
| Active atom order | 5, 4, 2, 1, 6, 7, 8, 9 |

#### 4.3.2 XMVB Results

The XMVB calculation converges successfully. The key results are:

| Item | Result |
| --- | --- |
| Method | VBSCF |
| Basis set | 6-31G(d) |
| Active space | `(8,8)` |
| Structure type | Covalent structures (`str=cov`) |
| Convergence | Converged |
| Iterations | 97 |
| VBSCF energy | -420.26804610 a.u. |
| Number of valence bond structures | 14 |

The five structures with the largest Lowdin weights are:

| Structure | Bonded atom pairs | Lowdin weight | CC weight |
| ---: | --- | ---: | ---: |
| 12 | 5-4, 1-6, 2-7, 8-9 | 0.27096 | 0.34829 |
| 11 | 5-4, 1-6, 7-8, 2-9 | 0.17858 | 0.23426 |
| 14 | 5-4, 2-1, 6-7, 8-9 | 0.12956 | 0.18634 |
| 7 | 4-2, 1-6, 5-7, 8-9 | 0.07724 | 0.07770 |
| 13 | 5-4, 2-1, 7-8, 6-9 | 0.07235 | 0.04798 |

Structure 12 has the largest weight and is the dominant covalent structure in this calculation. Structures 11 and 14 also make substantial contributions.

#### 4.3.3 Valence Bond Structure Plot

After the calculation, the image is generated by ordering all 14 covalent structures with Lowdin weights and searching for a clear 2D projection from the input 3D coordinates. Red lines represent active-space electron pairing, black lines represent the underlying molecular connectivity, and each structure is labeled with its index, weight, and bonded atom pairs.

<img src="examples/R24_vb.svg" alt="R24 valence bond structures" width="900">

Structure 12 in the upper-left corner has the largest weight, with active electron pairing 5-4, 1-6, 2-7, and 8-9. The remaining structures show alternative electron-pairing patterns among the same active atoms, providing a direct view of the relative contribution of each covalent structure to the total wavefunction.

### 3.8 `xmi2xmi`

Automatically detects and converts between XMVB 4 and 2026 input syntax without running calculations. An external `$geo ... $end` block identifies format 4; `&geo ... &end` inside `$ctrl` identifies format 2026.

```bash
xmi2xmi molecule.xmi
xmi2xmi molecule_2026.xmi -o molecule_4.inp
xmi2xmi molecule.xmi --iscf 8
```

The default output is `<stem>_2026.xmi` or `<stem>_4.xmi`. Inputs may also use `.inp`; `-o/--output` sets the destination. Conversion splits or merges `$CTRL/$VB`, moving every VB keyword and nesting or extracting the orbital, structure, and guess blocks. When converting to 2026, it supplies `GUESS=READ/MO` according to the `$GUS` form without rewriting coefficients. Conversion moves the geometry block and maps `ncharge` ↔ `charge` and `int=libcint` ↔ `int=exact`. Other integral values, ISCF, orbital coefficients, structure definitions, extra blocks, and comments are preserved without rebuilding the input. Missing, duplicate, or conflicting geometry blocks raise an error. Input and output must be different files. Conversion does not validate other keywords against the target program.

`--iscf {2,5,6,7,8,9}` sets ISCF in the target driver section during conversion, replacing existing values or adding it when absent. If omitted, the original value is retained. ISCF text in comments is unchanged.

2026 output omits legacy `IPRINT/OUTPUT/EIGENSOLVER` settings. Custom `&BAS/&ECP` text is preserved; `ORBTYPE/FRGTYPE/WFTYPE` aliases are accepted when reading. Historical layouts remain readable, but newly generated 2026 files use only the current `$VB` layout.

## Python active-space selection

Call `select_active_space(data)` with NBO types, occupations and atom connections. No geometry, coefficient matrix, Gaussian files or external programs are required.

- `spin` is 2S and defaults to zero. For open shells supply alpha occupations. The selector subtracts spin once from the formal electron count. Beta records do not affect selection.
- Selection precedence is `aoa`, legacy `aoa_bond`, `aoi`, fixed `nae` and `nao`, `threshold`, `rethre`, then automatic rules. With explicit atoms or orbitals, the requested size checks the result.
- NBO indices, atom connections and returned AOI are one-based. NBO indices may be nonconsecutive. Distinguish multiple bonds on the same atom pair with `orbital_number` and give paired BD and BD* records the same number.
- `active_atoms` retains repeated centers. The expanded orbital count `nao` may exceed `len(aoi)`. The `method` field identifies the selection mode. The legacy `XMVBNBO.get_aoi()` still returns zero-based matrix indices.
- Fixed-size and AOA selection infer occupied orbitals from BD, LP and CR unless you supply `occupied_indices`. The raw threshold scans all orbitals including antibonds. Supply the full orbital table for automatic selection.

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
