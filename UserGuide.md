# autoVB 使用文档

---
## 1. 简介
`autoVB`（当前版本 v0.1.5）是一款能够从分子结构出发、全自动完成XMVB计算的智能化工具。其工作流程涵盖：自动调用Gaussian程序执行NBO计算、智能选取活性空间、提供可靠的初始猜测，随后自动生成XMVB输入文件并执行计算，最终输出可视化结果分析。整个过程无需人工干预，显著降低了价键理论计算的门槛。
如果你对价键理论还不了解，可以查看[ XMVB 中文教程 ](https://xmvb.xmu.edu.cn/xmvb-course-cn/)。

### 1.1 环境变量配置
在源码目录执行 `pip install .` 会安装 NumPy 和 RDKit，默认支持 SVG 绘图和 Rumer 排序。Gaussian 格式的 `.autovb` 和 `.gjf` 输入需要 Pyssian。Gaussian/FCH 工作流使用 `pip install '.[gaussian]'`，GVB 工作流使用 `pip install '.[gvb]'`。两组可选依赖都包含 Pyssian 和 PySCF。MOKIT 需另行安装，可执行 `conda install -c mokit -c conda-forge mokit`。指定 `nbo_file` 会跳过 Gaussian 计算，读取对应的 FCH 仍需 MOKIT 和 PySCF。

Python 接口 `XMVBNBO(filename, mol, input_data)` 接受 `autoVB.MolecularData` 或原有的 PySCF Mole。直接传入分子数据时，分析同名前缀的 Gaussian NBO `.out` 和 `.37` 无需 MOKIT 或 PySCF。仅 `guess=pnbo` 还需要 `.36`。坐标单位为埃，`mol.spin` 是 2S，`input_data.spin` 是多重度 2S+1。基组名称由 `input_data.basis` 提供，AO 标签和每个原子的 AO 区间必须与轨道矩阵对应。

在运行 `autoVB` 之前，请确保下列可执行文件能被找到：Gaussian 可执行文件、`formchk` 与 `xmvb`。如果使用 `guess=gvb`，还需要能找到 MOKIT 的 `automr` 与 GAMESS 的 `rungms`。常见的配置方法如下：
```bash
# 指定 Gaussian 可执行程序的完整路径（可为可执行文件或其所在目录）
export GAUSS_EXE=/share/apps/gaussian/g16/g16
# 将 XMVB 和 formchk 所在目录加入 PATH（示例路径，请根据实际安装位置修改）
export PATH=/share/apps/xmvb/latest/bin:$PATH
export PATH=/share/apps/gaussian/16/formchk:$PATH
# guess=gvb 时需要 MOKIT automr 与 GAMESS rungms
export PATH=/share/apps/mokit/bin:$PATH
export GMS=/share/apps/gamess/rungms
```

将配置写入 `~/.bashrc` 或 `~/.profile`（或 `~/.zshrc`）以保持长期可用：
```bash
echo 'export GAUSS_EXE=/share/apps/gaussian/g16/g16' >> ~/.bashrc
echo 'export PATH=/share/apps/xmvb/latest/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

提示：`autoVB` 中的 `find_executable_in_env` 与 `find_tool` 会优先查找环境变量或 PATH 中的可执行文件。若已设置 `GAUSS_EXE`，请确保其指向正确的可执行路径；否则请将 `g16`/`formchk`/`xmvb` 添加到 `PATH`。

## 2 输入文件
### 2.1 输入文件示例
输入文件格式包括两种类型，默认类型与 Gaussian `.gjf` 格式高度相似：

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
C   -0.462840870   4.437656730  -0.000000010
H   -0.952055180   5.409407090  -0.000000040
H    0.622929910   4.439514340  -0.000000010
```

另一种输入文件格式与 XMVB `.xmi` 文件格式类似，你可以将输入文件后缀名改为 `.xmi` 以使用该类型，如果后缀名不正确，`autoVB` 也将会自动检查你是否使用了该格式。具体格式参见 [XMVB 文档](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#input)：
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
C   -0.462840870   4.437656730  -0.000000010
H   -0.952055180   5.409407090  -0.000000040
H    0.622929910   4.439514340  -0.000000010
$end
```

### 2.2 控制命令行 (`#` 所在行)
命令行的格式需要是 `# 方法(nae,nao)/基组` 或 `# 方法/基组`，如果采用 `.xmi` 格式则是在 `$ctrl` 块内填写参数。

#### 2.2.1 方法
目前支持的计算方法包括 `vbscf`，`vbpt2`，`lam-dfvb`，`blw`, `tbvbscf`。`blw`方法没有活性空间选择相关选项。

#### 2.2.2 显式指定活性空间
你可以直接在方法名后面使用括号显式地声明活性电子数和活性轨道数。例如：`vbscf(4,4)`。如果不指定，`autoVB`会自动确定活性空间。这会覆盖下方在 `autovb{}` 中的设置！

#### 2.2.3 基组
计算使用的基组，支持任何在 Gaussian 和 XMVB 中都支持的基组。

#### 2.2.4 结构优化
opt参数，暂未实现

### 2.3 标题行控制参数
在输入文件部分的标题行位置，你可以写入类似 `autovb{...}` 的语法来精准控制价键计算。注意，如果已在 `#` 命令行设置了 `nae` / `nao` 的值，此处的设置会被覆盖。

#### 2.3.1 活性空间选择相关参数

自动选择活性空间时，`autoVB` 会先读取 Gaussian NBO 结果中的轨道类型、占据数和原子连接关系，然后按以下优先级确定活性轨道：

1. 如果给出 `aoa`，按指定原子搜索相关 NBO 轨道；如果给出 `aoa_bond`，按指定原子对搜索相关成键轨道。
2. 如果给出 `aoi`，直接使用指定的 NBO 轨道编号。
3. 如果只给出 `nae` / `nao`，程序会在占据轨道中按 NBO 占据数从低到高挑选 NBO 轨道。
4. 如果给出 `threshold`，程序会先选择占据数满足 `1 < occ <= threshold` 的对应轨道。
5. 如果以上参数都未给出，则使用默认规则：选择低占据的 `BD` 轨道、满足 `BD` 低占据且对应 `BD*` 有一定占据的成键/反键对，以及低占据的 `LP` 轨道。默认阈值为 `BD < 1.96`、`BD < 1.99 且 BD* > 0.06`、`LP < 1.96`；若设置了 `nolp`，则跳过 `LP` 轨道。

默认规则会根据选出的电子数和轨道数自动收紧阈值，尽量避免生成过大的活性空间；如果仍然过大，程序会给出警告，建议手动指定 `aoa`、`aoi` 或 `nae` / `nao`。

##### 2.3.1.1 nae=n
显式指定活性电子数。如果不指定，`autoVB` 会自动根据 NBO 占据数选定活性空间。

##### 2.3.1.2 nao=n
显式指定活性轨道数。如果不指定，`autoVB` 会自动根据 NBO 占据数选定活性空间。

##### 2.3.1.3 aoa/aat=(n1, n2, ...)
活性轨道原子序列（Active Orbital Atom），别名为 `aat`。指定活性空间所在涉及的原子的索引。比如 `aoa=(1,2,3,4)` 或 `aat=(1,2,3,4)` 会自动搜索1-4号原子的 NBO 轨道作为活性轨道。原子编号从 1 开始，范围在 `[1, 分子总原子数]` 的整数之间。对于 `.xmi` 格式的输入文件，该参数将使用 `$actorb` 部分的数据，格式见 [输入文件示例](#21-输入文件示例)。

##### 2.3.1.4 aoi=(n1, n2, ...)
活性轨道的索引编号（Active Orbital Indices）。直接指定活性空间所使用的 NBO 轨道索引（从1开始）。比如 `aoi=(1,2,3,4)` 会将 1-4号 NBO 轨道作为活性轨道。

##### 2.3.1.5 threshold=n
根据 NBO 占据数挑选活性轨道的阈值。程序基于 NBO 占据数自动挑选活性空间。必须大于等于 1。

##### 2.3.1.6 rethre=n
按照修正占据数进行筛选，修正占据数是 NBO 的成键-反键对占据数修正为加和为2的占据数。

##### 2.3.1.7 active_order=n
决定如何重新排列活性轨道的顺序，默认值是 `rumer`，如果设置了 [aoa](#2313-aoan1-n2-) 参数，则默认值是 `aoa`。它有如下选项：
**aoa**：按照用户给定的aoa顺序排序。
**rumer**：按照选择的活性空间原子在分子中的拓扑顺序排序，会尽量避免交叉。
**seq**：按照数字从大到小排序。
**none**：不进行排序。

##### 2.3.1.8 aoa_bond=(n1, n2, ...)
成键活性轨道原子序列。指定活性空间所在涉及的原子的索引。比如 `aoa_bond=(1,2, 3,4)` 表示原子1和2成键，3和4成键，将会选取1与2的键和3与4的键为活性空间。如果输入奇数个索引，则最后一个原子索引将会被识别为孤对电子。原子编号从 1 开始，范围在 `[1, 分子总原子数]` 的整数之间。注意如果期望的活性空间中有超过1对孤对电子，它将无法正常工作（因它会认为两个原子成键），因此不推荐使用该选项。

##### 2.3.1.9 bond_first
[aoa](#2313-aoan1-n2-) 参数的子选项，开启该选项后会优先搜索成键轨道而非孤对电子。如果你期望的活性空间内没有占据数较低的孤对电子时可开启它。

##### 2.3.1.10 nolp
不选择孤对电子，支持 [aoa](#2313-aoan1-n2-) 参数和无参数的默认方式挑选轨道。它和 [bond_first](#2318-bond_first) 参数的区别是 `nolp` 会强制忽略孤对电子，而 [bond_first](#2318-bond_first) 在没有可用的成键轨道时依然会选择孤对电子。

#### 2.3.2 NBO 计算相关参数
##### 2.3.2.1 nbo=n
使用的 NBO 轨道计算方法，默认为 `hf`，使用不同的方法可能会获得不同的活性空间大小和初猜。因未经验证，不建议修改为 `hf` 和常见 DFT 泛函（如 B3LYP）以外的方法。

##### 2.3.2.2 nbo_file=n
读取已经计算完成的 NBO 文件，n 为带后缀的文件名，需要该文件和输入文件在同一工作目录下。这会从 `.fch` 文件中读取分子信息，从 `.out` 文件中 读取 NBO 输出信息，从 `.37` 文件中 读取 NBO 轨道，从 `.36` 文件中 读取 PNBO 轨道。此时 `autoVB` 将不进行 NBO 计算。
注意：`autoVB` 暂时会忽略 NBO 输出文件中的坐标，而是使用 `autoVB` 输入文件中给出的坐标，所以请确保 NBO 计算使用的坐标与 `autoVB` 输入文件中给出的坐标一致。

#### 2.3.3 XMVB 计算相关参数
##### 2.3.3.1 str=n/stru=n
配置 XMVB 将要在计算中生成的价键结构类型，可选值包括 `"full"`, `"cov"`, `"ion(a,b,c)"`, `"ion(a-b)"`。默认值为 `"full"`，具体含义参见 [XMVB 文档](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#str-options)。

##### 2.3.3.2 int=n/inte=n
配置 XMVB 计算积分的方式。可选值包括 `libcint`, `ri`, `cosx`。默认值为 `libcint`，具体含义参见 [XMVB 文档](https://xmvb.xmu.edu.cn/docs/xmvb/content.html)。

##### 2.3.3.3 iscf=n
配置 XMVB 轨道优化的方式。可选值包括 `2`, `5`, `6`。默认值为 `5`，具体含义参见 [XMVB 文档](https://xmvb.xmu.edu.cn/docs/xmvb/content.html#iscf-n)。

当 `xmitype=2026` 时，也支持 `iscf=7/8/9`，默认仍为 `5`；显式设置的 `7/8/9` 会在 BLW、HAO 前置计算及 BOVB 各阶段保留，不强制添加求解器选项。

当 `xmitype=open` 时，只接受整数 `7`、`8`、`9`，默认值为 `8`；显式提供其他值会抛出 `ValueError`。

##### 2.3.3.4 sort
是否按照结构系数排序价键结构。

##### 2.3.3.5 guess=n
生成的 XMVB 使用的初猜以及如何挑选活性空间的设置，可选项包括 `nbo`，`pnbo`，`gvb`。默认值为 `nbo`。
**nbo**：使用 NBO 轨道作为初猜和挑选活性空间的依据。
**pnbo**：使用 NBO 轨道作为挑选活性空间的依据，使用 PNBO 轨道作为初猜。PNBO 轨道是非正交且严格定域的。
**gvb**：使用 GVB 轨道作为初猜和挑选活性空间的依据。

##### 2.3.3.6 atom_slice
对分子轨道作单原子截断（将指定原子外的基函数清零），以生成定域的初猜。一般来说，XMVB 会自动进行截断，所以不需要使用此功能。

##### 2.3.3.7 novb
只准备最终 VB 输入文件，不运行最终 VB 计算。`orb=oeo` 仍运行 HAO 前置计算，`guess=blw` 仍运行 BLW 初猜计算，因此这些组合需要 XMVB。若无 XMVB，可使用普通初猜配合 `orb=hao/mixed/oeo_direct`。

##### 2.3.3.8 nogvb
不进行 GVB 计算，读取 MOKIT 的计算输出。

##### 2.3.3.9 bovb_stream
仅在使用 BOVB 方法时生效。开启后先以 `xxx_vb` 为文件名进行 VBSCF 计算，再使用 VBSCF 生成的 `.orb` 轨道初猜生成 `xxx_bovb.xmi` 并进行 BOVB 计算。当前仅解析第一阶段 VBSCF 并输出 `xxx_vb.json`；BOVB 的 `.xmo` 文件会正常保留，但暂不解析或生成 JSON 和 SVG。当同时设置 `novb` 时，该参数会被忽略。

##### 2.3.3.10 xmitype=n
字符串参数，选择输出的 XMI 类型，可选 `4`、`2026`、`open`，默认为 `4`。`4` 保持现有格式；`2026` 将坐标作为 `&geo ... &end` 内嵌在 `$ctrl` 中，总电荷使用 `charge=`，并将 `int=libcint` 输出为 `int=exact`。显式指定的 `exact`、`lr` 或其他积分值照常保留；其他控制项及透传选项不筛除，不额外检查目标程序的支持范围。`open` 默认使用 `iscf=8`，仅允许 `iscf=7/8/9`，并在 `$ctrl` 中自动写入唯一的 `eigensolver=davidson`。已有透传的求解器设置会被替换。此模式的 `iscf` 设置也用于 BLW 初猜和 BOVB 两阶段计算，不再由流程强制改为 `5` 或 `2`。

```text
autovb{xmitype=open}
autovb{xmitype=open,iscf=9}
autovb{xmitype=2026}
```


执行程序也由 `xmitype` 选择：`4` 通过 PATH 查找 `xmvb`，并使用 `-n` 指定核数；`open` 优先使用环境变量 `AUTOVB_XMVB_CPP_EXE` 指定的可执行文件，否则在 PATH 中查找 `xmvb-cpp.exe`。CPP 调用不传 `-n`，而以 autoVB 的 `--nproc` 设置 `OMP_NUM_THREADS`。此选择适用于 BLW、HAO 和最终计算。`2026` 的执行程序映射暂不调整，沿用现有调用行为，不新增拒绝执行检查。

2026 输入使用新版 `$VB` 结构：`$CTRL` 仅保留 `BASIS/ECP/CHARGE/NMUL/MOLDEN` 及内嵌 `&GEO/&BAS/&ECP`；方法、活性空间、结构类别、轨道类型及 `INT/ISCF/GUESS/ITMAX` 等全部写入 `$VB`。轨道、显式结构和初猜分别写为该块内的 `&ORB/&STR/&GUS`，以 `&END` 结束。OEO 不输出 `&ORB`。不再生成旧 `$VBSCF` 或顶层 `$ORB/$STR/$GUS`。`4/open` 的格式和执行程序选择保持不变。

```text
$CTRL
BASIS=cc-pvdz CHARGE=0 NMUL=1
&GEO
H 0 0 0
H 0 0 0.74
&END
$END
$VB
VBSCF NAO=2 NAE=2 STR=FULL ORBTYP=OEO FRGTYP=ATOM
INT=EXACT ISCF=8 GUESS=READ ITMAX=2000
&GUS
...
&END
$END
```

##### 2.3.3.11 orb=n
选择轨道展开方式，字符串参数，默认为 `hao`。它与初猜来源 `guess` 分开设置，不改变已选择的活性空间、轨道编号或价键结构。

| 值 | 轨道展开方式 | 计算流程 |
| --- | --- | --- |
| `hao` | 保留当前 HAO 定域范围 | 直接计算，默认行为不变 |
| `mixed` | 非活性轨道在全体系展开，活性轨道保留原来的原子范围 | 直接计算，不增加 HAO 预计算 |
| `oeo` | 所有轨道在全体系展开 | 先运行 HAO-VBSCF，再以其 `.orb` 作为初猜计算 OEO |
| `oeo_direct` | 所有轨道在全体系展开 | 强制启用 `atom_slice` 生成活性初猜，不增加 HAO 预计算 |

`mixed` 写出 `orbtyp=hao`、`frgtyp=atom`，通过 `$orb` 扩展非活性轨道的原子范围；两个 OEO 模式写出 `orbtyp=oeo`，由程序自动使用全部基函数，不输出冗余的 `$orb` 块；HAO 前置输入仍保留 `$orb`。显式选择 `mixed` 或 OEO 时，会替换透传的 `orbtyp`、`frgtyp`，其他控制选项照常保留。`orb` 本身不作为 XMVB 关键字写出。

`orb=oeo_direct` 会强制启用 `atom_slice`，即使显式设置 `atom_slice=false` 也会改为 `true`，与参数顺序无关。NBO 和 GVB 路径均将活性初猜在对应原子以外的基函数系数清零；此截断只影响初猜，OEO 优化仍使用全部基函数，非活性初猜不受该参数影响。

`orb=oeo` 使用 `xxx_vb_hao.xmi` 进行 HAO-VBSCF，随后读取 `xxx_vb_hao.orb` 并生成 `xxx_vb.xmi`。若检测到 HAO 未收敛则停止。与 `bovb_stream` 组合时，顺序为 HAO-VBSCF → OEO-VBSCF → OEO-BOVB；与 `guess=blw` 组合时，BLW 初猜计算位于这些阶段之前。`xmitype=open` 的 `iscf` 设置，以及 `xmitype=2026` 显式设置的 `iscf=7/8/9` 在 HAO 阶段继续保留；其余情况的 HAO 预计算使用 `iscf=5`。

`orb=oeo,novb` 会运行 HAO 前置计算，读取收敛的 `.orb`，生成最终 OEO 输入 `xxx_vb.xmi` 后停止，不执行最终 OEO 计算；此组合仍需要 XMVB。`guess=blw` 原有的 BLW 初猜计算行为不受此设置改变。OEO 结果可解析能量和轨道结构权重，但不提供轨道到单个原子的映射，因此自动原子连线绘图会跳过。

```text
autovb{orb=mixed}
autovb{orb=oeo,xmitype=2026}
autovb{orb=oeo_direct}
autovb{orb=oeo,guess=blw,bovb_stream}
```

最后一个例子需配合 BOVB 方法；`bovb_stream` 仅对 BOVB 生效。

#### 2.3.4 绘图相关

##### 2.3.4.1 draw_xmo
`draw_xmo` 是 `xmo2svg` 的别名。必须指定与 `xmo2svg` 相同的投影值，例如 `autovb{draw_xmo=optimized3d}` 等价于 `autovb{xmo2svg=optimized3d}`。画出的分子构型仅供参考，可能存在错误。

##### 2.3.4.2 xmo2svg
在 XMVB 计算结束后解析 `.xmo` 文件，并生成与 `.xmo` 文件同名的价键结构 `.svg` 图像。使用格式为 `autovb{xmo2svg=投影方式}`。`xmo2svg` 是统一的绘图参数，支持以下选项：

**不设置（默认值为 `None`）**：不生成 `.svg` 图像。

**`xmo2svg=rdkit`**：使用 RDKit 根据分子键连关系生成标准二维构型。适合普通单片段分子，不保留输入文件中的三维构型特征。

**`xmo2svg=pca`**：使用主成分分析将输入分子的三维坐标投影到二维平面。它会尽量保留原始三维构型的整体方向，适合希望图像反映输入构型的体系。

**`xmo2svg=optimized3d`**：从多个观察方向中搜索原子重叠、键压缩和键交叉较少的三维投影视角，再将分子正交投影到二维平面。适合非平面分子，通常比直接 PCA 投影更清晰。

**`xmo2svg=contact`**：优先根据价键结构中的跨片段原子对排列不同分子片段，适合反应物复合物、过渡态等包含多个分子片段的体系。对于只有一个片段的分子，会使用 RDKit 的标准二维构型。

##### 2.3.4.3 hide_svg_labels
隐藏 `xmo2svg` 图中的原子编号，以及每个结构权重后面的成键原子对标记。该参数需要与 `xmo2svg` 一起使用，例如：

```text
autovb{xmo2svg=rdkit,hide_svg_labels}
```

##### 2.3.4.4 svgweight
选择 `xmo2svg` 图中显示和排序的结构权重，可设为 `cc`、`lowdin`、`inverse`、`renormalized` 或 `both`，默认值为 `both`。当设置为 `both` 时，CC 权重和 Lowdin 权重分两行显示，结构仍按 Lowdin 权重选择和排序。例如：

```text
autovb{xmo2svg=optimized3d,svgweight=both}
```

##### 2.3.4.5 svgbaseline
指定 `xmo2svg` 使用哪一个价键结构作为基准结构。默认值为 `0`，表示继续使用权重最高的结构；设置为正整数 `x` 时，使用第 `x` 个结构作为基准。例如：

```text
autovb{xmo2svg=optimized3d,svgbaseline=2}
```

##### 2.3.4.6 draw_rumer
使用 Rumer 规则选择的活性空间原子在分子中的拓扑顺序排序时，生成分子 `.svg` 图像文件。

#### 2.3.5 其他参数

##### 2.3.5.1 debug
调试模式，会打印更多输出。

## 3 命令行工具

安装 `autoVB` 后，以下命令行工具会通过 Python 包的脚本入口提供。可以在终端中使用 `<命令> --help` 查看对应的帮助信息。除特别说明外，命令都应在包含输入文件的工作目录中运行。

### 3.1 `autovb`

`autovb` 是主程序入口，用于从 `.autovb`、Gaussian `.gjf` 或 XMVB `.xmi` 输入文件开始完整的 autoVB 工作流。它可以执行 NBO/GVB 初猜准备、活性空间选择、XMVB 输入文件生成、XMVB 计算、结果解析和绘图等步骤。

```bash
autovb <input-file> [--mem MEM] [--nproc NPROC]
```

参数：

- `<input-file>`：输入文件路径。
- `--mem MEM`：覆盖输入文件中的内存设置，例如 `4GB`、`8G` 或 `4000MB`。
- `--nproc NPROC`：覆盖输入文件中的并行进程数。

例如：

```bash
autovb C6H6.autovb --mem 8GB --nproc 8
```

#### 3.1.1 作业提交

配置好环境变量后，可以直接在终端中运行：

```bash
autovb <input-file>
```

也可以通过 `--mem` 和 `--nproc` 覆盖输入文件中的 `%mem` 与 `%nprocshared`：

```bash
autovb <input-file> --mem 8GB --nproc 8
```

正式计算时不要在登录节点运行，建议将命令写入 SLURM/PBS 等作业脚本中提交。`examples` 目录下包含 `example_slurm.sh`，可根据本地软件路径调整后使用：

```bash
sbatch example_slurm.sh <input-file>
```

### 3.2 `xyz2nbo`

`xyz2nbo` 根据 XYZ 坐标文件生成 Gaussian NBO 输入文件。它只负责生成 `.gjf`，不会自动运行 Gaussian 或 NBO；生成后应检查电荷、自旋和计算设置。

```bash
xyz2nbo <xyz-file> <basis> [-c CHARGE] [-s SPIN | -m MULTIPLICITY]
```

参数：

- `<xyz-file>`：输入的 `.xyz` 文件。
- `<basis>`：Gaussian 使用的基组，例如 `6-31g*`。
- `-c`、`--charge`：体系总电荷，默认值为 `0`。
- `-s`、`--spin`：自旋数，即未成对电子数，默认值为 `0`。
- `-m`、`--multiplicity`：自旋多重度，与 `--spin` 二选一，默认值为 `1`。

输出文件名为与 XYZ 同名的 `.gjf` 文件。例如：

```bash
xyz2nbo C6H6.xyz 6-31g*
xyz2nbo radical.xyz 6-31g* --charge 0 --multiplicity 2
```

### 3.3 `nbo2xmi`

`nbo2xmi` 从已有的 Gaussian `.fch`、`.chk` 文件或不带后缀的文件名生成 XMVB `.xmi` 输入文件。它会使用 NBO 结果选择活性空间，并生成 NBO 轨道初猜。

```bash
nbo2xmi <fch-or-chk> <basis> [options]
```

参数：

- `<fch-or-chk>`：`.fch`、`.chk` 文件，或可以补全为这些文件的 basename。
- `<basis>`：写入 XMVB 输入文件的基组文本。
- `-t`、`--threshold`：活性空间选择阈值，默认值为 `1.96`。
- `-nae`、`--active_electron`：显式指定活性电子数，默认值为 `0`，表示不显式指定。
- `-nao`、`--active_orbital`：显式指定活性轨道数，默认值为 `0`，表示不显式指定。
- `-aoa`、`-aat`、`--active_orbital_atom`：指定活性轨道涉及的原子编号，可以传入多个整数。

例如：

```bash
nbo2xmi C6H6.fch 6-31g*
nbo2xmi C6H6.fch 6-31g* -nae 6 -nao 6
nbo2xmi C6H6.fch 6-31g* -aoa 1 3 5 7 9 11
```

默认输出与输入同名的 `.xmi` 文件。

### 3.4 `xmoview`（统一绘图入口）

`xmoview` 读取已有 XMVB `.xmo` 文件，选择价键结构并输出二维 SVG、三维 PNG 或可旋转的离线 HTML，不运行化学计算。

```bash
xmoview molecule.xmo                         # molecule.svg
xmoview molecule.xmo -f png                  # molecule.png
xmo2html molecule.xmo                        # molecule.html，等价于 xmoview molecule.xmo -f html
xmoview molecule.xmo -o figures/result.svg   # 自定义路径，按后缀选择格式
```

`draw_xmo`、`xmo2svg` 是相同功能的别名；`xmo2png` 使用同一入口，默认格式为 PNG；`xmo2html` 默认格式为 HTML，等价于 `xmoview -f html`。所有入口接受相同参数。未提供输出后缀和 `-f` 时使用入口的默认格式；两者同时提供且不一致时报错。

**共用参数：**

| 参数 | 功能和默认值 |
| --- | --- |
| `-f, --format {svg,png,html}` | 输出格式；未指定时由 `-o` 后缀决定 |
| `-o, --output PATH` | 自定义输出路径；默认沿用输入文件名并替换后缀 |
| `-m, --max-structures N/all` | 默认前六个结构；`all` 按权重排序展示全部 |
| `--indices 12,35,80` | 指定 XMO 原始结构编号，保留给定顺序；与显式 `-m` 互斥 |
| `-w, --weight {both,lowdin,cc,inverse,renormalized}` | 默认 `both`：按 Löwdin 排序，同时显示 CC 和 Löwdin 权重 |
| `--baseline-index N` | 电荷变化的参考结构编号；默认当前权重表中的最高权重结构，与展示顺序独立 |
| `-n, --structures-per-row N` | SVG/PNG 每行结构数，默认 3；不适用于 HTML |
| `--panel-size N` | SVG/PNG 每个面板的边长，至少 128；SVG 默认原有矩形尺寸，PNG 默认 640 像素 |
| `--show-hydrogens / --hide-hydrogens` | SVG 默认隐藏普通氢，PNG/HTML 默认显示全部氢；可显式覆盖，活性氢保留（SVG 含活性氢时会保留全部氢以维持映射） |
| `--show-atom-labels` | 默认隐藏原子编号，开启后使用原始几何编号 |
| `--show-connection-labels` | 默认隐藏图例中的配对和自由基原子编号 |
| `--hide-lone-pairs` | 隐藏默认显示的活性孤对电子标记；这些标记不代表全部非活性孤对 |
| `--hide-charges` | 隐藏默认显示的相对电荷变化；这些标记不是绝对形式电荷或部分电荷 |
| `--circle-charges` | 为电荷变化文字添加圆圈，默认关闭；支持 SVG/PNG/HTML，`2−` 等完整标记使用一个圆圈 |
| `--transparent-background` | SVG/PNG 透明背景，不适用于 HTML |

电荷变化标记使用完整减号 `−`，默认字号相比原先增大约 50% 并加粗。`--circle-charges` 只增加电荷标记的圆圈，不改变原子、孤对电子点和结构权重；`--hide-charges` 会同时隐藏电荷文字及其圆圈。

**SVG 专属参数：**

- `--connectivity {orb,rdkit}`：默认 `orb`，使用 `$orb` 原子标签；`rdkit` 根据几何推断连接关系及键级。
- `--charge N`：键级推断时使用的体系总电荷，默认 0，与电荷标记开关无关。
- `--layout {rdkit,pca,optimized3d,contact}`：默认 `rdkit`；其余选项分别使用 PCA 投影、优化三维投影、跨片段接触布局。当前 `--connectivity rdkit` 仅支持 `--layout rdkit`，其他组合报错。
- `--condense-hydrogens / --no-condense-hydrogens`：默认开启紧凑 NH₂ 等标签；旧写法 `--no-condensed-hydrogens` 仍可用。
- `--write-individual`：除总图外另存每个结构的 SVG；旧写法 `--write-individual-svgs` 仍可用。

**PNG/HTML 专属参数：**

- `--view {pca,optimized3d}`：默认 `optimized3d`；决定初始相机，不改变原始三维坐标。
- `--color-scheme {element,highlight}`：默认 `element`，保留原有元素配色。`highlight` 将骨架键统一设为浅灰色 `#C8CDD3`，活性配对实线/虚线、孤对/单电子圆点和电荷变化标记设为亮红色 `#FF3030`；原子球保留元素颜色，线宽和几何不变。仅适用于 PNG/HTML，所有命令别名均可使用。

- `--azimuth`、`--elevation`：手动相机角度，覆盖自动视角搜索；未指定的另一角度使用 35°/55° 中对应的默认值。
- `--hide-legend`：隐藏默认显示的原子颜色图例，保留结构权重。PNG 在整张网格图底部显示一份图例，HTML 在右上角显示一份；只列出实际可见的元素，颜色与原子球一致。隐藏的氢不列入，保留的活性氢仍列入。图例仅解释原子元素，不包含键、电子标记或电荷说明；SVG 不生成图例。

```bash
xmo2png molecule.xmo --color-scheme highlight
xmo2html molecule.xmo --color-scheme highlight
```


旧参数 `--projection` 继续有效：SVG 下等价于 `--layout`，PNG/HTML 下等价于 `--view`。与新参数同时传入不一致值会报错。显式传入不适用的参数也会报错，例如对 PNG 使用 `--charge`，或对 HTML 使用 `-n`。

```bash
xmoview R24_vb.xmo --layout optimized3d
xmoview mens_vb.xmo --layout contact
xmoview molecule.xmo -f png --view optimized3d
xmoview molecule.xmo -f html --indices 12,35
```

命令行默认值现在统一：前六个结构、`both` 权重、每行三个面板、隐藏原子编号和连接说明。氢原子按格式设置默认值：SVG 隐藏普通氢，PNG/HTML 显示全部氢。原先 SVG 命令默认的 20 个结构、Löwdin 单表和显示标签需要显式指定；原先 PNG 的 `_3d` 文件名后缀不再自动添加。这些变更不改变 `.autovb` 中的 `xmo2svg`/`draw_xmo` 工作流设置。

解析器自动区分含输入回显的输出和 xmvb2026 日志：前者直接读取回显；后者先找同目录、同文件名主体的 `.xmi/.inp`，没有同名文件时使用同目录中唯一含 `$ctrl` 的输入文件。无需额外参数。多个候选或缺少输入时明确报错，可用 `--input-file` 手动指定。解析器支持 `$ctrl` 内嵌 `&geo ... &end`，并记录实际使用的输入路径。所有绘图别名共用此规则。

```bash
xmoview xmvb-125835346.log
xmo2html xmvb-125835346.log
```

### 3.5 `fch2vb`

`fch2vb` 调用 MOKIT 的 `fch2inp` 将 Gaussian `.fch` 转换为 GAMESS `.inp`，读取其中的轨道信息，并生成只包含初猜轨道和分子坐标的最小 XMVB `.xmi` 文件。该工具不进行活性空间选择，生成的活性电子数和活性轨道数均为 `0`，轨道类型为 `oeo`。

`fch2xmi` 是 `fch2vb` 的同功能别名。

GAMESS 的 Cartesian D/F 系数会重排为 XMVB 的分量顺序；壳层位置由 FCH 的实际 `Shell types` 确定，SP 壳以及球谐 D/F 壳展开后的长度均计入，不依赖 `--basis` 名称推断。NBO/PNBO 主流程使用 Gaussian/NBO 专用的 F 置换，GVB 使用 GAMESS 置换。

```bash
fch2vb <fch-file> [-o OUTPUT] [--basis BASIS] [--norb N]
fch2xmi <fch-file> [-o OUTPUT] [--basis BASIS] [--norb N]
```

参数：

- `<fch-file>`：Gaussian formatted checkpoint 文件。
- `-o`、`--output`：输出 `.xmi` 路径，默认与 `.fch` 同名。
- `--basis`：写入 XMVB `$ctrl` 的基组文本，默认为空。
- `--norb`：写入初猜的轨道数，默认取占据轨道数，通常为电子数除以 2。

例如：

```bash
fch2vb C4H6.fch --basis cc-pVDZ --norb 15 -o C4H6_guess.xmi
```

### 3.6 `xmo2json`

`xmo2json` 读取 XMVB `.xmo` 文件并生成 JSON 摘要。摘要包含分子信息、`orb` 部分、能量、收敛状态、价键结构和结构权重等结果，便于后续批量统计和数据集处理。

```bash
xmo2json <xmo-file> [-o OUTPUT] [--input-file INPUT]
```

参数：

- `<xmo-file>`：输入的 XMVB `.xmo` 文件。
- `-o`、`--output`：输出 JSON 路径，默认与 `.xmo` 同名，扩展名为 `.json`。

例如：

```bash
xmo2json C6H6_vb.xmo
xmo2json C6H6_vb.xmo -o results/C6H6.json
xmo2json xmvb-125835346.log
```

### 3.7 `xmo2xmi`

`xmo2xmi` 读取 `.xmi` 文件，并用同目录下与其同名的 `.orb` 文件替换 XMVB 初猜轨道；其余输入内容保持不变。该工具适用于用一次 XMVB 计算生成的 `.orb` 作为下一次计算初猜的情况。

```bash
xmo2xmi <xmi-file> [-o OUTPUT] [--method METHOD] [--iscf {2,5,6,7,8,9}]
```

参数：

- `<xmi-file>`：输入的 XMVB `.xmi` 文件，同时需要存在同名 `.orb` 文件。
- `-o`、`--output`：输出 `.xmi` 路径，默认命名为 `<原文件名>_new.xmi`。
- `--method METHOD`：替换 `$VB` 或旧格式 `$CTRL` 中的计算方法，例如 `vbpt2` 或 `bovb`；默认不修改方法。
- `--iscf {2,5,6,7,8,9}`：替换 `$VB` 或旧格式 `$CTRL` 中的 `iscf`；默认不修改 `iscf`。

例如：

```bash
xmo2xmi C6H6_vb.xmi
xmo2xmi C6H6_vb.xmi --method bovb --iscf 5 -o C6H6_bovb.xmi
```

### 3.8 `xmoview -f png/html`（PyVista 三维图）

可选安装：在源码目录执行 `pip install -e '.[visualization]'`。随后可以用 PyVista 将已有 XMO 中的结构绘制为具有光照和遮挡效果的球棍 PNG，不运行化学计算。

```bash
xmoview C6H5NH2_nbo_vb.xmo -f png -w both -m 3 -n 3
xmoview C6H5NH2_nbo_vb.xmo -f png --view optimized3d -w both -m 3 -n 3
xmoview C6H5NH2_nbo_vb.xmo -f png -m 1 --show-atom-labels --transparent-background -o aniline.png
# 未重新安装命令入口时，也可使用 python -m autoVB.cli.xmoview ...
```

- 默认输出 `<原文件名>.png`，前六个结构按 Löwdin 权重排序，每行三个；`-w both` 同时显示 CC/Löwdin。
- `--view {pca,optimized3d}` 选择相机方式，默认 `optimized3d`。显式选择 `pca` 时使用 PCA 主平面上的 35° 方位角、55° 仰角。`optimized3d` 参考 SVG 的视角评分搜索方向，减少键压缩、原子/片段重叠、键交叉和电子标记遮挡；兼顾适度倾斜，所有结构共用一个视角。原始三维坐标保持不变。
- `--panel-size` 设置每格像素边长，默认 640。显式设置 `--azimuth` 或 `--elevation` 时优先使用手动相机并跳过自动搜索；未指定的另一个角度使用 35°/55° 中对应的默认值。
- 默认显示全部氢原子；`--hide-hydrogens` 隐藏普通氢，保留参与活性电子分布的氢。`--show-atom-labels` 使用原始 `$geo` 编号，`--show-connection-labels` 显示配对编号。
- `--baseline-index N` 指定电荷变化的参考结构，默认使用权重最高的结构；`--hide-charges` 可独立隐藏电荷标记，不受原子编号开关影响。多一个电子显示 `−`，少一个电子显示 `+`，两个电子的变化显示 `2−`/`2+`。
- 保留原始三维坐标，从 `$orb` 单/双中心原子标签构建骨架。红线表示活性电子配对，自配对显示两个红点，未成对电子显示一个红点，跨越骨架的非局域配对使用虚线弧。这些标记是示意，不是轨道等值面；默认显示与 SVG 相同规则的电荷变化标记，表示相对参考结构的电子重新分配，不是绝对形式电荷或部分电荷。
- 离屏渲染仍需要可用的 OpenGL 后端。无显示节点应配置 EGL 或 OSMesa；可在独立 Conda 环境安装 Mesa 软件渲染库，再运行 Python。图形库的加载路径应在运行环境中设置，不写入 Gaussian/autoVB 的计算配置。

苯胺示例使用既有 `C6H5NH2_nbo_vb.xmo`，实际选择结构 17、20、18。蓝球为 N，深灰球为 C，浅灰球为 H；第三个结构包含跨环配对。

导出可旋转的独立 HTML：

```bash
pip install -e '.[visualization-html]'
xmoview C6H5NH2_nbo_vb.xmo -f html --view optimized3d -w both -m 6 -o aniline.html
```

将 HTML 文件用支持 WebGL 的浏览器打开即可旋转、缩放和平移，无需启动 Python 服务或下载外部脚本。使用顶部 `Rank 1`、`Rank 2` 等标签切换结构，每次显示一个结构，并保留各自的旋转和缩放状态；点击 `Reset view` 恢复当前结构的初始视角。HTML 始终使用单结构视图，显式传入 `-n` 会报错；网格排布仅用于 SVG/PNG。结构编号、权重、原子标签和电荷标记由浏览器文字层保留；电荷文字随原子移动并始终面向屏幕。`--hide-charges`、`--show-atom-labels` 同样适用，透明背景选项适用于 SVG/PNG。

### 3.9 命令选择建议

- 从分子坐标开始进行完整自动计算：使用 `autovb`。
- 只生成 Gaussian NBO 输入文件：使用 `xyz2nbo`。
- 已有 `.fch`/`.chk`，只想生成 XMVB `.xmi`：使用 `nbo2xmi`。
- 已有 `.fch`，只想转换为最小 XMVB 初猜：使用 `fch2vb`。
- 已有 `.xmo`，需要绘图：使用 `xmoview`。
- 已有 `.xmo`，需要批量提取结果：使用 `xmo2json`。
- 需要用 `.orb` 替换 `.xmi` 初猜：使用 `xmo2xmi`。

## 4 示例

### 4.1 苯分子的自动计算

该例展示不手动指定活性空间时，`autoVB` 如何完成 NBO 计算、自动选择活性空间、生成 XMVB 输入、运行 VBSCF，并将主要价键结构绘制成图。输入文件如下：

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

该例使用 `VBSCF/6-31G*` 计算电荷为 0、自旋多重度为 1 的苯分子。由于没有指定 `nae`、`nao`、`aoa` 或 `aoi`，`autoVB` 会根据 NBO 分析结果自动选择活性空间。

#### 4.1.1 活性空间选择结果

程序首先得到 42 个电子、21 条占据轨道和 81 条虚轨道，然后按照默认阈值选中三条低占据的 `BD` 轨道及其对应的 `BD*` 轨道：

| NBO 轨道 | 涉及的原子 | `BD` 占据数 | `BD*` 占据数 |
| --- | --- | ---: | ---: |
| 4 | C1-C11 | 1.66476 | 0.33237 |
| 7 | C3-C5 | 1.66476 | 0.33237 |
| 12 | C7-C9 | 1.66476 | 0.33237 |

每条占据 `BD` 轨道与一条对应的 `BD*` 轨道共同进入活性空间，因此最终得到 6 个活性电子和 6 条活性轨道，即 `(nae, nao)=(6,6)`。21 条占据 NBO 中有 3 条作为活性占据轨道，其余 18 条作为非活性轨道。随后，程序根据 Rumer 规则将活性原子排列为：

```text
[1, 3, 5, 7, 9, 11]
```

这些编号对应输入文件中的 6 个碳原子。生成的 XMVB 输入文件在 `$ctrl` 中写入 `nae=6` 和 `nao=6`，并将上述原子顺序写入 `$orb` 的活性轨道部分。

#### 4.1.2 XMVB 计算结果

XMVB 计算成功收敛，关键结果为：

| 项目 | 结果 |
| --- | --- |
| 计算方法 | VBSCF |
| 基组 | 6-31G* |
| 活性空间 | `(6,6)` |
| 收敛状态 | 已收敛 |
| 迭代次数 | 51 |
| VBSCF 能量 | -230.56875969 a.u. |
| 生成的价键结构数 | 5 |

按权重排序时，最主要的两个结构为：

| 结构编号 | 成键原子对（输入文件原子编号） | CC 权重 | Lowdin 权重 |
| ---: | --- | ---: | ---: |
| 2 | 3-5、7-9、1-11 | 0.33116 | 0.24809 |
| 5 | 1-3、5-7、9-11 | 0.33116 | 0.24809 |
| 1 | 5-7、3-9、1-11 | 0.11256 | 0.16794 |
| 3 | 3-5、1-7、9-11 | 0.11256 | 0.16794 |
| 4 | 1-3、7-9、5-11 | 0.11256 | 0.16794 |

这 5 个结构分别对应苯环中两种 Kekulé 形式以及三种对称等价的 Dewar 形式，且两种 Kekulé 结构具有相同的最大权重，符合苯分子的对称性。

#### 4.1.3 价键结构图

绘图默认使用 CC 权重和 Lowdin 权重。红线表示当前价键结构中的活性成键关系。

<img src="examples/c6h6-str5_vb.svg" alt="C6H6 valence bond structures with 5 structures" width="900">

图中展示了 5 个主要共价结构，其中 2 和 5 为两种 Kekulé 结构，权重最高；1、3 和 4 为三种 Dewar 型结构，权重较低。该结果说明在完整的 5 结构模型中，苯分子的共振描述依然以两种 Kekulé 结构为主，但也包含少量 Dewar 贡献。

### 4.2 指定结构的价键计算

如果想要指定某些特定的价键结构，通常需要使用 XMVB 的 `.xmi` 输入文件格式，而不是普通的 Gaussian 格式。该例展示了如何在输入文件中指定两种 Kekulé 结构。

输入文件如下：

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

这是 XMVB `.xmi` 格式的输入文件：`$ctrl` 块用于控制计算方法、基组和图像输出，`$str` 块给出两种价键结构的连接模式，`$geo` 块给出分子坐标。

#### 4.2.1 活性空间选择结果

与 [4.1.1](#411-活性空间选择结果) 中的自动选择方式一致，程序仍会在苯环中选出 3 对低占据的 `BD`/`BD*` 轨道，最终得到 `(nae, nao)=(6,6)` 的活性空间。

#### 4.2.2 XMVB 计算结果

XMVB 计算成功收敛，关键结果为：

| 项目 | 结果 |
| --- | --- |
| 计算方法 | VBSCF |
| 基组 | 6-31G* |
| 活性空间 | `(6,6)` |
| 收敛状态 | 已收敛 |
| 迭代次数 | 49 |
| VBSCF 能量 | -230.56408042 a.u. |
| 生成的价键结构数 | 2 |

两种价键结构权重几乎完全相同，分别对应苯环的两种 Kekulé 成键方式：

| 结构编号 | 成键原子对（输入文件原子编号） | CC 权重 | Lowdin 权重 |
| ---: | --- | ---: | ---: |
| 1 | 1-3、5-7、9-11 | 0.49999 | 0.49999 |
| 2 | 1-11、3-5、7-9 | 0.50001 | 0.50001 |

这说明在这种两结构限制下，苯分子的两种 Kekulé 结构在价键波函数中具有几乎等价的贡献。进一步，与 [4.1.1](#411-活性空间选择结果) 中包含 5 个价键结构的计算结果对比：

$$
\Delta E = E_{\text{4.2}} - E_{\text{4.1}} = (-230.56408042) - (-230.56875969) = 0.00467927\ \text{a.u.}
$$

其中，$E_{\text{4.1}}=-230.56875969$ a.u. 是 5 个价键结构（2 个 Kekulé 结构加上 3 个 Dewar 结构）的最终能量，$E_{\text{4.2}}=-230.56408042$ a.u. 是 2 个 Kekulé 结构的最终能量。该差值约等于 $2.94$ kcal/mol ，说明三个 Dewar 苯结构提供约 $2.94$ kcal/mol 的共振能。

#### 4.2.3 价键结构图

该图展示了两种 Kekulé 结构的绘图结果，可以看到，两种 Kekulé 结构的权重几乎完全相同。

<img src="examples/c6h6-str2_vb.svg" alt="苯分子 XMVB 输入文件格式示例图" width="900">


### 4.3 复杂体系的指定活性空间计算

该例展示当默认自动选择不能准确表达目标反应区域时，如何通过原子编号指定活性空间。输入文件如下：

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

该分子为 Diels-Alder 反应过渡态，使用 `VBSCF/6-31G(d)` 计算。控制参数的含义如下：

- `aoa=(5,4,2,1,6,7,8,9)`：指定活性空间涉及的原子，并规定活性轨道的原子排列顺序。
- `nolp`：搜索 NBO 轨道时排除孤对电子，避免氧原子的孤对电子被选入目标活性空间。
- `str=cov`：只生成共价型价键结构，不展开离子型结构。

#### 4.3.1 活性空间选择结果

NBO 计算得到 68 个电子、34 条占据轨道和 121 条虚轨道。程序按照用户给定的 `aoa` 原子序列和 `nolp` 规则选出 4 条占据活性轨道，并为每条占据轨道加入相应的未占据轨道，最终得到 `(nae, nao)=(8,8)`：

| 项目 | 结果 |
| --- | --- |
| 活性电子数 | 8 |
| 活性轨道数 | 8 |
| 活性占据轨道数 | 4 |
| 非活性占据轨道数 | 30 |
| 活性原子顺序 | 5、4、2、1、6、7、8、9 |

#### 4.3.2 XMVB 计算结果

XMVB 计算成功收敛，关键结果为：

| 项目 | 结果 |
| --- | --- |
| 计算方法 | VBSCF |
| 基组 | 6-31G(d) |
| 活性空间 | `(8,8)` |
| 结构类型 | 共价结构（`str=cov`） |
| 收敛状态 | 已收敛 |
| 迭代次数 | 97 |
| VBSCF 能量 | -420.26804610 a.u. |
| 生成的价键结构数 | 14 |

按 Lowdin 权重排序时，权重最高的五个结构为：

| 结构编号 | 成键原子对 | Lowdin 权重 | CC 权重 |
| ---: | --- | ---: | ---: |
| 12 | 5-4、1-6、2-7、8-9 | 0.27096 | 0.34829 |
| 11 | 5-4、1-6、7-8、2-9 | 0.17858 | 0.23426 |
| 14 | 5-4、2-1、6-7、8-9 | 0.12956 | 0.18634 |
| 7 | 4-2、1-6、5-7、8-9 | 0.07724 | 0.07770 |
| 13 | 5-4、2-1、7-8、6-9 | 0.07235 | 0.04798 |

结构 12 的权重最高，是该计算结果中的主要共价结构；结构 11 和结构 14 也有较大贡献。

#### 4.3.3 价键结构图

计算结束后生成的图片使用 Lowdin 权重排列全部 14 个共价结构，并从输入的三维坐标中搜索较清晰的二维投影视角，从而生成图片。图片下方同时展示 CC 权重和 Lowdin 权重。图中的红线表示活性空间内的电子配对，黑线表示基础分子键连，结构下方依次给出结构编号、权重和成键原子对。

<img src="examples/R24_vb.svg" alt="R24 valence bond structures" width="900">

左上角的结构 12 具有最大的权重，其活性电子配对为 5-4、1-6、2-7 和 8-9。其余结构展示了同一组活性原子之间不同的电子重配对方式，可以直观看出各共价结构对总波函数的相对贡献。

### 3.8 `xmi2xmi`

自动识别并互转 XMVB 4 和 2026 输入格式，无需指定来源或目标格式，也不运行计算。独立的 `$geo ... $end` 判为 4；`$ctrl` 内嵌的 `&geo ... &end` 判为 2026。

```bash
xmi2xmi molecule.xmi
xmi2xmi molecule_2026.xmi -o molecule_4.inp
xmi2xmi molecule.xmi --iscf 8
```

默认写入 `<原文件名>_2026.xmi` 或 `<原文件名>_4.xmi`，也支持 `.inp` 输入和 `-o/--output`。转换同时拆分或合并 `$CTRL/$VB`，将全部 VB 参数和轨道/结构/初猜子块移入或移出 `$VB`；旧版转为 2026 时根据 `$GUS` 形式补充 `GUESS=READ/MO`，不重写系数。转换会移动坐标块，替换 `ncharge` ↔ `charge`、`int=libcint` ↔ `int=exact`。其他积分值、ISCF、轨道系数、结构定义、额外块和注释保留，不重新生成整份输入。坐标块同时存在、重复或缺失时明确报错；输出不能与输入为同一个文件。此工具转换输入语法，不检查其他关键字是否被目标程序支持。

`--iscf {2,5,6,7,8,9}`：转换时指定目标格式驱动块中的 ISCF；已有值会被替换，缺失则添加。不指定时保留原值，注释中的 ISCF 不受影响。

2026 的生成和转换不再携带旧版默认的 `IPRINT/OUTPUT/EIGENSOLVER` 选项。自定义 `&BAS/&ECP` 原文保留；`ORBTYPE/FRGTYPE/WFTYPE` 别名可被读取。文件读取兼容既有历史格式，但新生成的 2026 文件只采用新版 `$VB` 结构。

## Python 活性空间选择接口

已有 NBO 类型、占据数和连接原子时，可以直接调用 `select_active_space(data)`。无需分子坐标、轨道系数、Gaussian 文件或外部计算程序。

- `spin` 是 2S，默认值为 0。开壳层使用 alpha 轨道及其占据数，按原工作流从形式电子总数扣除一次 spin。beta 数据不参与选择。
- 可指定 `aoa=[1, 2, 3]`、`aoi=[14, 16]`、`nae=4, nao=3`、`threshold` 或 `rethre`。优先级依次为 AOA、旧版 AOA_BOND、AOI、固定大小、普通阈值、修正阈值、自动规则。显式指定原子或轨道时，给定的大小用来校验结果。
- `NBOOrbital.index`、`connection` 和返回的 `aoi` 均从 1 开始。允许不连续的轨道编号。同一对原子有多个键时，用 `orbital_number` 区分，配对的 BD 和 BD* 应使用相同序号。
- `active_atoms` 按所选轨道的连接关系展开，保留重复原子。`nao` 是展开后的轨道数，可能大于 `len(aoi)`。`method` 标明选择方式。旧接口 `XMVBNBO.get_aoi()` 仍返回从 0 开始的矩阵下标。
- 固定大小与 AOA 默认将 BD、LP、CR 视为占据轨道，可用 `occupied_indices` 明确指定。普通阈值会扫描所有轨道，包括反键轨道。自动规则只会分析提供的记录，建议提供完整轨道表。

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

## 从内存生成 XMI

`generate_xmi` 返回完整的输入文本。添加 `output="H2.xmi"` 可将同一文本写入指定路径。示例系数仅演示接口，实际计算请使用真实的 NBO 系数。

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

- 需包含所有占据轨道和选中的虚轨道。系数矩阵的行与 `orbitals` 列表逐一对应，列对应 AO。轨道编号可不连续。可以用 `occupied_indices` 显式指定占据轨道编号，从 1 开始。开壳层需要 (N + 2S) / 2 条占据的 alpha 轨道记录。
- `ao_order` 指定笛卡尔 D/F 分量顺序。默认 `"gaussian"`，也支持 `"gamess"` 和 `"xmvb"`。已经按 XMVB 排列的矩阵请用 `"xmvb"`，避免重复重排。使用 `guess="pnbo"` 时需提供 `pnbo_coefficients`。
- 可传入 `selection=select_active_space(nbo, spin=mol.spin)` 复用选择结果。省略时按 `settings` 选择。默认按给定的 AOA 顺序排列，未指定 AOA 时使用 Rumer 排序。设置 `active_order="none"` 可保留轨道展开顺序。
- 此接口生成单个输入文件。直接生成 OEO 输入请使用 `orb="oeo_direct"`。需要先计算 HAO 时使用原有工作流。
