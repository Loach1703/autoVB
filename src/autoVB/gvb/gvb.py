from pathlib import Path
import re
import os
import io
from datetime import datetime
from collections import Counter
from contextlib import redirect_stdout
import numpy as np
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from pyscf import gto

from ..io.logging_config import get_logger
from ..utils.constants import BASIS_FUNCTION_DICT, FLOAT_RE, D_ORBITAL_3TO4, D_ORBITAL_4TO3, F_ORBITAL_3TO4, F_ORBITAL_4TO3
from ..utils.utils import (
    read_gvb_pair_information, 
    read_gamess_dat, 
    read_dat_orbital, 
    make_xmvb_format_text, 
    replace_col_orbital_numbers,
    array_to_orb,
    replace_row_orbital_numbers,
    get_orbital_atom_contribution,
    pyscf_to_xyz,
)

if TYPE_CHECKING:
    from ..models import autoVBInputData
    from ..io.writers import XMIData

logger = get_logger(__name__)

# GVB GI orbital可以通过mokit的一个接口生成，但是很难用
# gen_cf_orb(datname='xxxx.dat',ndb=10,nopen=0)
# ndb为双占的离域轨道数量，nopen是开壳层的单占轨道数量
# 详情查看 https://doc.mokit.xyz/chap4-6.html#4634-gen_cf_orb


class XMVBGVB:
    """
    读取 MOKIT/GAMESS 的 GVB 结果。

    Attributes:
        fch_path: MOKIT/GVB 计算后用于读轨道的 fch 文件，通常是 `xxx_s.fch`。
        gms_path: GAMESS 输出文件，用来读取 `PAIR INFORMATION`。
        mo_coeff: MOKIT 读出的 MO 系数矩阵，形状是 AO x MO。
        orbital_matrix: 转置后的轨道矩阵，形状是 MO x AO。
        occupation_numbers: fch 中保存的轨道占据数。
        pair_information: GAMESS `PAIR INFORMATION` 表格，列含义见 `read_gvb_pair_information`。
    """

    def __init__(
        self,
        fch_path: Path | str,
        input_data: 'autoVBInputData',
        gms_path: Optional[Path | str] = None,
        filename: Optional[str] = None,
        orbital_atoms: Optional[List[List[int]]] = None,
    ) -> None:
        """
        初始化 GVB 输出读取器。

        Args:
            fch_path: MOKIT 输出的 fch 文件路径，优先传入排序后的 `xxx_s.fch`。
            gms_path: GAMESS `.gms` 输出文件路径；不传时会根据 `fch_path` 自动猜。
            input_data: autoVB 的输入数据对象，暂时只先保存，后续生成 XMIData 时会用到。
            filename: 输出对象的基准文件名；不传时会从 `fch_path` 推断。
            orbital_atoms: 可选的轨道原子贡献列表，格式是每个轨道对应一个原子索引列表。

        Raises:
            FileNotFoundError: 当 `fch_path` 不存在时抛出。

        Returns:
            None
        """
        # fch 主要负责给我们 mol 和电子数；真正写 XMVB 初猜的轨道后面会换成 dat+GI。
        self.fch_path = Path(fch_path)
        if not self.fch_path.is_file():
            raise FileNotFoundError(f"GVB fch file not found: {self.fch_path}")
        self.input_orbital_atoms = [list(atoms) for atoms in orbital_atoms] if orbital_atoms else None

        # MOKIT 常见命名是 `xxx_s.fch` 搭配 `xxx.gms`，所以这里允许不手动传 gms。
        self.original_fch_path = self.fch_path
        self.gms_path = Path(gms_path) if gms_path is not None else self._infer_gms_path()
        self.dat_path = self._infer_dat_path()
        self.input_data = input_data
        self.filename = filename or self._default_filename()
        self.origin_filename = self.filename
        self.mol = self._load_mol()
        self.cf_dat_path: Optional[Path] = None
        self.ndb: int = 0
        self.nopen: int = 0
        self.gvb_pair_start_index: int = 0

        self.basis_set = input_data.basis if input_data is not None else ""
        self.geometry_text = pyscf_to_xyz(self.mol)
        symbols = [self.mol.atom_pure_symbol(i) for i in range(self.mol.natm)]
        counts = Counter(symbols)
        self.formula = "".join(f"{sym}{cnt if cnt > 1 else ''}" for sym, cnt in counts.items())
        self.dxx_indices: list[int] = []
        self.fxxx_indices: list[int] = []
        self._df_indices_from_cart_mol()

        # 这些属性先占位，read() 之后就会变成真实数据。
        self.nbf: Optional[int] = None
        self.nif: Optional[int] = None
        self.mo_coeff: Optional[np.ndarray] = None
        self.fch_raw_orbital_matrix: Optional[np.ndarray] = None
        self.fch_orbital_matrix: Optional[np.ndarray] = None
        self.fch_occupation_numbers: Optional[np.ndarray] = None
        self.raw_orbital_matrix: Optional[np.ndarray] = None
        self.orbital_matrix: Optional[np.ndarray] = None
        self.occupation_numbers: Optional[np.ndarray] = None
        self.cf_raw_orbital_matrix: Optional[np.ndarray] = None
        self.dat_raw_orbital_matrix: Optional[np.ndarray] = None
        self.gi_raw_orbital_matrix: Optional[np.ndarray] = None
        self.gi_orbital_matrix: Optional[np.ndarray] = None
        self.original_gi_raw_orbital_matrix: Optional[np.ndarray] = None
        self.gvb_orbital_atoms: Optional[list[list[int]]] = None
        self.orbital_atoms: Optional[list[list[int]]] = None
        self.pair_information: Optional[np.ndarray] = None
        self.gvb_pair_count: int = 0

        # 读完原始轨道之后，把后续 XMVB 会用到的几个分块也准备好。
        self.read()
        logger.debug(self.occupation_numbers)
        logger.debug(f"GVB pair count: {self.gvb_pair_count}")

        # 归属判断用 dat 里的原始 GVB 轨道；GI 轨道只负责后面写 $gus 的系数。
        self.gvb_orbital_atoms = self.build_orbital_atoms_from_original_orbitals()
        self.orbital_atoms = self.gvb_orbital_atoms
        self.split_occ_vir()
        if self.input_orbital_atoms:
            self.match_orbital_atoms()
        self.split_act_ina()

    ##### 一些mokit默认文件名 #####
    def _default_filename(self) -> str:
        """
        根据 fch 文件名推断默认文件名。

        MOKIT 的 GVB 结果默认是 `xxx_s.fch`，这里会把结尾的 `_s` 去掉，
        这样后续输出文件名会更接近原始 GVB 任务名。

        Returns:
            str: 推断出的默认文件名。
        """
        stem = self.fch_path.stem
        if stem.endswith("_s"):
            stem = stem[:-2]
        return stem

    def _infer_gms_path(self) -> Optional[Path]:
        """
        根据 fch 文件路径自动寻找对应的 GAMESS `.gms` 文件。

        现在支持两种常见命名：
        - `xxx.fch` -> `xxx.gms`
        - `xxx_s.fch` -> `xxx.gms`

        Returns:
            Optional[Path]: 找到时返回 `.gms` 路径；找不到就返回 None。
        """
        candidates = [self.fch_path.with_suffix(".gms")]
        if self.fch_path.stem.endswith("_s"):
            candidates.append(self.fch_path.with_name(f"{self.fch_path.stem[:-2]}.gms"))

        # 按最可能的顺序试一遍，找到第一个存在的就用。
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _infer_dat_path(self) -> Path:
        """
        根据 MOKIT/GAMESS 的默认命名寻找对应的 `.dat` 文件。

        MOKIT 最常见的组合是 `xxx_s.fch` 搭配 `xxx.dat`，所以这里把
        `_s` 后缀去掉再换成 `.dat`。

        Returns:
            Path: 推断出的 `.dat` 文件路径。
        """
        stem = self.original_fch_path.stem
        if stem.endswith("_s"):
            stem = stem[:-2]
        return self.original_fch_path.with_name(f"{stem}.dat")

    def _load_mol(self) -> 'gto.Mole':
        """
        获取用于分析轨道原子贡献的 PySCF mol 对象。

        Returns:
            pyscf.gto.Mole: PySCF 分子对象。
        """
        from mokit.lib.gaussian import load_mol_from_fch
        return load_mol_from_fch(self.fch_path)

    def _df_indices(self) -> None:
        """
        找出 DXX 和 FXXX 基函数的位置，后面按 XMVB 的顺序调整列顺序。

        Returns:
            None
        """
        atom_bf_labels = self.mol.ao_labels(fmt=False)
        for i, bf in enumerate(atom_bf_labels):
            if 'd' in bf[2] and bf[3] == 'xx':
                self.dxx_indices.append(i + 1)
            elif 'f' in bf[2] and bf[3] == 'xxx':
                self.fxxx_indices.append(i + 1)

    def _df_indices_from_cart_mol(self) -> None:
        """用 Cartesian mol 找 dat 里的 DXX/FXXX 位置。"""
        self.dxx_indices = []
        self.fxxx_indices = []

        cart_mol = gto.Mole()
        cart_mol.atom = self.geometry_text
        cart_mol.basis = self.basis_set
        cart_mol.charge = self.input_data.charge if self.input_data else 0
        cart_mol.spin = (self.input_data.spin - 1) if self.input_data else 0
        cart_mol.cart = True
        cart_mol.build()
        self.cart_mol = cart_mol

        for i, bf in enumerate(cart_mol.ao_labels(fmt=False)):
            if "d" in bf[2] and bf[3] == "xx":
                self.dxx_indices.append(i + 1)
            elif "f" in bf[2] and bf[3] == "xxx":
                self.fxxx_indices.append(i + 1)

    def _change_orbital_order(self) -> None:
        """
        调整轨道矩阵列顺序。
        MOKIT 读出的矩阵列是 AO/基函数顺序；这里把 D/F 壳的列顺序换成 autoVB 后续生成 XMVB 初猜时使用的顺序。

        Returns:
            None
        """
        if self.dxx_indices:
            self.orbital_matrix = replace_col_orbital_numbers(self.orbital_matrix, self.dxx_indices)
        if self.fxxx_indices:
            self.orbital_matrix = replace_col_orbital_numbers(self.orbital_matrix, self.fxxx_indices, orbital_type='f')

    ##### 读取函数 #####

    def read(self) -> None:
        """
        一次性读取当前阶段需要的 GVB 数据。

        这只是个薄封装：先读 fch 中的轨道和占据数，再读 `.gms` 中的
        `PAIR INFORMATION`。拆成两个函数是为了后面调试或单独重读更方便。

        Returns:
            None
        """
        self.read_fch_orbitals(self.fch_path)
        self.read_pair_information()
        self.set_gvb_orbital_dimensions()
        self.read_dat_orbitals()
        self.read_gms_gi_orbitals()
        self.assemble_original_gi_orbitals()

    def set_gvb_orbital_dimensions(self) -> None:
        """
        根据 `PAIR INFORMATION` 和电子数确定 GVB dat 里的分段位置。

        Returns:
            None
        """
        npair = self.pair_information.shape[0]
        self.nopen = int(getattr(self.mol, "spin", 0))
        self.ndb = int(self.mol.nelec[0] - npair - self.nopen)
        self.gvb_pair_start_index = self.ndb + self.nopen

    def read_dat_orbitals(self) -> np.ndarray:
        """
        从 GAMESS `.dat` 的 `$VEC` 读取原始 GVB 轨道。

        Returns:
            np.ndarray: 形状为 `(轨道数, 基函数数)` 的原始 dat 轨道矩阵。
        """
        dat_text = read_gamess_dat(self.dat_path)
        self.dat_raw_orbital_matrix = read_dat_orbital(dat_text)
        logger.info("Read original GAMESS dat orbitals from %s: shape=%s.", self.dat_path, self.dat_raw_orbital_matrix.shape)
        return self.dat_raw_orbital_matrix

    def read_gms_gi_orbitals(self) -> np.ndarray:
        """
        从 GAMESS `.gms` 输出读取 `GI ORBITALS`。

        Returns:
            np.ndarray: 按 `pair1-orb1, pair1-orb2, pair2-orb1, ...` 排列的 GI 轨道矩阵。
        """
        text = self.gms_path.read_text(errors='ignore')
        m_hdr = re.search(r'^\s*-+\s*\n\s*GI ORBITALS\s*\n\s*-+\s*$', text, flags=re.MULTILINE)
        tail = text[m_hdr.end():]

        pair_rows: Dict[int, List[tuple[float, float]]] = {}
        cur_pair = None
        for line in tail.splitlines():
            if line.strip().startswith('ddikick.x:') or 'END OF ROHF-GVB SCF CALCULATION' in line:
                break

            m_pair = re.match(r'^\s*PAIR\s+(\d+)\s*$', line)
            if m_pair:
                cur_pair = int(m_pair.group(1))
                pair_rows[cur_pair] = []
                continue

            toks = line.split()
            if cur_pair is not None and len(toks) == 6 and toks[0].isdigit():
                pair_rows[cur_pair].append((float(toks[-2]), float(toks[-1])))

        gi_orbitals = []
        for pair_id in sorted(pair_rows):
            pair_matrix = np.array(pair_rows[pair_id])
            gi_orbitals.append(pair_matrix[:, 0])
            gi_orbitals.append(pair_matrix[:, 1])
        self.gi_raw_orbital_matrix = np.array(gi_orbitals)
        logger.info("Read GI orbitals from %s: shape=%s.", self.gms_path, self.gi_raw_orbital_matrix.shape)
        return self.gi_raw_orbital_matrix

    def assemble_original_gi_orbitals(self) -> np.ndarray:
        """
        准备 XMVB 初猜用的轨道矩阵。

        主矩阵保留 `.dat` 原始 GVB natural orbitals，保证 inactive 轨道仍是
        GAMESS dat 中的占据代表轨道。GI ORBITALS 单独保存，后面只在生成
        active 初猜时取用。

        Returns:
            np.ndarray: 已按 XMVB D/F 顺序调整列的轨道矩阵。
        """
        self.raw_orbital_matrix = self.dat_raw_orbital_matrix.copy()
        self.orbital_matrix = self.dat_raw_orbital_matrix.copy()
        self._change_orbital_order()

        self.gi_orbital_matrix = self.gi_raw_orbital_matrix.copy()
        if self.dxx_indices:
            self.gi_orbital_matrix = replace_col_orbital_numbers(self.gi_orbital_matrix, self.dxx_indices)
        if self.fxxx_indices:
            self.gi_orbital_matrix = replace_col_orbital_numbers(self.gi_orbital_matrix, self.fxxx_indices, orbital_type='f')

        self.occupation_numbers = self._build_cf_dat_occupation_numbers(self.orbital_matrix.shape[0])
        logger.info("Prepared dat orbital matrix %s and GI active matrix %s.", self.orbital_matrix.shape, self.gi_orbital_matrix.shape)
        return self.orbital_matrix

    def prepare_cf_orbitals(self) -> Path:
        """
        生成 Coulson-Fischer 轨道对应的 `_new.dat`。

        MOKIT 的 `gen_cf_orb` 只能处理 GAMESS `.dat`，会生成 `xxx_new.dat`；
        这份 `_new.dat` 是后面写 XMVB 初猜的主要轨道来源。

        Returns:
            Path: 生成的 `xxx_new.dat` 路径。
        """
        from mokit.lib.lo import gen_cf_orb
        npair = self.pair_information.shape[0]
        self.nopen = int(getattr(self.mol, "spin", 0))
        self.ndb = int(self.mol.nelec[0] - npair - self.nopen)
        self.gvb_pair_start_index = self.ndb + self.nopen

        gen_cf_orb(datname=str(self.dat_path), ndb=self.ndb, nopen=self.nopen)

        self.cf_dat_path = self.dat_path.with_name(f"{self.dat_path.stem}_new.dat")
        logger.info("Generated Coulson-Fischer orbital dat %s.", self.cf_dat_path)
        return self.cf_dat_path

    def read_cf_dat_orbitals(self) -> np.ndarray:
        """
        从 MOKIT `gen_cf_orb` 生成的 `_new.dat` 里读取 CF/GI 轨道。

        这一步是给 XMVB 初猜用的关键读取：`_new.dat` 中的 `$VEC` 和
        GAMESS 输出里的 `GI ORBITALS` 是同一套轨道，保持了 XMVB 需要的
        GAMESS 基函数坐标系。相比之下，`fch2py` 会把系数转成 PySCF 坐标系，
        不适合直接写 `$gus`。

        Returns:
            np.ndarray: 形状为 `(轨道数, 基函数数)` 的 `_new.dat` 轨道矩阵。
        """
        if self.cf_dat_path is None:
            self.cf_dat_path = self.dat_path.with_name(f"{self.dat_path.stem}_new.dat")
        if not self.cf_dat_path.is_file():
            raise FileNotFoundError(f"GVB Coulson-Fischer dat file not found: {self.cf_dat_path}")

        dat_text = read_gamess_dat(self.cf_dat_path)
        self.cf_raw_orbital_matrix = read_dat_orbital(dat_text)
        # `_new.dat` 这里读出来就应该是 XMVB 要写的系数矩阵，例如 benzene/cc-pVDZ 是 (114, 120)。
        # 第一维只是轨道条数，第二维才是每条轨道的 Cartesian 基函数槽数；不要再拿它和 fch 的 spherical nbf 比。
        logger.info("Using CF dat orbital matrix with shape %s.", self.cf_raw_orbital_matrix.shape)

        # raw_orbital_matrix 保留 _new.dat 原始列顺序，适合按原子切片做贡献分析。
        self.raw_orbital_matrix = self.cf_raw_orbital_matrix.copy()
        # orbital_matrix 是真正写 XMVB 初猜的矩阵；这里按 XMVB 的 D/F 约定调整列顺序。
        self.orbital_matrix = self.cf_raw_orbital_matrix.copy()
        self._change_orbital_order()
        self.occupation_numbers = self._build_cf_dat_occupation_numbers(self.orbital_matrix.shape[0])

        logger.info(
            "Read Coulson-Fischer orbitals from %s: orbitals=%s, nbf=%s",
            self.cf_dat_path,
            self.orbital_matrix.shape[0],
            self.orbital_matrix.shape[1],
        )
        return self.orbital_matrix

    def _build_cf_dat_occupation_numbers(self, norb: int) -> np.ndarray:
        """
        按 `_new.dat` 的轨道顺序构造占据数数组。

        `_new.dat` 的顺序是：`ndb` 条闭壳层轨道、`nopen` 条开壳层轨道，
        然后每个 GVB pair 连续两条 CF 轨道。pair 的两条占据数直接来自
        `PAIR INFORMATION`。

        Args:
            norb: `_new.dat` 中的轨道总数。

        Returns:
            np.ndarray: 和 `_new.dat` 轨道顺序一致的一维占据数数组。
        """
        occ = np.zeros(norb)
        occ[:self.ndb] = 2.0
        if self.nopen:
            occ[self.ndb:self.ndb + self.nopen] = 1.0

        for pair_pos, pair in enumerate(self.pair_information):
            first = self.gvb_pair_start_index + 2 * pair_pos
            second = first + 1
            if second >= norb:
                break
            occ[first] = float(pair[5])
            occ[second] = float(pair[6])
        return occ

    def read_fch_orbitals(self, fchname:str) -> tuple[np.ndarray, np.ndarray]:
        """
        从 MOKIT 生成的 fch 文件读取 GVB 轨道和占据数。

        MOKIT 的 `fch2py` 返回的是 AO x MO 的矩阵；XMVB 初猜生成时一行一个轨道，所以这里保存一份转置后的 `orbital_matrix`。

        Args:
            fchname: fch 文件路径。

        Returns:
            tuple[np.ndarray, np.ndarray]: `(mo_coeff, occupation_numbers)`。
                `mo_coeff` 的形状是 AO x MO，`occupation_numbers` 是一维占据数数组。
        """
        from mokit.lib.fch2py import fch2py
        from mokit.lib.rwwfn import read_eigenvalues_from_fch, read_nbf_and_nif_from_fch

        # nbf/nif 是 fch2py 必须要的尺寸信息，先读出来再取 MO 系数。
        self.nbf, self.nif = read_nbf_and_nif_from_fch(fchname)
        self.mo_coeff: np.ndarray = fch2py(fchname, self.nbf, self.nif, "a")
        # fch2py 的矩阵保留下来做参考；后面写 XMVB 初猜会被 _new.dat 轨道覆盖。
        self.fch_raw_orbital_matrix: np.ndarray = self.mo_coeff.T.copy()
        self.fch_orbital_matrix: np.ndarray = self.fch_raw_orbital_matrix.copy()
        self.fch_occupation_numbers: np.ndarray = read_eigenvalues_from_fch(fchname, self.nif, "a")
        self.raw_orbital_matrix = self.fch_raw_orbital_matrix.copy()
        self.orbital_matrix = self.fch_orbital_matrix.copy()
        self.occupation_numbers = self.fch_occupation_numbers.copy()
        logger.info(
            "Read GVB orbitals from %s: nbf=%s, nif=%s",
            self.fch_path,
            self.nbf,
            self.nif,
        )
        return self.mo_coeff, self.occupation_numbers

    def read_pair_information(self) -> Optional[np.ndarray]:
        """
        从 GAMESS `.gms` 输出中读取 `PAIR INFORMATION` 表。

        用函数 `read_gvb_pair_information`，返回的矩阵每一行
        对应一个 GVB pair。当前列顺序是：
        `pair_id, orb1, orb2, ci1, ci2, occ1, occ2, overlap, energy_lowering`。

        Raises:
            FileNotFoundError: 当显式给出的 `.gms` 路径不存在时抛出。

        Returns:
            Optional[np.ndarray]: 读取成功时返回 pair 信息矩阵；没有 `.gms` 或没找到
            pair 表时返回 None。
        """
        if self.gms_path is None:
            logger.warning("No GAMESS .gms file found for %s; PAIR INFORMATION was not read.", self.fch_path)
            self.pair_information = None
            self.gvb_pair_count = 0
            return None
        if not self.gms_path.is_file():
            raise FileNotFoundError(f"GVB GAMESS output file not found: {self.gms_path}")

        self.pair_information = read_gvb_pair_information(self.gms_path)
        if self.pair_information is None:
            self.gvb_pair_count = 0
            logger.warning("No PAIR INFORMATION block found in %s.", self.gms_path)
        else:
            self.gvb_pair_count = int(self.pair_information.shape[0])
            logger.info("Read %s GVB pairs from %s.", self.gvb_pair_count, self.gms_path)
        return self.pair_information

    ##### 处理轨道，构造分块（分为occ，vir，act，ina） #####

    def build_orbital_atoms_from_original_orbitals(self) -> list[list[int]]:
        """
        用 CF 变换之前的原始 GVB 轨道判断每条轨道的原子归属。

        `.gms` 里的 GI 轨道适合写 `$gus`，但判断某个 GVB pair 属于哪组原子时，
        还是用 `.dat` 中同一行的原始 GVB natural orbital 最直观。这里不要再走
        fch 顺序，因为 fch 和 GAMESS dat 在简并轨道里可能会错位。

        Returns:
            list[list[int]]: 按 dat+GI 轨道顺序排列的原子标签列表。
        """
        original_orbital_atoms = self.get_orbital_atom_labels(self.dat_raw_orbital_matrix)
        orbital_count = self.orbital_matrix.shape[0]
        orbital_atoms: list[list[int]] = [[] for _ in range(orbital_count)]

        # 先给一个朴素的同序 fallback；真正会写进 $orb 的 occupied 部分下面会重新贴标签。
        for orbital_index, atoms in enumerate(original_orbital_atoms[:orbital_count]):
            orbital_atoms[orbital_index] = list(atoms)

        # `_new.dat` 的 occupied 代表轨道顺序：闭壳层/开壳层 + 每个 pair 的第一条 CF 轨道。
        occ_indices = list(range(self.gvb_pair_start_index))
        occ_indices.extend(
            self.gvb_pair_start_index + 2 * pair_pos
            for pair_pos in range(self.gvb_pair_count)
        )

        for occ_pos, orbital_index in enumerate(occ_indices):
            atoms = list(original_orbital_atoms[orbital_index])
            orbital_atoms[orbital_index] = atoms

            # 同一个 GVB pair 的两条 GI 轨道属于同一组原子；第二条虽然通常不写 $orb，
            # 但保留同样标签方便调试和后续逻辑使用。
            if orbital_index >= self.gvb_pair_start_index and orbital_index + 1 < orbital_count:
                orbital_atoms[orbital_index + 1] = atoms

        return orbital_atoms

    def split_occ_vir(self) -> tuple[np.ndarray, np.ndarray]:
        """
        按电子数把 GVB 轨道拆成占据轨道和虚轨道。

        占据轨道数 `nocc = ceil(nelectron / 2)`。
        拆完后会保存 occ/vir 的矩阵、索引、占据数和原子贡献。

        Returns:
            tuple[np.ndarray, np.ndarray]: `(occupation_orbital_matrix, virtual_orbital_matrix)`。
        """

        # _new.dat 不是“先所有占据再所有虚轨道”的顺序，而是：
        # 闭壳层/开壳层轨道在前，随后每个 GVB pair 连续两条 CF 轨道。
        # 因此占据代表轨道要显式取每个 pair 的第一条，虚轨道代表取第二条。
        expected_pair_end = self.gvb_pair_start_index + 2 * self.gvb_pair_count
        if expected_pair_end > self.orbital_matrix.shape[0]:
            raise ValueError(
                f"CF dat orbital count ({self.orbital_matrix.shape[0]}) is too small for "
                f"ndb={self.ndb}, nopen={self.nopen}, pairs={self.gvb_pair_count}."
            )

        self.occ_indices = list(range(self.gvb_pair_start_index))
        self.occ_indices.extend(
            self.gvb_pair_start_index + 2 * pair_pos
            for pair_pos in range(self.gvb_pair_count)
        )
        self.vir_indices = [
            self.gvb_pair_start_index + 2 * pair_pos + 1
            for pair_pos in range(self.gvb_pair_count)
        ]
        self.vir_indices.extend(range(expected_pair_end, self.orbital_matrix.shape[0]))

        self.nocc = len(self.occ_indices)
        self.occupation_orbital_matrix = self.orbital_matrix[self.occ_indices]
        self.virtual_orbital_matrix = self.orbital_matrix[self.vir_indices]
        self.occ_occupation_numbers = self.occupation_numbers[self.occ_indices]
        self.virtual_occupation_numbers = self.occupation_numbers[self.vir_indices]
        self.occ_orb_atom = [self.orbital_atoms[i] for i in self.occ_indices]
        self.vir_orb_atom = [self.orbital_atoms[i] for i in self.vir_indices]

        logger.info(
            "Split GVB orbitals: nocc=%s, occupied=%s, virtual=%s",
            self.nocc,
            self.occupation_orbital_matrix.shape[0],
            self.virtual_orbital_matrix.shape[0],
        )
        return self.occupation_orbital_matrix, self.virtual_orbital_matrix

    def get_atom_contribution_matrix(self, orbital_matrix: np.ndarray) -> np.ndarray:
        """
        计算每条轨道在每个原子上的贡献。

        这里用的是很直观的系数平方和：某个原子上的 AO 系数平方和 / 整条轨道的 AO 系数平方和。
        这个矩阵专门用来给 GVB 轨道和传入的 orbital_atoms 标签打分。

        Args:
            orbital_matrix: 轨道矩阵，形状是 MO x AO；AO 顺序需要和 PySCF mol 保持一致。

        Returns:
            np.ndarray: 贡献矩阵，形状是 轨道数 x 原子数。
        """
        mol = self.cart_mol if orbital_matrix.shape[1] == self.cart_mol.nao_nr() else self.mol
        atom_slices = mol.aoslice_by_atom()
        coeff_square = np.abs(orbital_matrix) ** 2
        total_square = coeff_square.sum(axis=1)
        total_square[total_square == 0] = 1.0

        contribution_matrix = np.zeros((orbital_matrix.shape[0], mol.natm))
        for atom_index, (_, _, start_bf, end_bf) in enumerate(atom_slices):
            contribution_matrix[:, atom_index] = coeff_square[:, start_bf:end_bf].sum(axis=1)
        contribution_matrix /= total_square[:, None]
        return contribution_matrix

    def get_orbital_atom_labels(self, orbital_matrix: np.ndarray, need_atom_number: int = 2) -> list[list[int]]:
        """
        按原子贡献给轨道贴标签。

        Args:
            orbital_matrix: 轨道矩阵，形状为 MO x AO。
            need_atom_number: 每条轨道取贡献最大的几个原子。

        Returns:
            list[list[int]]: 每条轨道对应的原子编号列表，编号从 1 开始。
        """
        contribution_matrix = self.get_atom_contribution_matrix(orbital_matrix)
        atom_order = np.argsort(-contribution_matrix, axis=1)[:, :need_atom_number]
        return [[int(atom_index) + 1 for atom_index in row] for row in atom_order]

    def match_orbital_atoms(self, active_threshold: float = 1.98) -> list[list[int]]:
        """
        将传入的 orbital_atoms 原子标签匹配到 GVB 占据轨道上。

        活性轨道的归属先相信 GVB 原始轨道自己的判断，也就是
        `build_orbital_atoms_from_original_orbitals()` 得到的标签。确定这些活性标签后，
        再从传入的 NBO 标签池里扣掉对应标签，剩下的非活性轨道才做 Hungarian 全局匹配。
        这样既使用 NBO 标签池，又不会让全局匹配把活性轨道的标签抢错。

        Args:
            active_threshold: 判断 GVB 活性轨道的占据数阈值。

        Raises:
            ValueError: 当传入标签数量和 GVB 占据轨道数量不一致时抛出。

        Returns:
            list[list[int]]: 按 GVB 占据轨道顺序排列后的原子标签。
        """
        input_orbital_atoms = self.input_orbital_atoms
        if input_orbital_atoms is None:
            return self.occ_orb_atom

        if len(input_orbital_atoms) != self.nocc:
            raise ValueError(
                "orbital_atoms must have the same length as occupied GVB orbitals: "
                f"{len(input_orbital_atoms)} != {self.nocc}"
            )

        from scipy.optimize import linear_sum_assignment

        # 归属匹配也基于 GAMESS dat 中真正对应的 occupied representative rows。
        atom_contribution_matrix = self.get_atom_contribution_matrix(
            self.dat_raw_orbital_matrix[self.occ_indices]
        )
        score_matrix = np.zeros((self.nocc, self.nocc))
        for label_index, atoms in enumerate(input_orbital_atoms):
            atom_indices = [atom - 1 for atom in atoms]
            score_matrix[:, label_index] = atom_contribution_matrix[:, atom_indices].sum(axis=1)

        matched_orbital_atoms: list[list[int]] = [[] for _ in range(self.nocc)]
        self.gvb_to_orbital_atom_indices: list[int] = [0] * self.nocc
        self.orbital_atom_to_gvb_indices: list[int] = [0] * self.nocc
        self.gvb_to_orbital_atom_scores = np.zeros(self.nocc)
        self.orbital_atom_match_score_matrix = score_matrix

        active_occ_positions = np.where(self.occ_occupation_numbers < active_threshold)[0].tolist()
        inactive_occ_positions = np.where(self.occ_occupation_numbers >= active_threshold)[0].tolist()
        remaining_label_indices = list(range(self.nocc))

        # 先锁定活性轨道：GVB 原始轨道最知道自己该落在哪些原子上。
        for occ_pos in active_occ_positions:
            orbital_index = self.occ_indices[occ_pos]
            active_atoms = list(self.gvb_orbital_atoms[orbital_index])
            active_key = tuple(sorted(active_atoms))

            matched_label_pos = next(
                (
                    i for i, label_index in enumerate(remaining_label_indices)
                    if tuple(sorted(input_orbital_atoms[label_index])) == active_key
                ),
                None,
            )
            if matched_label_pos is None:
                raise ValueError(
                    f"GVB active orbital atom label {active_atoms} was not found in input orbital_atoms."
                )

            label_index = remaining_label_indices.pop(matched_label_pos)
            matched_orbital_atoms[occ_pos] = active_atoms
            self.gvb_to_orbital_atom_indices[occ_pos] = label_index
            self.orbital_atom_to_gvb_indices[label_index] = occ_pos
            self.gvb_to_orbital_atom_scores[occ_pos] = score_matrix[occ_pos, label_index]

        if len(remaining_label_indices) != len(inactive_occ_positions):
            raise ValueError(
                "Inactive GVB orbitals and remaining orbital atom labels have different counts: "
                f"{len(inactive_occ_positions)} != {len(remaining_label_indices)}"
            )

        # 剩下的都是非活性轨道，再做全局匹配搜索。
        if inactive_occ_positions:
            inactive_score_matrix = score_matrix[np.ix_(inactive_occ_positions, remaining_label_indices)]
            inactive_rows, inactive_cols = linear_sum_assignment(-inactive_score_matrix)
            for row_pos, col_pos in zip(inactive_rows, inactive_cols):
                gvb_index = inactive_occ_positions[int(row_pos)]
                label_index = remaining_label_indices[int(col_pos)]
                matched_orbital_atoms[gvb_index] = list(input_orbital_atoms[label_index])
                self.gvb_to_orbital_atom_indices[gvb_index] = label_index
                self.orbital_atom_to_gvb_indices[label_index] = gvb_index
                self.gvb_to_orbital_atom_scores[gvb_index] = score_matrix[gvb_index, label_index]

        self.occ_orb_atom = matched_orbital_atoms
        self.orbital_atoms = [list(atoms) for atoms in self.gvb_orbital_atoms]
        for occ_pos, orbital_index in enumerate(self.occ_indices):
            self.orbital_atoms[orbital_index] = list(matched_orbital_atoms[occ_pos])
        self.vir_orb_atom = [self.orbital_atoms[i] for i in self.vir_indices]

        logger.info(
            "Matched %s orbital atom labels to occupied GVB orbitals: active fixed by GVB, inactive by Hungarian.",
            self.nocc,
        )
        return self.occ_orb_atom

    def split_act_ina(self, threshold: float = 1.98) -> tuple[np.ndarray, np.ndarray]:
        """
        只在占据轨道里按 GVB 占据数拆分活性轨道和非活性轨道。

        规则很直接：占据轨道中 `occupation < threshold` 的轨道为活性轨道，
        其余占据轨道为非活性轨道。默认阈值是 1.98。需要先拆分出占据轨道后才能做这个拆分。

        Args:
            threshold: 判断活性轨道的 GVB 占据数阈值。

        Returns:
            tuple[np.ndarray, np.ndarray]: `(active_orbital_matrix, inactive_orbital_matrix)`。
        """
        occ_numbers = self.occ_occupation_numbers
        self.active_indices = np.where(occ_numbers < threshold)[0].tolist()
        self.inactive_indices = np.where(occ_numbers >= threshold)[0].tolist()

        self.active_orbital_matrix = self.occupation_orbital_matrix[self.active_indices]
        self.inactive_orbital_matrix = self.occupation_orbital_matrix[self.inactive_indices]
        self.active_occupation_numbers = occ_numbers[self.active_indices]
        self.inactive_occupation_numbers = occ_numbers[self.inactive_indices]
        self.active_orb_atom = [self.occ_orb_atom[i] for i in self.active_indices]
        self.inactive_orb_atom = [self.occ_orb_atom[i] for i in self.inactive_indices]
        self.active_gvb_orbital = len(self.active_indices)
        self.active_orbital = sum(len(atoms) for atoms in self.active_orb_atom)
        self.active_electron = int(round(float(np.sum(self.active_occupation_numbers))))

        logger.info(
            "Split occupied GVB orbitals: active_gvb=%s, active_xmvb=%s, inactive=%s, threshold=%.4f",
            self.active_gvb_orbital,
            self.active_orbital,
            self.inactive_orbital_matrix.shape[0],
            threshold,
        )
        return self.active_orbital_matrix, self.inactive_orbital_matrix

    ##### 生成XMVB文本的函数 #####

    def set_basis_set(self, basis_set: str) -> None:
        """
        设置 XMVB 输入文件中的基组名称。

        Args:
            basis_set: 基组名称，例如 `cc-pVDZ`。

        Returns:
            None
        """
        self.basis_set = basis_set

    def get_atom_sliced_orbital(self, orbital: np.ndarray, atom_index: int) -> np.ndarray:
        """
        将轨道向量中除指定原子外的其他基函数系数清零。

        Args:
            orbital: 一维轨道向量。
            atom_index: 原子序号，从 1 开始。

        Returns:
            np.ndarray: 只保留指定原子 AO 系数的新轨道。
        """
        mol = self.cart_mol if len(orbital) == self.cart_mol.nao_nr() else self.mol
        slices = mol.aoslice_by_atom()
        new_orb = np.zeros_like(orbital)
        a0, a1 = slices[atom_index - 1][2], slices[atom_index - 1][3]
        new_orb[a0:a1] = orbital[a0:a1]
        return new_orb

    def get_orb_section_inactive(self, atom_list: List[List[int]]) -> Tuple[str, str]:
        """
        获取 XMVB `.xmi` 文件中非活性轨道的 `$orb` 文本。

        Args:
            atom_list: 非活性轨道原子贡献列表。

        Returns:
            Tuple[str, str]: `(头文本, 轨道原子文本)`。
        """
        head_text = ' '.join(str(len(i)) for i in atom_list)
        orb_text = ''
        for orb_atom in atom_list:
            orb_text += f'{" ".join(str(i) for i in orb_atom)}\n'
        return head_text, orb_text

    def get_orb_section_active(self, atom_list: List[int]) -> Tuple[str, str]:
        """
        获取 XMVB `.xmi` 文件中活性轨道的 `$orb` 文本。

        Args:
            atom_list: 活性轨道展开后的原子顺序。

        Returns:
            Tuple[str, str]: `(头文本, 活性轨道原子文本)`。
        """
        head_text = f'1*{self.active_orbital}'
        orb_atom_list = list(atom_list)
        if orb_atom_list:
            orb_atom_list[0] = f"{orb_atom_list[0]}   # active orbital start here"
        orb_text = '\n'.join(str(i) for i in orb_atom_list) + '\n'
        return head_text, orb_text

    def get_orb_section_total(self, active_order: List[int]) -> str:
        """
        获取完整 `$orb` 文本，顺序是非活性轨道在前、活性轨道在后。

        Args:
            active_order: 活性原子顺序。

        Returns:
            str: `$orb` 区块正文。
        """
        inactive_head, inactive_text = self.get_orb_section_inactive(self.inactive_orb_atom)
        active_head, active_text = self.get_orb_section_active(active_order)
        active_text = active_text.strip("\n")
        orb_number_text = f'{inactive_head} {active_head}'
        return f'{orb_number_text}\n{inactive_text}{active_text}'

    def get_init_guess_inactive(self, orbital_matrix: np.ndarray) -> Tuple[str, str]:
        """
        获取 XMVB `.xmi` 文件中非活性轨道的 `$gus` 初猜文本。

        Args:
            orbital_matrix: 二维轨道矩阵，每行一条轨道。

        Returns:
            Tuple[str, str]: `(头文本, 轨道系数文本)`。
        """
        head_text = (' ' + str(orbital_matrix.shape[1])) * orbital_matrix.shape[0]
        orb_text = ''
        for i, orb in enumerate(orbital_matrix):
            orb_text += f'# ORBITAL        {i+1}  NAO =    {len(orb)}\n'
            orb_text += make_xmvb_format_text(orb, per_line=4)
            orb_text += '\n'
        return head_text, orb_text

    def get_init_guess_active(
        self,
        orbital_matrix: np.ndarray,
        atom_list: List[List[int]],
        atom_order_list: Optional[List[int]] = None,
    ) -> Tuple[str, str]:
        """
        获取 XMVB `.xmi` 文件中活性轨道的 `$gus` 初猜文本。

        一条 GVB 活性轨道通常对应一个 NBO 标签，例如 `[1, 2]`。这里会按标签
        展开成两个原子局域初猜，所以 XMVB 里的活性轨道数是这些标签长度之和。

        Args:
            orbital_matrix: 二维轨道矩阵，每行一条 GVB 活性轨道。
            atom_list: 每条活性 GVB 轨道对应的原子标签。
            atom_order_list: 可选的活性原子输出顺序。

        Raises:
            ValueError: 当展开出的活性轨道数量和 `self.active_orbital` 不一致时抛出。

        Returns:
            Tuple[str, str]: `(头文本, 活性轨道系数文本)`。
        """
        # 每一项是 (atom_index, orbital_vector)
        atom_orb_items: List[Tuple[int, np.ndarray]] = []
        for active_pos, (orb, oac_item) in enumerate(zip(orbital_matrix, atom_list)):
            pair_orbitals = self.get_active_pair_orbitals(active_pos)
            if pair_orbitals is not None and len(oac_item) == pair_orbitals.shape[0]:
                orbitals_for_atoms = self.order_pair_orbitals_by_atoms(pair_orbitals, oac_item)
            else:
                # 找不到 pair 的两条轨道时，保留旧逻辑：同一条活性轨道按原子标签展开。
                orbitals_for_atoms = np.repeat(orb[np.newaxis, :], len(oac_item), axis=0)

            for atom, atom_orb in zip(oac_item, orbitals_for_atoms):
                if self.input_data is not None and self.input_data.vbsettings.atom_slice:
                    atom_orb_items.append((atom, self.get_atom_sliced_orbital(atom_orb, atom)))
                else:
                    atom_orb_items.append((atom, atom_orb))

        if len(atom_orb_items) != self.active_orbital:
            raise ValueError(
                f"Calculated active orbital count ({len(atom_orb_items)}) does not match "
                f"expected active orbital count ({self.active_orbital}). Check GVB orbital labels."
            )

        if atom_order_list:
            ordered_atom_orb_items: List[Tuple[int, np.ndarray]] = []
            for atom in atom_order_list:
                for i, item in enumerate(atom_orb_items):
                    if item[0] == atom:
                        ordered_atom_orb_items.append(atom_orb_items.pop(i))
                        break
            atom_orb_items = ordered_atom_orb_items + atom_orb_items

        head_text = (' ' + str(orbital_matrix.shape[1])) * len(atom_orb_items)
        orb_text = ''
        for i, (atom, orb) in enumerate(atom_orb_items):
            orb_text += f'# ACTIVE ORBITAL        {i+1}  NAO =    {len(orb)} Localization in atom {atom}{self.mol.atom_pure_symbol(atom-1)}\n'
            orb_text += make_xmvb_format_text(orb, per_line=4)
            orb_text += '\n'
        return head_text, orb_text

    def get_active_pair_orbitals(self, active_pos: int) -> Optional[np.ndarray]:
        """
        取出某条活性 GVB pair 的两条轨道。

        inactive 轨道继续使用 `.dat` 的原始 GVB natural orbitals；active 初猜
        单独使用 `.gms` 里对应 pair 的两条 GI ORBITALS。

        Args:
            active_pos: 当前活性 GVB 轨道在 `self.active_indices` 里的位置。

        Returns:
            Optional[np.ndarray]: 找到时返回形状为 `(2, nbf)` 的轨道矩阵；
            找不到 pair 信息时返回 None。
        """
        if active_pos >= len(self.active_indices):
            return None

        occ_pos = self.active_indices[active_pos]
        orbital_index = self.occ_indices[occ_pos]
        if orbital_index < self.gvb_pair_start_index:
            return None

        pair_pos = (orbital_index - self.gvb_pair_start_index) // 2
        pair_first = 2 * pair_pos
        pair_indices = [pair_first, pair_first + 1]
        if any(index < 0 or index >= self.gi_orbital_matrix.shape[0] for index in pair_indices):
            logger.warning(
                "GVB GI pair orbitals %s are outside GI orbital matrix with %s rows.",
                [index + 1 for index in pair_indices],
                self.gi_orbital_matrix.shape[0],
            )
            return None
        return self.gi_orbital_matrix[pair_indices]

    def order_pair_orbitals_by_atoms(
        self,
        pair_orbitals: np.ndarray,
        atom_list: List[int],
    ) -> np.ndarray:
        """
        按原子贡献把 pair 的两条轨道分配给两个原子标签。

        GAMESS pair 的 ORB1/ORB2 顺序不一定等于 `[atom1, atom2]` 的顺序。
        这里用很直接的平方系数贡献来判断：哪个轨道落在某个原子上的贡献大，
        就优先分给那个原子。两轨道两原子的情况只需要比较两种排列。

        Args:
            pair_orbitals: pair 的两条轨道，形状通常是 `(2, nbf)`。
            atom_list: 当前活性标签中的两个原子编号。

        Returns:
            np.ndarray: 已按 `atom_list` 顺序排好的 pair 轨道矩阵。
        """
        if pair_orbitals.shape[0] != 2 or len(atom_list) != 2:
            return pair_orbitals

        contribution_matrix = self.get_atom_contribution_matrix(pair_orbitals)
        atom_indices = [atom - 1 for atom in atom_list]
        direct_score = (
            contribution_matrix[0, atom_indices[0]]
            + contribution_matrix[1, atom_indices[1]]
        )
        swapped_score = (
            contribution_matrix[1, atom_indices[0]]
            + contribution_matrix[0, atom_indices[1]]
        )
        if swapped_score > direct_score:
            return pair_orbitals[[1, 0]]
        return pair_orbitals

    def get_init_guess_total(self, active_order: List[int]) -> str:
        """
        获取完整 `$gus` 初猜文本，顺序是非活性轨道在前、活性轨道在后。

        Args:
            active_order: 活性原子顺序。

        Returns:
            str: `$gus` 区块正文。
        """
        inact_head, inact_guess = self.get_init_guess_inactive(self.inactive_orbital_matrix)
        act_head, act_guess = self.get_init_guess_active(
            self.active_orbital_matrix,
            self.active_orb_atom,
            active_order,
        )
        return inact_head + act_head + '\n' + inact_guess + act_guess.strip("\n")

    def get_active_orb_atom_order(self, atom_list: List[List[int]]) -> List[int]:
        """
        根据 `active_order` 设置生成活性 `$orb` 行使用的原子顺序。

        Args:
            atom_list: 活性轨道原子贡献列表。

        Returns:
            List[int]: 活性原子顺序。
        """
        orb_atom_list = [atom for orb_atom in atom_list for atom in orb_atom]
        active_order = self.input_data.vbsettings.active_order if self.input_data is not None else "seq"

        if self.input_data is not None and self.input_data.vbsettings.aoa and active_order == 'aoa':
            return self._complete_active_order(list(self.input_data.vbsettings.aoa), orb_atom_list)
        if active_order == 'seq':
            return sorted(orb_atom_list)
        if active_order == 'rumer':
            logger.info("Active order setting is 'rumer', determining active orbital atom order based on Rumer graph...")
            return self._complete_active_order(self.get_rumer_order(orb_atom_list), orb_atom_list)
        return orb_atom_list

    def _complete_active_order(self, preferred_order: List[int], atom_list: List[int]) -> List[int]:
        """
        用推荐顺序重排活性原子，同时保留重复原子和没有被推荐顺序覆盖的原子。

        Args:
            preferred_order: 推荐的活性原子顺序。
            atom_list: 实际需要输出的活性原子列表，允许重复。

        Returns:
            List[int]: 长度和 `atom_list` 一致的活性原子顺序。
        """
        remaining = list(atom_list)
        completed_order: List[int] = []
        for atom in preferred_order:
            if atom in remaining:
                completed_order.append(atom)
                remaining.remove(atom)
        completed_order.extend(remaining)
        return completed_order

    def get_rumer_order(self, active_atoms: List[int]) -> List[int]:
        """
        按 Rumer 图推断活性原子顺序。

        Args:
            active_atoms: 活性原子索引列表，从 1 开始。

        Returns:
            List[int]: Rumer 图推断后的原子顺序。
        """
        from ..utils.rumer_active_graph import (
            infer_active_atom_order,
            print_order_process_en,
            write_active_graph_topology_svg,
        )

        num_atoms = self.mol.natm
        xyz_block = f"{num_atoms}\n\n{self.geometry_text}"
        charge = self.input_data.charge if self.input_data is not None else self.mol.charge
        result = infer_active_atom_order(
            xyz_block,
            active_atoms,
            charge=charge,
            hide_hydrogens=False,
        )
        if self.input_data is not None and self.input_data.vbsettings.draw_rumer:
            svg_file = write_active_graph_topology_svg(result, Path.cwd(), f'{self.origin_filename}_rumer_graph.svg')
            logger.info(f"Active graph topology SVG: {svg_file.resolve()}")
        logger.info(f"Rumer Active Graph: Final order(atom indices): {result.final_order}")
        if self.input_data is not None and self.input_data.debug:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                print_order_process_en(result)
            order_process = buffer.getvalue().rstrip()
            if order_process:
                logger.debug(order_process)
        return result.final_order

    def get_xmidata(self) -> 'XMIData':
        """
        将已读取的 GVB 数据转换成 XMIData。

        Raises:
            ValueError: 当初始化时没有传入 autoVB input_data 时抛出。

        Returns:
            XMIData: 可直接交给 `write_xmi_file` 的 XMVB 输入数据对象。
        """
        vbsetting = self.input_data.vbsettings
        method = self.input_data.method.lower()
        from ..utils.xmi import resolve_xmi_iscf, resolve_xmi_stage_iscf
        iscf = resolve_xmi_iscf(vbsetting.xmitype, vbsetting.iscf)
        stru_type = vbsetting.stru
        nae, nao = self.active_electron, self.active_orbital

        logger.info(f"Preparing to generate XMVB input data from GVB with method={method}, nae={nae}, nao={nao}...")
        if method == 'blw':
            nae = 2
            nao = 1
            stru_type = 'full'
            method = 'vbscf'

            inactive_head, inactive_text = self.get_orb_section_inactive(self.occ_orb_atom)
            inactive_text = inactive_text.strip("\n")
            orb_section = f'{inactive_head}\n{inactive_text}'

            inact_head, inact_guess = self.get_init_guess_inactive(self.occupation_orbital_matrix)
            init_guess_section = inact_head + '\n' + inact_guess.strip("\n")
        else:
            if method == 'lam-dfvb':
                logger.info("LAM-DFVB method detected, currently only BLYP functional is available.")
                method = 'lam-dfvb=blyp'
            if method == 'bovb':
                iscf = resolve_xmi_stage_iscf(vbsetting.xmitype, iscf, 2)
                logger.info(f"BOVB method detected, using iscf={iscf}.")

            active_order = self.get_active_orb_atom_order(self.active_orb_atom)
            orb_section = self.get_orb_section_total(active_order)
            init_guess_section = self.get_init_guess_total(active_order)

            if stru_type == 'default':
                if self.active_orbital > 8:
                    stru_type = 'cov'
                else:
                    stru_type = 'full'

        from ..io.writers import XMIData
        return XMIData(
            molecule_name=self.filename,
            method=method,
            stru_type=stru_type,
            int_type=vbsetting.inte,
            iscf=iscf,
            nae=nae,
            nao=nao,
            ncharge=self.input_data.charge,
            nmul=self.input_data.spin,
            basis_set=self.basis_set,
            sort=vbsetting.sort,
            orb_section=orb_section,
            geo_section=self.geometry_text,
            init_guess_section=init_guess_section,
            xmitype=vbsetting.xmitype,
            orb='hao' if self.input_data.method.lower() == 'blw' else vbsetting.orb,
        )


class GVBGI:
    # GI ORBITAL格式：
    # 基函数编号 原子符号 原子序号 基函数类型  数值1   数值2
    # 1  C  1  S    0.000004  -0.000012
    # 基函数类型包括： S, X, Y, Z, XX, YY, ZZ, XY, XZ, YZ
    # 对应原始基函数： S, PX, PY, PZ, DXX, DYY, DZZ, DXY, DXZ, DYZ
    # XXX  1
    # YYY  2
    # ZZZ  3
    # XXY  4
    # XXZ  5
    # YYX  6
    # YYZ  7
    # ZZX  8
    # ZZY  9
    # XYZ  10
    # F_ORBITAL_3TO4 = {1: 1, 2: 7, 3: 10, 4: 2, 5: 3, 6: 4, 7: 8, 8: 6, 9: 9, 10: 5}
    # F_ORBITAL_4TO3 = {1: 1, 2: 4, 3: 5, 4: 6, 5: 10, 6: 8, 7: 2, 8: 7, 9: 9, 10: 3}

    def __init__(
            self, 
            input_path: Path, 
            active_orbital: int=0, 
            active_electron: int=0, 
            all_orbital_number: int=0, 
        ):
        print('init GVBGI class')
        self.input_path = input_path
        self.molecule_name = input_path.stem
        self.formula_name = ''
        self.active_orbital = active_orbital
        self.active_electron = active_electron
        self.all_orbital_number = all_orbital_number
        self.inactive_orbital = self.all_orbital_number - self.active_orbital

    def find_file_path(self,stem:str, suffix:str) -> list[Path]:
        directory = self.input_path.parent

        # 正则：匹配 suffix 前最后一个数字
        pattern = re.compile(rf"(\d+)(?={re.escape(suffix)}$)")

        results = []

        for file in directory.iterdir():
            if file.is_file() and file.name.startswith(stem) and file.suffix == f".{suffix}":
                # 提取文件名中的所有数字
                nums = re.findall(r"\d+", file.stem)
                if nums:
                    last_num = int(nums[-1])
                    results.append((file, last_num))

        return results

    def main_get_gi_data(self):
        self.gi_orbital_matrix = self.read_gi_orbital()
        self.total_basis_functions = self.get_total_basis_functions()
        self.atom_labels = self.get_atom_labels(self.gi_orbital_matrix[0, :, :])
        self.dxx_indices = self.get_dxx_indices()
        self.fxxx_indices = self.get_fxxx_indices()
        self.all_pair_text = self.get_all_pair_text()
        file_head = f'{self.gi_orbital_matrix.shape[1]}  ' * self.gi_orbital_matrix.shape[0] * 2
        self.all_pair_text = file_head + '\n' + self.all_pair_text
        self.write_gvbgi()

    def main_get_dat_data(self):
        self.dat_text = self.read_gamess_dat()
        self.dat_orbital_matrix = self.read_dat_orbital(self.dat_text)
        # 对活性轨道最大编号进行截断
        if self.all_orbital_number:
            self.dat_orbital_matrix = self.dat_orbital_matrix[:self.all_orbital_number, :]
            print(f"Truncated dat_orbital_matrix to first {self.all_orbital_number} orbitals.")
        self.all_dat_text = self.get_all_dat_text()
        file_head = f'{self.dat_orbital_matrix.shape[1]}  ' * self.dat_orbital_matrix.shape[0]
        self.all_dat_text = file_head + '\n' + self.all_dat_text
        self.write_xmvb_orb()

    def main_make_xmi(self):
        # 读取输入文件信息
        self.basis_set, self.charge, self.multiplicity, self.geometry_text, self.geometry = self.get_input_file()
        # 获得其他的输入输出文件信息
        self.out_path: Path = self.find_file_path(self.molecule_name,'gms')[0][0]
        self.dat_path: Path = self.find_file_path(self.out_path.stem,'dat')[0][0]
        self.fch_path: Path = self.find_file_path(self.out_path.stem,'fch')[0][0]
        print(f"Found output file: {self.out_path}, dat file: {self.dat_path}, fch file: {self.fch_path}")
        # 调用fch2inp读取.fch文件，生成GAMESS输入文件，这个才是需要读的dat文件
        # TODO pyscf -> XMVB
        system_cmd = f"fch2inp {self.fch_path}"
        print(f"Running command: {system_cmd}")
        os.system(system_cmd)
        self.dat_path: Path = self.fch_path.with_suffix('.inp')
        print(f"Updated dat file path to: {self.dat_path}")

        # 读取GVB pair信息，选活性空间和轨道
        gvb_pairs = read_gvb_pair_information(self.out_path)
        need_pair = [] # 活性轨道对列表
        self.gvb_pair = gvb_pairs.shape[0]
        # pair[6]是反键占据数
        for pair in gvb_pairs:
            if pair[6] > 0.02:
                need_pair.append(int(pair[0]))
                print(f"Selected active pair: {int(pair[0])} with antibonding occupation {pair[6]:.4f}")
        print(f"Total active pairs selected: {len(need_pair)}")
        self.active_orbital = len(need_pair) * 2
        self.active_electron = len(need_pair) * 2
        print(f"Active orbitals: {self.active_orbital}, Active electrons: {self.active_electron}")
        unselected_gvb_pairs = len(gvb_pairs) - len(need_pair)
        gvb_max_orbital_number = int(gvb_pairs[-1][2])
        frozen_orbital = gvb_max_orbital_number - self.gvb_pair * 2
        self.inactive_orbital = frozen_orbital + unselected_gvb_pairs
        max_active_orbital_index = self.inactive_orbital + self.active_orbital
        print(f"Inactive orbital: {self.inactive_orbital} Max active orbital index: {max_active_orbital_index}")

        # 读取GI ORBITAL信息（变换后的GVB轨道，类似原子轨道）
        self.gi_orbital_matrix = self.read_gi_orbital()
        self.total_basis_functions = self.get_total_basis_functions()
        self.atom_labels = self.get_atom_labels(self.gi_orbital_matrix[0, :, :])
        self.dxx_indices = self.get_dxx_indices()
        self.fxxx_indices = self.get_fxxx_indices()
        start_gvb_act = int((self.gvb_pair - (self.active_orbital / 2)))
        if not need_pair:
            self.all_pair_text = self.get_all_pair_text2(need_pair=range(1, self.gvb_pair+1)[start_gvb_act:])
        else:
            self.all_pair_text = self.get_all_pair_text2(need_pair=need_pair)
        file_head = f'{self.gi_orbital_matrix.shape[1]}  ' * self.active_orbital
        self.all_pair_text = file_head + '\n' + self.all_pair_text
        self.write_gvbgi()

        # 读取GAMESS .dat文件的轨道信息
        self.dat_text = self.read_gamess_dat()
        self.dat_orbital_matrix = self.read_dat_orbital(self.dat_text)
        # 对活性轨道最大编号进行截断，截断到活性空间最大轨道数
        self.dat_orbital_matrix = self.dat_orbital_matrix[:max_active_orbital_index, :]
        print(f"Truncated dat_orbital_matrix to first {max_active_orbital_index} orbitals(max active orbital index).")
        self.dat_orbital_matrix = replace_col_orbital_numbers(self.dat_orbital_matrix, self.dxx_indices)
        self.all_dat_text = self.array_to_orb(self.dat_orbital_matrix, reorder_d=False, reorder_f=False)
        file_head = f'{self.dat_orbital_matrix.shape[1]}  ' * self.dat_orbital_matrix.shape[0]
        self.all_dat_text = file_head + '\n' + self.all_dat_text
        self.write_any_suffix(self.all_dat_text, 'orb')

        # 重新截断，只保留非活性部分轨道
        self.inactive_orbital_matrix = self.dat_orbital_matrix[:self.inactive_orbital, :]
        print(f"Truncated dat_orbital_matrix to first {self.inactive_orbital} orbitals(inactive orbital).")
        inactive_orbital_text = self.array_to_orb(self.inactive_orbital_matrix, reorder_d=False, reorder_f=False)
        file_head = f'{self.inactive_orbital_matrix.shape[1]}  ' * self.inactive_orbital_matrix.shape[0]
        inactive_orbital_text = file_head + '\n' + inactive_orbital_text

        # for i, orb_matrix in enumerate(self.inactive_orbital_matrix):
        #     self.print_localized_orbitals_info(i+1, orb_matrix)
        print(self.atom_labels)
        self.write_any_suffix(inactive_orbital_text, 'inaorb')

        self.write_xmi('hao')

    def print_localized_orbitals_info(self, number: int, orbital: np.ndarray):
        """
        打印轨道的部分信息
        """
        # ao_labels = self.mol.ao_labels()
        # print(f"Orbital {i+1}:")
        # print(f"轨道 {number}:")
        square_sum_coeff = sum(abs(orbital)**2)
        # print("Square sum Coefficients:", square_sum_coeff)
        # print("系数平方和：", square_sum_coeff)
        # print("="*80)
        orbital_atom = []
        for j in range(len(self.atom_labels)):
            # 找到第j个原子的起始和结束索引
            atom_info: Dict = self.atom_labels[j+1]
            all_basis_index = list(atom_info['basis_functions'].keys())
            # print(all_basis_index)
            start_index = min(all_basis_index) - 1
            end_index = max(all_basis_index) - 1
            contribution = sum(abs(orbital[start_index:end_index])**2) # sum of the square of the coefficients of the basis functions of the atom
            # 计算该原子的基函数系数平方和
            if contribution / square_sum_coeff >= 0.1:
                # 如果原子的贡献大于 10%，则打印
                orbital_atom.append((j+1, atom_info['atom'], contribution / square_sum_coeff))
                # print(f"原子 {j+1} ({atom_info['atom']}) 贡献: {contribution / square_sum_coeff:.1%}")
                # print("系数:", orbital[start_index:end_index]) # 打印该原子的基函数系数
        # print("="*80,"\n")
        return orbital_atom

    def get_input_file(self) -> str:
        text = self.input_path.read_text(errors='ignore').splitlines()

        basis = None
        charge = None
        multiplicity = None
        geometry = []
        geometry_text = []

        state = "header"

        for line in text:
            line_stripped = line.strip()

            # 跳过空行
            if not line_stripped:
                if state == "header":
                    state = "blank"
                continue

            # 解析基组（在 #p ... 那行）
            if basis is None and line_stripped.startswith("#"):
                # 例如 "#p CASSCF/cc-pVDZ"
                if "/" in line_stripped:
                    basis = line_stripped.split("/")[-1].strip()
                continue

            # 解析电荷与多重度
            if state == "blank":
                parts = line_stripped.split()
                if len(parts) == 2 and all(p.lstrip("-").isdigit() for p in parts):
                    charge, multiplicity = map(int, parts)
                    state = "geom"
                    continue

            # 解析几何坐标
            if state == "geom":
                geometry_text.append(line_stripped)
                parts = line_stripped.split()
                if len(parts) >= 4:
                    atom = parts[0]
                    try:
                        x, y, z = map(float, parts[1:4])
                        geometry.append((atom, x, y, z))
                    except ValueError:
                        pass
                else:
                    # 几何段结束
                    break
        
        geometry_text = '\n'.join(geometry_text)
        print(f'Read input file:{self.input_path}, basis set: {basis}')
        # print(basis, charge, multiplicity, geometry_text, geometry)
        return basis, charge, multiplicity, geometry_text, geometry

    def get_atom_labels(self, gi_orbital_matrix: np.ndarray) -> Dict[int, Dict[str, object]]:
        ''''''
        atom_list = {}
        for basis_function_row in gi_orbital_matrix:
            if int(basis_function_row[2]) not in atom_list:
                basis_function_dict = {int(basis_function_row[0]):BASIS_FUNCTION_DICT[basis_function_row[3]]}
                atom_list[int(basis_function_row[2])] = {'atom':str(basis_function_row[1]), 'basis_functions':basis_function_dict}
            else:
                atom_list[int(basis_function_row[2])]['basis_functions'][int(basis_function_row[0])] = BASIS_FUNCTION_DICT[basis_function_row[3]]
        self.atom_labels = atom_list
        # 计算分子式
        formula_dict = {}
        for atom_info in atom_list.values():
            atom_symbol = atom_info['atom']
            if atom_symbol not in formula_dict:
                formula_dict[atom_symbol] = 1
            else:
                formula_dict[atom_symbol] += 1
        for atom_symbol, count in formula_dict.items():
            if count == 1:
                self.formula_name += atom_symbol
            else:
                self.formula_name += f"{atom_symbol}{count}"
        return atom_list

    def read_gamess_dat(self) -> str:
        return read_gamess_dat(self.dat_path)
    
    def read_dat_orbital(self, vec_text: str) -> np.ndarray:
        return read_dat_orbital(vec_text)

    def read_fch_orbital(self) -> np.ndarray:
        pass

    def array_to_orb(self, dat_orbital_matrix: np.ndarray, reorder_d: bool=True, reorder_f: bool=True) -> str:
        # 这和下面的get_all_dat_text功能是一样的
        return array_to_orb(dat_orbital_matrix, reorder_d, reorder_f, self.dxx_indices, self.fxxx_indices)

    def get_all_dat_text(self, reorder_d: bool=True, reorder_f: bool=True) -> str:
        """
        将从.dat文件中读取到的GAMESS轨道信息转换为XMVB的orb格式
        Args:
            reorder_d: bool 是否重排D轨道次序，默认True
            reorder_f: bool 是否重排F轨道次序，默认True
        Returns:
            str: 所有轨道的文本信息
        """
        all_pair = []
        for i, orb_matrix in enumerate(self.dat_orbital_matrix):
            title_line = f"# ORBITAL        {i+1}  NAO =    {len(orb_matrix)}"
            xmvb_text = make_xmvb_format_text(orb_matrix)
            # self.print_localized_orbitals_info(i+1, orb_matrix)
            all_pair.append(f"{title_line}\n{xmvb_text}\n")
        all_pair_text = ''.join(all_pair)
        if reorder_d:
            if not self.dxx_indices:
                print("No DXX basis functions found; skipping D orbital reordering.")
            else:
                all_pair_text = self.replace_orbital_numbers(all_pair_text, self.dxx_indices, 3, 'd')
                print("D orbitals reordered.")
        if reorder_f:
            if not self.fxxx_indices:
                print("No FXXX basis functions found; skipping F orbital reordering.")
            else:
                all_pair_text = self.replace_orbital_numbers(all_pair_text, self.fxxx_indices, 3, 'f')
                print("F orbitals reordered.")
        return all_pair_text

    def read_gi_orbital(self) -> np.ndarray:
        """
        从 GAMESS .out 中解析 GI ORBITALS 段，返回np.ndarray三维数组:
        Returns:
            np.ndarray: 形状为 (轨道对数, 基函数数目, 6) 的三维数组
        """
        text = self.out_path.read_text(errors='ignore')
        # 定位 GI ORBITALS 标题
        m_hdr = re.search(r'^\s*-+\s*\n\s*GI ORBITALS\s*\n\s*-+\s*$',
                        text, flags=re.MULTILINE)
        if not m_hdr:
            raise RuntimeError("未在文件中找到 'GI ORBITALS' 段")

        start_idx = m_hdr.end()
        tail = text[start_idx:]
        # 为每个 PAIR 暂存行并在末尾生成矩阵
        pair_rows: Dict[int, List[List[object]]] = {}
        # 轨道对编号
        cur_pair = None

        for line in tail.splitlines():
            # 终止条件
            if line.strip().startswith('ddikick.x:') or \
            'END OF ROHF-GVB SCF CALCULATION' in line:
                break

            # 新的 PAIR 标题
            m_pair = re.match(r'^\s*PAIR\s+(\d+)\s*$', line)
            if m_pair:
                cur_pair = int(m_pair.group(1))
                # 初始化该 PAIR 的行缓存
                pair_rows[cur_pair] = []
                continue

            if cur_pair is None:
                continue  # 还没进入任何一个 PAIR

            s = line.strip()
            if not s:
                continue

            # 跳过列号行，例如 "1          2"
            if re.match(r'^\d+\s+\d+\s*$', s):
                continue

            # 数据行
            toks = s.split()
            if len(toks) != 6:
                print(f'tokens 格式不正确: {toks}')
                continue

            c1, c2 = toks[-2], toks[-1]
            if FLOAT_RE.match(c1) and FLOAT_RE.match(c2):
                # 在追加到 pairs 后，同步累积到矩阵行，并构建当前 PAIR 的矩阵
                idx = int(toks[0])
                atom = toks[1]
                atom_idx = int(toks[2])
                shell = toks[3]
                row = [idx, atom, atom_idx, shell, float(c1), float(c2)]
                pair_rows[cur_pair].append(row)

        if not pair_rows:
            raise RuntimeError("未解析到任何 PAIR 数据（检查 GI ORBITALS 段格式）")
        # print(pair_rows)
        keys = sorted(pair_rows.keys())
        pair_matrix = np.array([pair_rows[k] for k in keys])
        # print(pair_matrix)
        # print(pair_matrix.shape)
        print(f"Parsed GI ORBITALS with {pair_matrix.shape[0]} PAIRs")
        return pair_matrix

    def get_total_basis_functions(self) -> int:
        return self.gi_orbital_matrix.shape[1]
    
    def get_dxx_indices(self) -> List[int]:
        '''
        获取所有DXX基函数的索引（从1开始计数）
        Returns:
            List[int]: DXX基函数的索引列表
        '''
        dxx_indices = []
        for i in range(self.gi_orbital_matrix.shape[1]):
            if self.gi_orbital_matrix[0, i, 3] == 'XX':
                dxx_indices.append(i + 1)
        if not dxx_indices:
            print("No DXX basis functions found.")
        else:
            print(f"Found DXX basis function indices: {dxx_indices}")
        return dxx_indices
    
    def get_fxxx_indices(self) -> List[int]:
        '''
        获取所有FXXX基函数的索引（从1开始计数）
        Returns:
            List[int]: FXXX基函数的索引列表
        '''
        fxxx_indices = []
        for i in range(self.gi_orbital_matrix.shape[1]):
            if self.gi_orbital_matrix[0, i, 3] == 'XXX':
                fxxx_indices.append(i + 1)
        if not fxxx_indices:
            print("No FXXX basis functions found.")
        else:
            print(f"Found FXXX basis function indices: {fxxx_indices}")
        return fxxx_indices

    def get_all_pair_text(self, reorder: bool=True, reorder_d: bool=True, reorder_f: bool=True) -> str:
        """
        获得所有轨道的文本信息
        Args:
            reorder: bool 是否重排轨道次序，按照原子序数从小到大，默认True
            reorder_d: bool 是否重排D轨道次序，默认True
            reorder_f: bool 是否重排F轨道次序，默认True
        Returns:
            str: 所有轨道的文本信息
        """
        all_pair = []
        for i, pair_matrix in enumerate(self.gi_orbital_matrix):
            tuple1, tuple2 = self.get_pair_text(pair_matrix, i+1)
            all_pair.append(tuple1)
            all_pair.append(tuple2)
        if reorder:
            # 按照原子序数从小到大重排轨道
            all_pair.sort(key=lambda x: x[1])
            print("Orbitals reordered by atomic index.")
        all_pair_text = ''.join(pair[0] for pair in all_pair)
        if reorder_d:
            if not self.dxx_indices:
                print("No DXX basis functions found; skipping D orbital reordering.")
            else:
                all_pair_text = self.replace_orbital_numbers(all_pair_text, self.dxx_indices, 3, 'd')
                print("D orbitals reordered.")
        if reorder_f:
            if not self.fxxx_indices:
                print("No FXXX basis functions found; skipping F orbital reordering.")
            else:
                all_pair_text = self.replace_orbital_numbers(all_pair_text, self.fxxx_indices, 3, 'f')
                print("F orbitals reordered.")
        return all_pair_text
    
    def get_all_pair_text2(self, reorder: bool=True, reorder_d: bool=True, reorder_f: bool=True, need_pair: list[int]=[]) -> str:
        """
        获得所有轨道的文本信息，使用数组进行重排
        Args:
            reorder: bool 是否重排轨道次序，按照原子序数从小到大，默认True
            reorder_d: bool 是否重排D轨道次序，默认True
            reorder_f: bool 是否重排F轨道次序，默认True
            need_pair (list[int]): 需要的轨道对索引列表，默认空表示全部
        Returns:
            str: 所有轨道的文本信息
        """
        all_pair = []
        for i, pair_matrix in enumerate(self.gi_orbital_matrix):
            if need_pair and (i + 1) not in need_pair:
                print(f'Skipping pair {i+1} as it is inactive space.')
                continue
            print(f'Processing pair {i+1}...')
            if reorder_d:
                if not self.dxx_indices:
                    print("No DXX basis functions found; skipping D orbital reordering.")
                else:
                    pair_matrix = replace_row_orbital_numbers(pair_matrix, self.dxx_indices, 3, 'd')
                    print("D orbitals reordered.")
            if reorder_f:
                if not self.fxxx_indices:
                    print("No FXXX basis functions found; skipping F orbital reordering.")
                else:
                    all_pair_text = replace_row_orbital_numbers(pair_matrix, self.fxxx_indices, 3, 'f')
                    print("F orbitals reordered.")
            tuple1, tuple2 = self.get_pair_text(pair_matrix, i+1)
            all_pair.append(tuple1)
            all_pair.append(tuple2)
        if reorder:
            # 按照原子序数从小到大重排轨道
            all_pair.sort(key=lambda x: x[1])
            print("Orbitals reordered by atomic index.")
        self.gvbgi_orb_atom_indices = [pair[1] for pair in all_pair]
        all_pair_text = ''.join(pair[0] for pair in all_pair)
        return all_pair_text

    def get_pair_text(self, matrix: np.ndarray, pair_index: int=0) -> tuple[tuple[str, int, str], tuple[str, int, str]]:
        """
        将一个 PAIR 的矩阵数据按原脚本转换，返回(第一列(轨道文本, 原子索引, 原子名称), 第二列(轨道文本, 原子索引, 原子名称))
        Args:
            matrix: np.ndarray 形状为 (基函数数目, 6) 的矩阵
            pair_index: int 轨道对索引，默认0
        Returns:
            tuple ([tuple[str, int, str], tuple[str, int, str]]): 第一列和第二列的(轨道文本, 原子索引, 原子名称)
        """
        def get_orbital_text(pair_arr: np.ndarray, pair_index: int, orbital_index: int) -> tuple[str, int, str]:
            """
            Returns:
                tuple[str, int, str]: (轨道文本, 原子索引, 原子名称)
            """
            pair_text = make_xmvb_format_text(pair_arr, per_line=4)
            # 解析它属于哪个原子
            idx = self.get_max_coefficient(pair_arr)[0]
            max_line = matrix[idx, :]
            atom_index = int(max_line[2])
            atom_name = str(max_line[1])
            max_str = f'atom {max_line[2]} {max_line[1]} {BASIS_FUNCTION_DICT[max_line[3]]}'
            # 标题行构建
            title = (f"# PAIR  {pair_index} orbital {orbital_index} -- {max_str}")
            pair_final_text = f'{title}\n{pair_text}\n'
            return pair_final_text, atom_index, atom_name
        
        pair1 = matrix[:, 4]
        pair1 = pair1.astype(float)
        pair2 = matrix[:, 5]
        pair2 = pair2.astype(float)
        tuple1 = get_orbital_text(pair1, pair_index, 1)
        tuple2 = get_orbital_text(pair2, pair_index, 2)
        return tuple1, tuple2

    def get_max_coefficient(self, arr: np.ndarray) -> tuple[int, float]:
        """
        获取 GI ORBITAL 矩阵中数值列的最大绝对值系数及其索引
        
        Args:
            arr (np.ndarray): 一维浮点数组。
        Returns:
            tuple[int, float]: (最大值索引, 最大绝对值系数)。
        """
        max = np.max(np.abs(arr))
        idx = np.argmax(np.abs(arr))
        return idx, max
        
    def replace_orbital_numbers(self, replace_text: str, orbital_index: list[int], replace_type: int = 3, orbital_type: str = 'd') -> str:
        """
        根据替换规则字典，将 ORBITAL 块中的编号进行替换。
        Args:
            replace_text: str 输入的轨道文本内容
            orbital_index: list[int] 首个轨道的编号，例如需要替换D轨道，DXX基函数位于第11号与22号，则传入[11, 22]
            replace_type: int 替换类型，3表示XMVB3.0->XMVB4.0，4表示4.0->3.0，默认3
            orbital_type: str 轨道类型，默认'd'
        Returns:
            str: 替换后的轨道文本内容
        """

        # 构建正则表达式，匹配轨道编号
        # (\s*-?\d+\.\d+\s+) 匹配轨道系数（包括可能的负号和小数点）
        # (\d+) 匹配编号
        # (\s|$) 确保编号后面是空格或行尾
        orbital_pattern = re.compile(r"(\s*-?\d+\.\d+\s+)(\d+)(\s|$)")

        # 构建替换规则字典
        replace_dict = {}
        if orbital_type.lower() == 'f':
            if replace_type == 3:
                need_dict = F_ORBITAL_3TO4
            elif replace_type == 4:
                need_dict = F_ORBITAL_4TO3
        elif orbital_type.lower() == 'd':
            if replace_type == 3:
                need_dict = D_ORBITAL_3TO4
            elif replace_type == 4:
                need_dict = D_ORBITAL_4TO3

        def build_shift_map(offset: int, base: dict[int, int]) -> dict[int, int]:
            """
            将 base 的键值整体平移 offset。
            例：offset=10, base={1:1,2:4,3:6,4:2,5:3,6:5}
            -> {11:11,12:14,13:16,14:12,15:13,16:15}
            """
            return {offset + k: offset + v for k, v in base.items()}

        for bf_index in orbital_index:
            # 合并每个起始 D 轨道对应的一组 6 个 D 基函数映射
            replace_dict.update(build_shift_map(bf_index, need_dict))

        def replace_match(match: re.Match) -> str:
            """
            替换匹配的编号，根据替换规则字典进行替换。
            """
            coefficient = match.group(1)  # 轨道系数
            number = int(match.group(2))  # 编号
            suffix = match.group(3)       # 空格或行尾
            # 根据替换规则字典替换编号，如果编号不在字典中，则保持不变
            new_number = replace_dict.get(number, number)
            return f"{coefficient}{new_number}{suffix}"

        replace_text_modified = orbital_pattern.sub(replace_match, replace_text)
        return replace_text_modified
    
    def get_xmi_orb_section(self) -> str:
        '''
        获取 XMVB .xmi 文件中的 $orb 部分文本
        Returns:
            str: $orb 部分文本
        '''
        all_atom_number = len(self.atom_labels)
        orb_number_text = f'{all_atom_number}*{self.inactive_orbital} 1*{self.active_orbital}'
        if all_atom_number != 1:
            orb_inactive_text = f'1-{all_atom_number}\n' * self.inactive_orbital
        else:
            orb_inactive_text = '1\n' * self.inactive_orbital
        orb_active_text = ''
        for i in self.gvbgi_orb_atom_indices:
            orb_active_text += f'{i}\n'
        orb_active_text = orb_active_text.strip('\n')
        orb_text = f'{orb_number_text}\n{orb_inactive_text}{orb_active_text}'
        return orb_text
    
    def get_xmi_orb_section_hao(self) -> str:
        '''
        获取 XMVB .xmi 文件中的 $orb 部分文本，使用非活性HAO
        Returns:
            str: $orb 部分文本
        '''
        # 获得非活性部分文本
        inactive_orb_list = []
        for i, orb_matrix in enumerate(self.inactive_orbital_matrix):
            j = self.print_localized_orbitals_info(i+1, orb_matrix)
            orb_atom = []
            for _ in j:
                orb_atom.append(_[0])
            inactive_orb_list.append(orb_atom)
        print(inactive_orb_list)
        head_inactive_test = ''
        orb_inactive_text = ''
        for orb_atom in inactive_orb_list:
            head_inactive_test += f'{len(orb_atom)} '
            orb_inactive_text += f'{" ".join(str(i) for i in orb_atom)}\n'

        orb_number_text = f'{head_inactive_test} 1*{self.active_orbital}'
        orb_active_text = ''
        for i in self.gvbgi_orb_atom_indices:
            orb_active_text += f'{i}\n'
        orb_active_text = orb_active_text.strip('\n')
        orb_text = f'{orb_number_text}\n{orb_inactive_text}{orb_active_text}'
        return orb_text

    def write_xmi(self, orb_type: str='oeo') -> None:
        xmi_path = Path(f'{self.formula_name}.xmi')

        # 获取orb部分
        if orb_type == 'hao':
            orb_section = self.get_xmi_orb_section_hao()
        elif orb_type == 'oeo':
            orb_section = self.get_xmi_orb_section()

        # 获取初猜文件并组装
        inactive_orb_path = Path(f'{self.formula_name}.inaorb')
        active_orb_path = Path(f'{self.formula_name}.gvbgi')
        inactive_orb_text = inactive_orb_path.read_text(errors='ignore')
        active_orb_text = active_orb_path.read_text(errors='ignore')
        # 处理第一行的内容，将两个text的第一行拼起来
        inactive_lines = inactive_orb_text.splitlines(keepends=True)
        active_lines = active_orb_text.splitlines(keepends=True)
        # 防止文件可能为空
        def first_and_rest(lines):
            if not lines:
                return "", []
            return lines[0], lines[1:]
        # 拆分
        inactive_first, inactive_rest = first_and_rest(inactive_lines)
        active_first, active_rest = first_and_rest(active_lines)
        # 拼装初猜文本
        init_guess_text = (
            inactive_first.rstrip("\n") + active_first +
            "".join(inactive_rest) +
            "".join(active_rest).strip("\n")
        )

        xmi_text = f'''{self.formula_name} Created by autoVB(Loach1703@github) {datetime.datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}
$ctrl
vbscf
str=full
nao={self.active_orbital}
nae={self.active_electron}
iscf=5
iprint=3
orbtyp=hao
frgtyp=atom
int=libcint 
basis={self.basis_set}
itmax=2000
molden
$end

$orb
{orb_section}
$end

$geo
{self.geometry_text}
$end

$gus
{init_guess_text}
$end
'''

        with open(xmi_path, 'w') as f:
            f.write(xmi_text)
        print(f"Wrote XMVB .xmi to {xmi_path}")

    def write_gvbgi(self, file_name: str=None):
        if not file_name:
            file_name = f'{self.formula_name}.gvbgi'
        else:
            file_name = file_name + '.gvbgi'
        with open(file_name, 'w') as f:
            f.write(self.all_pair_text)
        print(f"Wrote GVB GI Orbitals data to {file_name}")

    def write_xmvb_orb(self):
        orb_path = self.out_path.with_suffix('.orb')
        with open(orb_path, 'w') as f:
            f.write(self.all_dat_text)
        print(f"Wrote XMVB .orb data to {orb_path}")
    
    def write_any_suffix(self, write_text: str,  suffix: str, file_name: str=None):
        if not file_name:
            file_name = f'{self.formula_name}.{suffix}'
        else:
            file_name = file_name + '.' + suffix
        with open(file_name, 'w') as f:
            f.write(write_text)
        print(f"Wrote .{suffix} data to {file_name}")
