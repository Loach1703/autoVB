from __future__ import annotations

import io
import math
import numpy as np
from pathlib import Path

from collections import Counter
from dataclasses import replace
from contextlib import redirect_stdout
from typing import List, Tuple, Optional, TYPE_CHECKING

from ..io.molecular_data import as_molecular_data
from ..models import MolecularData

from ..utils.utils import (
    make_xmvb_format_text,
    get_orbital_atom_contribution,
)
from ..utils.ao_ordering import reorder_cartesian_orbitals
from ..io.logging_config import get_logger
from ..active_space import ActiveSpaceResult, NBOData, select_active_space
from ..active_space.selector import ActiveSpaceSelector

if TYPE_CHECKING:
    from pyscf import gto
    from ..models import autoVBInputData
    from ..io.writers import XMIData


logger = get_logger(__name__)


def log_subroutine(message: str) -> None:
    """用 logger 输出 autoVB 子流程分隔信息。"""
    logger.info("=" * 40)
    logger.info(message)
    logger.info("=" * 40)

class XMVBNBO:
    """
    读取分子数据和 Gaussian NBO 输出文件，提取轨道信息并转换为XMVB格式的写入器
    思路：
    1. 读取 Gaussian NBO输出文件，提取轨道信息
    2. 自动选择活性空间，或根据输入文件信息进行选择（如 AOA 参数等）
    3. 获得 AOI (Atomic Orbital Indices)，即需要作为活性空间的轨道
    4. 根据 AOI 拆分轨道，构造分块的轨道（可以分为occ，vir，act，ina），对应占据，虚，活性，非活性轨道
    5. 将非活性和活性轨道作为 XMVB 输入文件的依据，生成 .xmi 文件
    """
    _memory_data: NBOData | None = None

    def __init__(
        self, filename: str, mol: MolecularData | gto.Mole, input_data: autoVBInputData,
        *, nbo_data: NBOData | None = None, ao_order: str = "gaussian",
    ) -> None:
        '''
        读取分子数据和 Gaussian NBO 输出文件，提取轨道信息并转换为XMVB格式的写入器
        Args:
            filename (str): 文件名（不带后缀）
            nbo_data: 提供时直接使用内存轨道，不读取 .out、.36 或 .37。
            ao_order: 轨道矩阵的 AO 列顺序，可选 gaussian、gamess、xmvb。
            mol: 分子数据，也兼容原有的 PySCF Mole 对象
            input_data (autoVBInputData): 包含活性空间设置等输入数据的对象
        '''
        self.filename = filename
        if self.filename.endswith('_nbo'):
            self.origin_filename = filename[:-4]
        else:
            self.origin_filename = filename
        self.mol = as_molecular_data(mol)
        self.input_data = input_data
        self.basis_set = input_data.basis
        self.active_electron = input_data.vbsettings.nae
        self.active_orbital = input_data.vbsettings.nao
        self.basis_function_number = self.mol.nbf
        self.dxx_indices = []
        self.fxxx_indices = []
        self._df_indices()

        # 获取化学式
        counts = Counter(self.mol.symbols)
        self.formula = "".join(f"{sym}{cnt if cnt > 1 else ''}" for sym, cnt in counts.items())
        self.geometry_text = self.mol.to_xyz()

        if nbo_data is None:
            self._read_orbital_from_nbo()
        else:
            self._load_memory_data(nbo_data)
        if ao_order not in ("gaussian", "gamess", "xmvb"):
            raise ValueError("ao_order must be gaussian, gamess or xmvb.")
        if ao_order != "xmvb":
            self._change_orbital_order(ao_order)
        # 将轨道矩阵分为占据轨道和虚轨道
        self._split_occupied_virtual()
        # 根据占据数对占据轨道从小到大进行排序
        self._sort_occupied_orbitals_by_occupation()

    ##### 初始化的内部封装方法 #####

    def _check_active_space(self) -> None:
        '''
        检查活性空间设置，不合理会报错
        '''
        if not hasattr(self, 'active_orbital'):
            raise ValueError("Active orbital count is not set. Please set active orbital count to determine active orbitals.")
        if not hasattr(self, 'active_electron'):
            raise ValueError("Active electron count is not set. Please set active electron count to determine active electron.")
        if not isinstance(self.active_orbital, int) :
            raise ValueError("Active orbital count must be an integer.")
        if not isinstance(self.active_electron, int) :
            raise ValueError("Active electron count must be an integer.")
        if self.active_orbital < 1 or self.active_electron < 1:
            raise ValueError("Active orbital count and active electron count must be positive integers.")

    def _df_indices(self) -> None:
        '''
        内部方法，获取所有DXX和FXXX基函数的索引（从1开始计数）
        '''
        atom_bf_labels: List[Tuple[int,str,str,str]] = self.mol.ao_labels
        for i,bf in enumerate(atom_bf_labels):
            if 'd' in bf[2] and bf[3] =='xx':
                self.dxx_indices.append(i + 1)
            elif 'f' in bf[2] and bf[3] == 'xxx':
                self.fxxx_indices.append(i + 1)

    def _change_orbital_order(self, source: str = "gaussian") -> None:
        '''
        将源程序的 D/F 分量顺序转换为 XMVB 的 AO 列顺序
        '''
        self.orbital_matrix = reorder_cartesian_orbitals(
            self.orbital_matrix, self.dxx_indices, self.fxxx_indices, source=source,
        )

    def _read_orbital_from_nbo(self) -> None:
        '''
        内部方法，从NBO输出文件中读取轨道矩阵和占据数，存储在self.orbital_matrix和self.occupation_numbers中
        '''
        # 检查nbo输出文件是否存在，是大写还是小写
        nbo_orb_path_upper = Path(self.filename).with_name(Path(self.filename).name.upper() + ".37")
        nbo_orb_path_lower = Path(f"{self.filename}.37")
        self.nbo_out_file = Path(f"{self.filename}.out")
        if nbo_orb_path_upper.exists():
            self.nbo_orb_file = nbo_orb_path_upper
        elif nbo_orb_path_lower.exists():
            self.nbo_orb_file = nbo_orb_path_lower
        else:
            raise RuntimeError(f"can not find NBO output file for {self.filename}, may be Gaussian NBO calculation did not finish successfully.")

        from ..io.readers import GaussianNBOParser
        self.nbo_parser = GaussianNBOParser(self.nbo_out_file, self.nbo_orb_file, self.mol, debug=self.input_data.debug, spin="alpha")

        if self.input_data.vbsettings.guess == 'pnbo':
            logger.info("Using PNBO orbitals as initial guess.")
            self.orbital_matrix = self.nbo_parser.pnbo_orbital_matrix
        else:
            logger.info("Using NBO orbitals as initial guess.")
            self.orbital_matrix = self.nbo_parser.nbo_orbital_matrix

        # 如果是开壳层系统，除了读取alpha轨道的占据数
        if self.mol.spin > 0:
            logger.info("Detected open-shell system, parsing both alpha and beta NBO occupation numbers...")
            self.nbo_parser_beta = GaussianNBOParser(
                self.nbo_out_file, self.nbo_orb_file, self.mol, debug=self.input_data.debug, spin="beta",
            )

        self.occupation_numbers = self.nbo_parser.occupation_numbers
        self.rectified_occupancy = self.nbo_parser.rectified_occupancy
        self.orbital_atoms = self.nbo_parser.orbital_atoms
    
    def _load_memory_data(self, data: NBOData) -> None:
        """按记录顺序读取系数行。NBO 编号可不连续，不能直接用作矩阵下标。"""
        pnbo = self.input_data.vbsettings.guess == "pnbo"
        matrix = data.pnbo_coefficients if pnbo else data.coefficients
        if matrix is None:
            field = "pnbo_coefficients" if pnbo else "coefficients"
            raise ValueError(f"NBOData.{field} is required for XMI generation.")
        if np.iscomplexobj(matrix):
            raise ValueError("XMI requires real orbital coefficients.")
        self.orbital_matrix = np.asarray(matrix, dtype=float)
        shape = (len(data.orbitals), self.mol.nbf)
        if self.orbital_matrix.shape != shape or not np.isfinite(self.orbital_matrix).all():
            raise ValueError(f"Expected a finite orbital coefficient matrix of shape {shape}.")
        if any(max(orb.connection) > self.mol.natm for orb in data.orbitals):
            raise ValueError("NBO atom index exceeds the number of atoms.")
        self._memory_data = data
        self._rows = {orb.index: row for row, orb in enumerate(data.orbitals)}
        self.orbital_atoms = [orb.connection for orb in data.orbitals]
        self.occupation_numbers = (
            data.occupations if data.occupations is not None
            else np.array([orb.occupancy for orb in data.orbitals], dtype=float)
        )

    def _matrix_rows(self, indices: list[int]) -> list[int]:
        if self._memory_data is not None:
            return [self._rows[i] for i in indices]
        return [i - 1 for i in indices]

    ##### 处理轨道，构造分块（分为occ，vir，act，ina） #####

    def _split_occupied_virtual(self) -> None:
        '''
        内部方法，将轨道矩阵分为占据轨道和虚轨道，分别存储在self.occupation_orbital_matrix和self.virtual_orbital_matrix中，存储occ_indices和vir_indices用于后续切片，存储occ_orb_atom和vir_orb_atom用于后续分析
        '''
        total_elec = self.mol.nelectron
        if self._memory_data is None:
            self.occ_indices = list(range(math.ceil(total_elec / 2)))
        else:
            # 开壳层的 alpha 占据轨道数为 (N + 2S) / 2。
            alpha, remainder = divmod(total_elec + self.mol.spin, 2)
            if remainder or self.mol.spin < 0 or self.mol.spin > total_elec:
                raise ValueError("Inconsistent electron count and spin (2S).")
            self.occ_indices = self._matrix_rows(self._memory_data.occupied)
            if len(self.occ_indices) != alpha:
                raise ValueError(f"Expected {alpha} occupied NBOs, got {len(self.occ_indices)}. "
                                 "Include all inactive occupied orbitals or specify occupied_indices.")
        count = len(self.occ_indices)
        if self.occ_indices == list(range(count)):
            # 文件输入通常按占据、虚轨道顺序存放，保留视图以免复制整个矩阵。
            self.vir_indices = list(range(count, len(self.orbital_matrix)))
            self.occupation_orbital_matrix = self.orbital_matrix[:count]
            self.virtual_orbital_matrix = self.orbital_matrix[count:]
        else:
            occupied = set(self.occ_indices)
            self.vir_indices = [i for i in range(len(self.orbital_matrix)) if i not in occupied]
            self.occupation_orbital_matrix = self.orbital_matrix[self.occ_indices]
            self.virtual_orbital_matrix = self.orbital_matrix[self.vir_indices]
        self.occ_orb_atom = [self.orbital_atoms[i] for i in self.occ_indices]
        self.vir_orb_atom = [self.orbital_atoms[i] for i in self.vir_indices]
        logger.info(f"Total electrons: {total_elec}, Occupied orbitals: {self.occupation_orbital_matrix.shape[0]}, Virtual orbitals: {self.virtual_orbital_matrix.shape[0]}")

    def _sort_occupied_orbitals_by_occupation(self) -> None:
        '''
        内部方法，根据占据数对占据轨道从小到大进行排序，存储在self.occupation_orbital_matrix和self.occupation_numbers中
        '''
        self.sorted_occ_indices = np.argsort(self.occupation_numbers[self.occ_indices])
        self.sorted_occupation_orbital_matrix = self.occupation_orbital_matrix[self.sorted_occ_indices]
        self.sorted_occupation_numbers = self.occupation_numbers[self.occ_indices][self.sorted_occ_indices]
        self.sorted_occ_orb_atom = [
            self.occ_orb_atom[int(i)]
            for i in self.sorted_occ_indices
        ]

    def split_inactive_active_orbitals(self, active_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        '''
        根据活性轨道索引，将占据轨道分为非活性轨道和活性轨道。
        同时保存两部分的轨道矩阵、原子贡献和原始占据轨道索引，便于后续分析。
        Returns:
            tuple (Tuple[np.ndarray, np.ndarray]): (非活性轨道矩阵, 活性轨道矩阵)
        '''
        active_index_set = set(active_indices)
        inactive_indices = [
            idx for idx in self.occ_indices
            if idx not in active_index_set
        ]

        self.active_indices = active_indices
        self.inactive_indices = inactive_indices
        # self.active_orbital_matrix = self.occupation_orbital_matrix[active_indices]
        self.active_orbital_matrix = self.orbital_matrix[active_indices]
        self.inactive_orbital_matrix = self.orbital_matrix[inactive_indices]
        self.active_orb_atom = [
            self.orbital_atoms[idx]
            for idx in active_indices
        ]
        self.inactive_orb_atom = [
            self.orbital_atoms[idx]
            for idx in inactive_indices
        ]
        self.active_occupation_numbers = self.occupation_numbers[active_indices]
        self.inactive_occupation_numbers = self.occupation_numbers[inactive_indices]

        logger.info(
            f"Occupied orbitals: {self.occupation_orbital_matrix.shape[0]}, "
            f"Inactive orbitals: {self.inactive_orbital_matrix.shape[0]}, "
            f"Active orbitals: {self.active_orbital_matrix.shape[0]}"
        )
        if self.input_data.debug:
            logger.debug(f"Inactive orbital indices: {inactive_indices}, occupation numbers: {self.inactive_occupation_numbers}, atom contributions: {self.inactive_orb_atom}")
            logger.debug(f"Active orbital indices: {active_indices}, occupation numbers: {self.active_occupation_numbers}, atom contributions: {self.active_orb_atom}")

        return self.inactive_orbital_matrix, self.active_orbital_matrix

    def set_initial_guess_orbitals(self, orbital_matrix: np.ndarray) -> None:
        """使用同序的外部轨道矩阵替换 inactive 和 active 初猜轨道。"""
        self.inactive_orbital_matrix = orbital_matrix[self.inactive_indices]
        self.active_orbital_matrix = orbital_matrix[self.active_indices]
        expanded_active = sum(len(atoms) for atoms in self.active_orb_atom)
        logger.info(
            "Prepared BLW initial guess: %s inactive orbitals, %s active source orbitals, "
            "%s active orbitals after expansion.",
            self.inactive_orbital_matrix.shape[0],
            self.active_orbital_matrix.shape[0],
            expanded_active,
        )

    ##### 自动选择活性空间 #####

    def _selection_data(self, *, with_contributions: bool = False) -> NBOData:
        """把解析结果交给独立选择器。仅旧的 aoa_bond 模式需要系数贡献。"""
        if self._memory_data is not None:
            data = self._memory_data
            if with_contributions and data.atom_contributions is None:
                atoms = get_orbital_atom_contribution(self.occupation_orbital_matrix, self.mol)
                return replace(data, atom_contributions=dict(zip(data.occupied, atoms, strict=True)))
            return data
        contributions = None
        if with_contributions:
            atoms = get_orbital_atom_contribution(self.occupation_orbital_matrix, self.mol)
            contributions = dict(enumerate(atoms, 1))
        orbitals = self.nbo_parser.nbo_data
        return NBOData(
            orbitals=orbitals,
            occupations=self.occupation_numbers[[orb.index - 1 for orb in orbitals]],
            occupied_indices=[int(i) + 1 for i in self.occ_indices],
            atom_contributions=contributions,
        )

    def _apply_selection(self, result: ActiveSpaceResult, auto_set: bool) -> tuple[int, int, list[int]]:
        """对外使用 NBO 编号，矩阵切片和旧的 Python 方法仍用零基下标。"""
        indices = self._matrix_rows(result.aoi)
        if auto_set:
            self.set_active_space(result.nae, result.nao)
            self.set_active_indices(indices)
        return result.nae, result.nao, indices

    def auto_select_active_space_thre(self, threshold: float = 1.8, auto_set=False) -> tuple[int, int, list[int]]:
        result = select_active_space(self._selection_data(), spin=self.mol.spin, threshold=threshold)
        return self._apply_selection(result, auto_set)

    def auto_select_active_space_by_rethre(self, threshold: float = 1.95, auto_set=False) -> tuple[int, int, list[int]]:
        result = select_active_space(self._selection_data(), spin=self.mol.spin, rethre=threshold)
        return self._apply_selection(result, auto_set)

    def auto_select_active_space_iter(self, auto_set=False, max_threshold=1.96) -> tuple[int, int, list[int]]:
        result = ActiveSpaceSelector(self._selection_data(), self.mol.spin).iterative(max_threshold)
        return self._apply_selection(result, auto_set)

    def auto_select_active_space_default(self, auto_set=False) -> tuple[int, int, list[int]]:
        result = select_active_space(
            self._selection_data(), spin=self.mol.spin, nolp=self.input_data.vbsettings.nolp,
        )
        if not auto_set:
            self.set_active_indices(self._matrix_rows(result.aoi))
        return self._apply_selection(result, auto_set)

    def set_active_space(self, active_electron: int, active_orbital: int) -> None:
        '''
        设置活性空间的轨道数和电子数
        Args:
            active_electron (int): 活性电子数
            active_orbital (int): 活性轨道数
        '''
        self.active_orbital = active_orbital
        self.active_electron = active_electron
        try:
            self._check_active_space()
        except ValueError as e:
            self.active_orbital = None
            self.active_electron = None
            raise e
        logger.info(f"Active space set: {self.active_electron} electrons / {self.active_orbital} orbitals")

    def set_basis_set(self, basis_set: str) -> None:
        '''
        设置基组名称，注意如果NBO计算的基组与这里设置的基组不一致，可能会导致生成的XMVB文件与实际计算不匹配
        Args:
            basis_set (str): 基组名称，例如 'cc-pVDZ'
        '''
        self.basis_set = basis_set

    ##### 获取AOI的方法 #####

    def get_aoi(self, auto_set=False) -> tuple[int, int, list[int]]:
        """沿用输入文件的参数优先级，返回零基轨道下标。"""
        settings = self.input_data.vbsettings
        # 文件工作流沿用旧的阈值启用条件，内存接口与 select_active_space 保持一致。
        minimum = 0 if self._memory_data is not None else 1
        result = select_active_space(
            self._selection_data(with_contributions=bool(settings.aoa_bond)),
            spin=self.mol.spin, nae=self.active_electron, nao=self.active_orbital,
            aoa=settings.aoa, aoa_bond=settings.aoa_bond, aoi=settings.aoi,
            threshold=settings.threshold if settings.threshold > minimum else 0,
            rethre=settings.rethre if settings.rethre > minimum else 0,
            bond_first=settings.bond_first, nolp=settings.nolp,
        )
        return self._apply_selection(result, auto_set)

    def get_active_orbital_indices(self, nae: int, nao: int) -> list[int]:
        result = select_active_space(self._selection_data(), spin=self.mol.spin, nae=nae, nao=nao)
        return self._matrix_rows(result.aoi)

    def get_active_orbital_indices_from_active_atoms(self, active_atom: list[int]) -> list[int]:
        settings = self.input_data.vbsettings
        result = select_active_space(
            self._selection_data(), spin=self.mol.spin, aoa=active_atom,
            bond_first=settings.bond_first, nolp=settings.nolp,
        )
        return self._matrix_rows(result.aoi)

    def get_active_orbital_indices_from_aoa_bond(self, active_atom: list[list[int]]) -> list[int]:
        result = select_active_space(
            self._selection_data(with_contributions=True), spin=self.mol.spin, aoa_bond=active_atom,
        )
        return self._matrix_rows(result.aoi)

    def get_selected_atom_orbital(self, atom_list: List[int]) -> List[Tuple[int, int, np.ndarray]]:
        '''
        获取选定原子的轨道，将会选择最有可能的与这些原子相关的轨道（即在这些原子上有较大贡献的轨道）。
        Args:
            atom_list (List[int]): 选定的原子索引列表（从1开始计数）
        Returns:
            list (List[Tuple[int, int, np.ndarray]]): [选定的轨道索引，轨道占据数，对应的轨道矩阵]组成的列表
        '''
        oac = get_orbital_atom_contribution(self.occupation_orbital_matrix, self.mol)
        target_set = set(atom_list)
        matching_indices = []
        return_list = []
        
        # 查找完全匹配原子列表的分子轨道索引
        for i, atoms in enumerate(oac):
            # 将列表转为集合，忽略顺序（例如 [1, 2] 和 [2, 1] 视为相同）
            if set(atoms) == target_set:
                matching_indices.append(i)
                
        if not matching_indices:
            raise ValueError(f"No orbital found matching atoms: {atom_list}")
        
        for idx in matching_indices:
            orb = self.occupation_orbital_matrix[idx]
            row = self.occ_indices[idx]
            occ = float(self.occupation_numbers[row])
            return_list.append((row, occ, orb))

        return return_list

    def get_as_from_aoi(self, active_indices: list[int]) -> tuple[int, int]:
        """由矩阵下标计算展开后的活性空间大小。"""
        result = ActiveSpaceSelector(self._selection_data(), self.mol.spin).result(
            [self._memory_data.orbitals[i].index if self._memory_data is not None else int(i) + 1
             for i in active_indices], "aoi",
        )
        return result.nae, result.nao

    def set_active_indices(self, active_indices: List[int]) -> None:
        '''
        设置活性轨道的索引（注意是从0开始计数）
        Args:
            active_indices (List[int]): 活性轨道的索引列表
        '''
        self.active_indices = active_indices

    ##### 可以放到辅助函数那里去 #####

    def get_atom_sliced_orbital(self, orbital: np.ndarray, atom_index: int) -> np.ndarray:
        '''
        将轨道向量中除指定原子外的其他基函数系数清零（制作单原子 VB 定域初猜）
        Args:
            orbital (np.ndarray): 一维轨道向量
            atom_index (int): 原子序号 (从1开始计)
        Returns:
            ndarray (np.ndarray): 切片截断后的新轨道向量
        '''
        new_orb = np.zeros_like(orbital)
        # atom_index 是从 1 开始的，所以对应 slices 需要减 1 获取其起止基函数索引 a0, a1
        a0, a1 = self.mol.atom_ao_slices[atom_index - 1]
        new_orb[a0:a1] = orbital[a0:a1]
        return new_orb
    
    ##### 生成XMVB文本的函数 #####

    def get_orb_section_inactive(self, atom_list: List[List[int]]) -> Tuple[str, str]:
        '''
        获取 XMVB .xmi 文件中的 $orb 部分文本，适合非活性部分
        Args:
            atom_list (List[List[int]]): 轨道原子贡献列表，例如 [[1,2], [2,3], [4]] 表示第一个轨道由1,2号原子贡献，第二个轨道由2,3号原子贡献，第三个轨道由4号原子贡献
        Returns:
            tuple (Tuple[str, str]): $orb 部分文本，前端为头文本，后端为轨道文本
        '''
        # 将orb部分文本格式化为XMVB需要的格式
        # 获得非活性部分文本
        head_text = ' '.join(str(len(i)) for i in atom_list)
        orb_text = ''
        for orb_atom in atom_list:
            orb_text += f'{" ".join(str(i) for i in orb_atom)}\n'
        orb_tuple = (head_text,orb_text)
        return orb_tuple

    def get_orb_section_active(self, atom_list: List[int]) -> Tuple[str, str]:
        '''
        获取 XMVB .xmi 文件中的 $orb 部分文本，活性部分
        Args:
            atom_list (List[int]): 轨道原子贡献列表，例如 [1,2,3,4] 表示轨道由1,2,3,4号原子贡献
        Returns:
            tuple (Tuple[str, str]): $orb 部分文本，前端为头文本，后端为轨道文本
        '''
        # 将orb部分文本格式化为XMVB需要的格式
        # 获得活性部分文本
        head_text = f'1*{self.active_orbital}'
        orb_atom_list = []
        for orb_atom in atom_list:
            orb_atom_list.append(orb_atom)
        
        # 在活性轨道的第一行添加注释，标明活性轨道开始
        orb_atom_list[0] = f"{orb_atom_list[0]}   # active orbital start here"

        orb_text = '\n'.join(str(i) for i in orb_atom_list) + '\n'
        orb_tuple = (head_text,orb_text)
        return orb_tuple

    def get_orb_section_total(self, active_order: List[int]) -> str:
        '''
        获取 XMVB .xmi 文件中的 $orb 部分文本，包含非活性和活性轨道
        Args:
            active_order (List[int]): 活性原子顺序列表，例如 [1,2,3,4] 表示活性轨道由1,2,3,4号原子贡献
        Returns:
            str (str): $orb 部分文本
        '''
        inactive_head, inactive_text = self.get_orb_section_inactive(self.inactive_orb_atom)
        active_head, active_text = self.get_orb_section_active(active_order)
        active_text = active_text.strip("\n")  # 去掉活性部分文本末尾的换行，避免和非活性部分之间多出空行
        orb_number_text = f'{inactive_head} {active_head}'
        orb_text = f'{orb_number_text}\n{inactive_text}{active_text}'
        return orb_text

    def get_init_guess_inactive(self, orbital_matrix: np.ndarray) -> Tuple[str, str]:
        '''
        获取 XMVB .xmi 文件中的 $gus 文本，适合非活性轨道
        Args:
            orbital_matrix (np.ndarray): 二维轨道矩阵
        Returns:
            tuple (Tuple[str, str]): $gus 部分文本，前端为头文本，后端为轨道文本
        '''
        head_text = (' ' + str(orbital_matrix.shape[1])) * orbital_matrix.shape[0]
        orb_text = ''
        for i, orb in enumerate(orbital_matrix):
            orb_text += f'# ORBITAL        {i+1}  NAO =    {len(orb)}\n'
            orb_text += make_xmvb_format_text(orb, per_line=4)
            orb_text += '\n'
        return (head_text, orb_text)
    
    def get_init_guess_active(self, orbital_matrix: np.ndarray, atom_list: List[List[int]], atom_order_list: Optional[List[int]]=None) -> Tuple[str, str]:
        '''
        获取 XMVB .xmi 文件中的 $gus 文本，适合活性轨道
        Args:
            orbital_matrix (np.ndarray): 二维轨道矩阵
            atom_list (List[int]): 活性原子列表
            atom_order_list (Optional[List[int]]): 原子顺序列表
        Returns:
            tuple (Tuple[str, str]): $gus 部分文本，前端为头文本，后端为轨道文本
        '''
        # 生成活性原子：活性轨道的映射关系
        # 使用列表而不是字典，允许同一个原子对应多个活性轨道
        # Tuple 的第一个元素是原子编号（1开始），第二个元素是对应的轨道矩阵
        atom_orb_items: List[Tuple[int, np.ndarray]] = []
        for orb, oac_item in zip(orbital_matrix, atom_list):
            # 根据轨道数量看需要复制多少份，同时计算活性轨道数量
            for j in oac_item:
                if self.input_data.vbsettings.atom_slice:
                    new_orb = self.get_atom_sliced_orbital(orb, j)
                    atom_orb_items.append((j, new_orb))
                else:
                    atom_orb_items.append((j, orb))
        
        if len(atom_orb_items) != self.active_orbital:
            raise ValueError(f"Calculated active orbital count ({len(atom_orb_items)}) does not match expected active orbital count ({self.active_orbital}). Check active space settings.")
        
        # 根据输入参数重新排序
        if atom_order_list:
            ordered_atom_orb_items: List[Tuple[int, np.ndarray]] = []
            for atom in atom_order_list:
                for i, item in enumerate(atom_orb_items):
                    if item[0] == atom:
                        ordered_atom_orb_items.append(atom_orb_items.pop(i))
                        break
            atom_orb_items = ordered_atom_orb_items

        head_text = (' ' + str(orbital_matrix.shape[1])) * len(atom_orb_items)
        orb_text = ''
        # 26/3/19 已经完成支持（7，8）这样的活性空间了
        for i, (atom, orb) in enumerate(atom_orb_items):
            orb_text += f'# ACTIVE ORBITAL        {i+1}  NAO =    {len(orb)} Localization in atom {atom}{self.mol.symbols[atom-1]}\n'
            orb_text += make_xmvb_format_text(orb, per_line=4)
            orb_text += '\n'
        return (head_text, orb_text)

    def get_init_guess_total(self, active_order: List[int]) -> Tuple[str, str]:
        '''
        获取 XMVB .xmi 文件中的 $gus 文本，包含非活性和活性轨道
        Args:
            active_order (List[int]): 活性原子顺序列表
        Returns:
            tuple (Tuple[str, str]): $gus 部分文本，前端为头文本，后端为轨道文本
        '''
        inact_head, inact_guess = self.get_init_guess_inactive(self.inactive_orbital_matrix)
        act_head, act_guess = self.get_init_guess_active(self.active_orbital_matrix, self.active_orb_atom, active_order)
        # 拼装初猜文本
        init_guess_text = (
            inact_head + act_head + '\n' +
            inact_guess +
            act_guess.strip("\n")
        )
        return init_guess_text

    def get_active_orb_atom_order(self, atom_list: List[List[int]]) -> List[int]:
        '''
        根据 active_order 设置生成活性 $orb 行使用的原子顺序。
        Args:
            atom_list (List[List[int]]): 活性轨道原子贡献列表。
        Returns:
            List[int]: 原子的顺序；None 表示不排序。
        '''
        orb_atom_list = [atom for orb_atom in atom_list for atom in orb_atom]
        active_order = self.input_data.vbsettings.active_order

        if self.input_data.vbsettings.aoa and active_order == 'aoa':
            return list(self.input_data.vbsettings.aoa)
        if active_order == 'seq':
            return sorted(orb_atom_list)
        if active_order == 'rumer':
            logger.info(f"Active order setting is 'rumer', determining active orbital atom order based on Rumer graph...")
            return self.get_rumer_order(orb_atom_list)
        return orb_atom_list
    
    def get_rumer_order(self, active_atoms: List[int]) -> List[int]:
        '''
        获得Rumer图的原子顺序，输入为活性原子列表，输出为按照Rumer图顺序排列的活性原子列表
        Args:
            active_atoms (List[int]): 活性原子索引列表（从1开始计数）
        Returns:
            List[int]: 按照Rumer图顺序排列的活性原子索引列表（从1开始计数）
        '''
        from ..utils.rumer_active_graph import (
            infer_active_atom_order,
            print_order_process_en,
            write_active_graph_topology_svg,
        )
        log_subroutine("Entry Rumer Active Graph")

        num_atoms = self.mol.natm
        xyz_block = f"{num_atoms}\n\n{self.geometry_text}"
        CHARGE = self.input_data.charge
        HIDE_HYDROGENS = False
        result = infer_active_atom_order(
            xyz_block,
            active_atoms,
            charge=CHARGE,
            hide_hydrogens=HIDE_HYDROGENS,
        )
        if self.input_data.vbsettings.draw_rumer:
            svg_file = write_active_graph_topology_svg(result, Path.cwd(), f'{self.origin_filename}_rumer_graph.svg')
            logger.info(f"Active graph topology SVG: {svg_file.resolve()}")
        logger.info(f"Rumer Active Graph: Final order(atom indices): {result.final_order}")
        if self.input_data.debug:
            logger.debug(f"Rumer Active Graph: Detailed order inference process:")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                print_order_process_en(result)
            order_process = buffer.getvalue().rstrip()
            if order_process:
                logger.debug(order_process)
        return result.final_order

    ##### 最终生成XMVB输入文件所需数据的函数 #####

    def get_xmidata(self, method_override: Optional[str] = None) -> 'XMIData':
        vbsetting = self.input_data.vbsettings
        method = (method_override or self.input_data.method).lower()
        from ..utils.xmi import resolve_xmi_iscf, resolve_xmi_stage_iscf
        iscf = resolve_xmi_iscf(vbsetting.xmitype, vbsetting.iscf)
        stru_type = vbsetting.stru
        nae, nao = self.active_electron, self.active_orbital

        logger.info(f"Preparing to generate XMVB input data with method={method}, nae={nae}, nao={nao}...")
        if method == 'blw':
            # BLW方法，本质是2e1o的VBSCF
            nae = 2
            nao = 1
            stru_type = 'full'
            method = 'vbscf'

            # 获取orb部分
            inactive_head, inactive_text = self.get_orb_section_inactive(self.occ_orb_atom)
            inactive_text = inactive_text.strip("\n")
            orb_number_text = f'{inactive_head}'
            orb_section = f'{orb_number_text}\n{inactive_text}'

            inact_head, inact_guess = self.get_init_guess_inactive(self.occupation_orbital_matrix)
            # 拼装初猜文本
            init_guess_section = (
                inact_head + '\n' +
                inact_guess.strip("\n")
            )

        else:
            # 检查方法设置，如果是LAM-DFVB或BOVB，强制调整相关参数
            if method == 'lam-dfvb':
                logger.info("LAM-DFVB method detected, currently only BLYP functional is available.")
                method = 'lam-dfvb=blyp'
            if method == 'bovb':
                iscf = resolve_xmi_stage_iscf(vbsetting.xmitype, iscf, 2)
                logger.info(f"BOVB method detected, using iscf={iscf}.")

            # 获得active_order
            active_order = self.get_active_orb_atom_order(self.active_orb_atom)
            # 获取orb部分
            orb_section = self.get_orb_section_total(active_order)
            # 获取初猜部分
            init_guess_section = self.get_init_guess_total(active_order)

            stru_type = vbsetting.stru
            if stru_type == 'default':
                if self.active_orbital > 8:
                    stru_type = 'cov'
                else:
                    stru_type = 'full'

        # 生成XMIData对象
        from ..io.writers import XMIData
        xmidata = XMIData(
            molecule_name=self.origin_filename,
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
            orb='hao' if (method_override or self.input_data.method).lower() == 'blw' else vbsetting.orb,
        )
        return xmidata
