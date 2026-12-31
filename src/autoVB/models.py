"""公共数据模型与参数校验，不依赖主工作流和命令行入口。"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .active_space.models import ActiveSpaceResult as ActiveSpaceResult, NBOData as NBOData
from .io.logging_config import get_logger
from .utils.orbital_modes import ORB_MODES
from .utils.xmi import resolve_xmi_iscf

logger = get_logger(__name__)

@dataclass
class MolecularData:
    """NBO 分析需要的分子数据。坐标单位为埃，spin 为 2S，原子和 AO 从零编号。"""

    symbols: list[str]
    coordinates: np.ndarray
    charge: int
    spin: int
    nelectron: int
    # 原子编号、原子标签、壳层和分量，例如 (0, "C", "3d", "xx")。
    ao_labels: list[tuple[int, str, str, str]]
    # 每个原子对应的 AO 半开区间 [start, end)。
    atom_ao_slices: list[tuple[int, int]]

    def __post_init__(self) -> None:
        self.coordinates = np.asarray(self.coordinates, dtype=float)
        if self.coordinates.shape != (self.natm, 3) or len(self.atom_ao_slices) != self.natm:
            raise ValueError("Each atom requires three coordinates and one AO slice.")
        offset = 0
        for atom, (start, end) in enumerate(self.atom_ao_slices):
            if start != offset or not start <= end <= self.nbf:
                raise ValueError("Atom AO slices must be contiguous and within the AO range.")
            if any(label[0] != atom for label in self.ao_labels[start:end]):
                raise ValueError("AO labels disagree with the atom AO slices.")
            offset = end
        if offset != self.nbf:
            raise ValueError("Atom AO slices must cover all AO labels.")

    @property
    def natm(self) -> int:
        return len(self.symbols)

    @property
    def nbf(self) -> int:
        return len(self.ao_labels)

    def to_xyz(self) -> str:
        """生成不含原子数和标题的 XMVB 坐标块。"""
        return "\n".join(
            f"{sym:2s}  {x:12.9f}  {y:12.9f}  {z:12.9f}"
            for sym, (x, y, z) in zip(self.symbols, self.coordinates, strict=True)
        )


@dataclass
class VBSettings:
    '''
    设置VB计算的相关参数，如活性空间选择、重排序选项、原子切片选项等
    '''
    nae: int = 0
    nao: int = 0
    aoa: list[int] = field(default_factory=list) # 活性原子列表 active orbital atoms，例如 [1, 2, 3, 4] 表示活性的原子共有4个，索引从1开始计数
    aoa_bond: list[list[int]] = field(default_factory=list) # 旧的活性原子列表，包含每个轨道对应的原子，例如 [[1, 2], [2, 3], [3, 4]] 表示第一个轨道对应原子1和2，第二个轨道对应原子2和3，第三个轨道对应原子3和4
    aoi: list[int] = field(default_factory=list) # 活性轨道列表 active orbital indices，例如 [1, 2, 3] 表示活性的nbo轨道共有3个，索引从1开始计数
    inte: str = "libcint"
    iscf: Optional[int] = None  # 用 None 区分未指定与显式设置 iscf=5。
    atom_slice: bool = False
    bond_first: bool = False
    nolp: bool = False
    threshold: float = 0
    rethre: float = 0
    stru: str = "default"
    sort: bool = False
    novb: bool = False
    bovb_stream: bool = False
    nogvb: bool = False
    nojson: bool = False
    guess: str = "nbo"
    active_order: str = "default"
    nbo_file: Optional[Path] = None
    xmo2svg: Optional[str] = None
    svgweight: str = "both"
    svgbaseline: int = 0
    hide_svg_labels: bool = False
    draw_rumer: bool = False
    nbo: str = 'hf' # nbo计算方法，默认为hf，可以设为b3lyp等
    xmitype: str = "4"
    orb: str = "hao"

    def __post_init__(self) -> None:
        if self.iscf is None:
            self.iscf = 8 if self.xmitype == "open" else 5

    def validate(self) -> None:
        """
        验证 VBSettings 各字段的合法性，发现非法值则抛出 ValueError。
        """
        self.iscf = resolve_xmi_iscf(self.xmitype, self.iscf)
        self.orb = self.orb.strip().lower()
        if self.orb not in ORB_MODES:
            raise ValueError("orb must be 'hao', 'mixed', 'oeo', or 'oeo_direct'")
        if self.orb == "oeo_direct" and not self.atom_slice:
            logger.info("orb=oeo_direct enables atom_slice for localized active-orbital initial guesses.")
            self.atom_slice = True
        if self.nae < 0:
            raise ValueError("VBSettings: 'nae' must be >= 0")
        if self.nao < 0:
            raise ValueError("VBSettings: 'nao' must be >= 0")

        # threshold 检查
        try:
            self.threshold = float(self.threshold)
        except Exception:
            raise ValueError("VBSettings: 'threshold' must be a number")
        if self.threshold < 0:
            raise ValueError("VBSettings: 'threshold' must be >= 0")

        # aoa 和 aoa_bond 不能同时设置
        if self.aoa and self.aoa_bond:
            raise ValueError("VBSettings: 'aoa' and 'aoa_bond' cannot both be set")

        # bond_first 是 aoa 的子选项，如果 bond_first=True 则必须设置 aoa
        if self.bond_first and not self.aoa:
            raise ValueError("VBSettings: 'bond_first' is a sub-option of 'aoa', it requires 'aoa' to be set")

        # guess参数可选值：nbo, pnbo, gvb, blw
        if self.guess not in ("nbo", "pnbo", "gvb", "blw"):
            raise ValueError("VBSettings: 'guess' must be 'nbo', 'pnbo', 'gvb', or 'blw'")

        if self.xmo2svg is not None:
            self.xmo2svg = self.xmo2svg.strip().lower()
            if self.xmo2svg not in (
                "rdkit",
                "pca",
                "optimized3d",
                "contact",
            ):
                raise ValueError(
                    "VBSettings: 'xmo2svg' must be 'rdkit', 'pca', "
                    "'optimized3d', 'contact', or None"
                )

        self.svgweight = self.svgweight.strip().lower()
        if self.svgweight not in ("cc", "lowdin", "inverse", "renormalized", "both"):
            raise ValueError(
                "VBSettings: 'svgweight' must be 'cc', 'lowdin', 'inverse', "
                "'renormalized', or 'both'"
            )

        if self.svgbaseline < 0:
            raise ValueError("VBSettings: 'svgbaseline' must be >= 0")

        # acitve_order的动态默认值：如果有aoa，则默认按照aoa顺序，否则设为rumer
        if self.active_order == "default":
            if self.aoa:
                self.active_order = "aoa"
            else:
                self.active_order = "rumer"
        # active_order参数可选值：rumer, none, seq, aoa
        if self.active_order not in ("rumer", "none", "seq", "aoa"):
            raise ValueError("VBSettings: 'active_order' must be 'rumer', 'none', 'seq', or 'aoa'")
        if not self.aoa and self.active_order == "aoa":
            raise ValueError("VBSettings: 'active_order' set to 'aoa' requires 'aoa' to be set")

        self.validate_stru()
        self.validate_nbo_file()

    def validate_stru(self) -> None:
        # stru 检查：合法值为 'full', 'cov', 或 'ion(...)'
        if not isinstance(self.stru, str):
            raise ValueError("VBSettings: 'stru' must be a string")

        s = self.stru.strip().lower()
        if s in ("full", "cov", 'default'):
            return
        # ion(...) 格式校验，括号内可以是逗号分隔的整数列表或用短横连接的两个整数范围
        m = re.fullmatch(r"ion\(([^)]*)\)", s)
        if not m:
            raise ValueError("VBSettings: 'stru' must be 'full', 'cov' or 'ion(...)' with proper contents")

        inner = m.group(1).strip()
        if inner == "":
            raise ValueError("VBSettings: 'ion(...)' must contain indices or a range, e.g. ion(0,1,3) or ion(0-3)")

        # 检查是否是逗号分隔的整数列表
        if re.fullmatch(r"\s*\d+(\s*,\s*\d+)*\s*", inner):
            return

        # 或者是范围 a-b（两个整数，a<=b）
        m2 = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", inner)
        if m2:
            a = int(m2.group(1))
            b = int(m2.group(2))
            if a > b:
                raise ValueError("VBSettings: 'ion(a-b)' requires a <= b")
            return

        raise ValueError("VBSettings: invalid contents for ion(...). Use comma-separated integers or a single range a-b.")

    def validate_nbo_file(self) -> None:
        if self.nbo_file is not None:
            self.nbo_file = Path(self.nbo_file)
            # 检查文件是否存在
            if not self.nbo_file.is_file():
                raise ValueError(f"VBSettings: 'nbo_file' {self.nbo_file} does not exist or is not a file")

@dataclass
class XMIPassthrough:
    '''
    存储从输入 .xmi 中透传到输出 .xmi 的附加信息
    '''
    ctrl_extra_lines: list[str] = field(default_factory=list)
    str_section_text: Optional[str] = None
    vb_extra_lines: list[str] = field(default_factory=list)
    ctrl_raw_blocks: list[str] = field(default_factory=list)

@dataclass
class autoVBInputData:
    '''
    定义输入数据结构，包含方法、基组、分子结构、计算参数等
    '''
    title: str
    filepath: Path
    filename: str
    method: str
    basis: str
    geometry: str
    charge: int = 0
    spin: int = 1
    mem: str = "4GB"
    nproc: int = 1
    debug: bool = False
    vbsettings: VBSettings = field(default_factory=VBSettings)
    xmi_passthrough: XMIPassthrough = field(default_factory=XMIPassthrough)

@dataclass
class OrbitalData:
    '''
    定义轨道数据结构，包含轨道矩阵、原子标签等
    填充该信息即可作为生成 .xmi 的数据
    '''
    index: int
    orbital_matrix: np.ndarray
    atoms: list[int]
    occupation_numbers: float
