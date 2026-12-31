import subprocess
import os
import shlex
import numpy as np
import datetime
from pathlib import Path

from dataclasses import replace
from typing import TYPE_CHECKING

from .utils.utils import (
    find_executable_in_env,
    find_tool,
)
from .io.logging_config import get_logger
from .utils.xmi import resolve_xmi_stage_iscf
from .utils.orbital_modes import without_orbital_options
from .models import OrbitalData, VBSettings, XMIPassthrough, autoVBInputData
from .nbo.nbo import XMVBNBO

from mokit.lib.gaussian import load_mol_from_fch
from pyscf import gto

if TYPE_CHECKING:
    from .io.readers import NBOOrbital
    from .io.writers import XMIData
    from .io.xmo_output_parser import XmoParsedData


logger = get_logger(__name__)

def log_subroutine(message: str) -> None:
    """用 logger 输出 autoVB 子流程分隔信息。"""
    logger.info("=" * 40)
    logger.info(message)
    logger.info("=" * 40)

class autoVBMain:
    """
    autoVBMain类负责整个流程，包括检查环境、生成Gaussian NBO输入文件、从NBO输出中提取轨道信息、选择活性空间、以及最终生成XMVB输入文件。
    """

    def __init__(self, input_data: autoVBInputData):
        self.input_data = input_data
        filename = self.input_data.filename
        self.nbo_gjf_name = f"{filename}_nbo"
        self.automr_gvb_name = f"{filename}_gvb"
        self.xmi_name = f"{filename}_vb"
        self.bovb_name = f"{filename}_bovb"
        self.blw_name = f"{filename}_blw"
        self._check_environment()

    def _use_bovb_stream(self) -> bool:
        return (
            self.input_data.method.lower() == 'bovb'
            and self.input_data.vbsettings.bovb_stream
            and not self.input_data.vbsettings.novb
        )

    def _check_environment(self):
        # 检查各种环境变量，但不是每个软件都需要的
        self._check_gaussian_env()
        self._check_formchk_env()
        self._check_xmvb_env()
        self._check_automr_env()
        self._check_gamess_env()

    def _check_gaussian_env(self):
        self.gaussian_exe = find_executable_in_env()
        logger.info(f"find Gaussian execution: {self.gaussian_exe}")

    def _check_formchk_env(self):
        # 检查 formchk
        self.formchk_exe = find_tool("formchk")
        logger.info(f"find formchk execution: {self.formchk_exe}")

    def _check_xmvb_env(self):
        if self.input_data.vbsettings.xmitype == 'open':
            self.xmvb_exe = find_tool(os.environ.get("AUTOVB_XMVB_CPP_EXE") or "xmvb-cpp.exe")
        else:
            self.xmvb_exe = find_tool("xmvb")
        logger.info(f"find XMVB execution: {self.xmvb_exe}")

    def _check_automr_env(self):
        self.automr_exe = find_tool("automr")
        logger.info(f"find MOKIT automr execution: {self.automr_exe}")

    def _check_gamess_env(self):
        # GAMESS的环境变量检查比较特殊，优先检查GMS环境变量，如果存在则直接使用；如果不存在，则尝试在系统路径中寻找rungms工具
        gms_env = os.environ.get("GMS")
        if gms_env:
            gms_path = Path(gms_env).expanduser()
            if gms_path.exists() and os.access(gms_path, os.X_OK):
                self.gamess_exe = str(gms_path)
                os.environ["GMS"] = self.gamess_exe
                logger.info(f"find GAMESS execution from GMS: {self.gamess_exe}")
                return
            gms_tool = find_tool(gms_env)
            if gms_tool:
                self.gamess_exe = gms_tool
                os.environ["GMS"] = self.gamess_exe
                logger.info(f"find GAMESS execution from GMS: {self.gamess_exe}")
                return

        self.gamess_exe = find_tool("rungms")
        logger.info(f"find GAMESS execution: {self.gamess_exe}")

    def read_nbo(self) -> 'XMVBNBO':
        '''
        读取NBO计算结果，从Gaussian的.fch文件中加载分子信息。
        '''
        from .io.writers import write_xmi_file
        fchname = Path(f"{self.nbo_gjf_name}.fch")
        mol = load_mol_from_fch(fchname)
        basis = self.input_data.basis

        wxp = XMVBNBO(self.nbo_gjf_name, mol, self.input_data)
        wxp.set_basis_set(basis)
        return wxp

    def generate_gjf_from_geo(self):
        basis = self.input_data.basis
        charge = self.input_data.charge
        spin = self.input_data.spin
        method = self.input_data.vbsettings.nbo
        # 电子数
        if spin == 1:
            pass
        elif spin % 2 == 0:
            pass
        elif spin > 1 and spin % 2 == 1:
            spin = 1
            logger.info(f"Spin multiplicity {self.input_data.spin} is odd and greater than 1, use R {method} not U{method} for NBO calculation.")
        mol = gto.M(
            atom=self.input_data.geometry,
            basis=basis,
            charge=charge,
            spin=spin - 1,  # Gaussian的自旋多重度是2S+1，而pyscf的spin是2S
        )
        from .io.writers import write_gjf_nbo_file
        write_gjf_nbo_file(mol, self.nbo_gjf_name, method=method, mem=self.input_data.mem, nproc=self.input_data.nproc)
        logger.info(f"Wrote Gaussian NBO input file to {self.nbo_gjf_name}.gjf with basis {basis}, charge {charge}, spin {spin}")

    def generate_automr_gvb(self):
        basis = self.input_data.basis
        charge = self.input_data.charge
        spin = self.input_data.spin
        mol = gto.M(
            atom=self.input_data.geometry,
            basis=basis,
            charge=charge,
            spin=spin - 1,  # Gaussian的自旋多重度是2S+1，而pyscf的spin是2S
        )
        from .io.writers import write_automr
        write_automr(
            mol,
            self.automr_gvb_name,
            method='GVB',
            mem=self.input_data.mem,
            nproc=self.input_data.nproc,
            # mokit_keywords="ist=1"
        )
        logger.info(f"Wrote MOKIT automr GVB input file to {self.automr_gvb_name}.gjf with basis {basis}, charge {charge}, spin {spin}")

    def generate_nbo_to_xmi(self):
        '''
        将Gaussian NBO计算的结果转换为XMVB输入文件，核心步骤包括：
        1. 从Gaussian的.fch文件中加载分子信息。
        2. 根据VBSettings中的参数设置，选择活性空间（NAE/NAO或基于原子选择活性轨道）。
        3. 使用XMVBNBO类处理NBO输出，进行轨道重排序和切片（如果需要）。
        4. 将处理后的轨道信息写入.xmi文件，供XMVB使用。
        '''
        wxp = self.wxp
        method = self.input_data.method.lower()

        if method == 'blw':
            log_subroutine("Entry BLW Method")
            logger.info("BLW method detected, no active space will be set.")
            xmi_path = Path(f"{self.blw_name}.xmi")
            xmidata = wxp.get_xmidata()

        else:
            log_subroutine(f"Entry auto active space selection")
            nae, nao, active_indices = wxp.get_aoi(auto_set=True)
            wxp.split_inactive_active_orbitals(active_indices)
            if self.input_data.vbsettings.guess == 'blw':
                logger.info("Using converged BLW orbitals as the final VB initial guess.")
                wxp.set_initial_guess_orbitals(self.blw_orbital_matrix)
            xmi_path = Path(f"{self.xmi_name}.xmi")
            log_subroutine(f"Entry write .xmi file")
            xmidata = wxp.get_xmidata()

        if self._use_bovb_stream():
            xmidata.method = 'vbscf'
            xmidata.iscf = resolve_xmi_stage_iscf(xmidata.xmitype, xmidata.iscf, 5)
        
        xmi_path = self._write_vb_input(xmi_path, xmidata)
        logger.info(f"Generated XMVB input file {xmi_path} successfully.")

    def generate_blw_to_xmi(self):
        """使用全部占据 NBO 轨道生成 BLW 初猜计算输入。"""
        from .io.writers import write_xmi_file

        xmi_path = Path(f"{self.blw_name}.xmi")
        xmidata = self.wxp.get_xmidata(method_override='blw')
        xmidata.iscf = resolve_xmi_stage_iscf(xmidata.xmitype, xmidata.iscf, 5)
        write_xmi_file(xmi_path, xmidata, self.input_data.xmi_passthrough)
        logger.info(f"Generated BLW initial-guess input file {xmi_path} successfully with iscf={xmidata.iscf}.")

    def read_blw_orbitals(self) -> np.ndarray:
        """读取收敛的 BLW 轨道，并保持原始 NBO 占据轨道顺序。"""
        from .io.readers import read_xmvb_orbital_matrix

        orb_path = Path(f"{self.blw_name}.orb")
        n_orbitals = self.wxp.occupation_orbital_matrix.shape[0]
        n_basis = self.wxp.orbital_matrix.shape[1]
        return read_xmvb_orbital_matrix(orb_path, n_orbitals, n_basis)

    def generate_gvb_to_xmi(self):
        from .gvb.gvb import XMVBGVB
        wxp = self.wxp
        fch = self.get_gvb_filename()
        xg = XMVBGVB(fch, self.input_data, orbital_atoms=wxp.occ_orb_atom)
        xg.set_basis_set(self.input_data.basis)
        xmi_path = Path(f"{self.xmi_name}.xmi")
        xmidata = xg.get_xmidata()
        if self._use_bovb_stream():
            xmidata.method = 'vbscf'
            xmidata.iscf = resolve_xmi_stage_iscf(xmidata.xmitype, xmidata.iscf, 5)
        xmi_path = self._write_vb_input(xmi_path, xmidata)
        logger.info(f"Generated XMVB input file {xmi_path} successfully from GVB orbitals.")

    def _write_vb_input(self, path: Path, data: 'XMIData') -> Path:
        """Write a direct input or prepare the HAO precursor to an OEO job."""
        from .io.writers import write_xmi_file

        mode = self.input_data.vbsettings.orb
        data = replace(data, orb=mode)
        passthrough = self.input_data.xmi_passthrough
        if mode == 'oeo':
            self._oeo_target_path = path
            self._oeo_target_data = data
            path = path.with_name(f"{path.stem}_hao.xmi")
            data = replace(data, orb='hao', method='vbscf',
                           iscf=resolve_xmi_stage_iscf(data.xmitype, data.iscf, 5))
            passthrough = replace(passthrough, ctrl_extra_lines=without_orbital_options(
                passthrough.ctrl_extra_lines)) if passthrough is not None else None
        write_xmi_file(path, data, passthrough)
        return path

    def run_oeo_preparation(self) -> Path:
        """Run HAO-VBSCF once and pass its orbital coefficients to the OEO job."""
        from .io.writers import write_xmi_file

        path = self._oeo_target_path
        hao_path = path.with_name(f"{path.stem}_hao.xmi")
        log_subroutine("Entry HAO to OEO Initial Guess Calculation")
        self.timed_call('run_xmvb_hao', self.run_xmvb, str(hao_path.with_suffix('')))
        parsed = self.timed_call('parser_xmo_hao', self.parser_xmo,
                                 hao_path.with_suffix('.xmo'), 'vbscf')
        if parsed is not None and parsed.converged is False:
            raise RuntimeError(f"HAO calculation did not converge: {hao_path.with_suffix('.xmo')}")
        data = replace(self._oeo_target_data,
                       init_guess_section=hao_path.with_suffix('.orb').read_text())
        write_xmi_file(path, data, self.input_data.xmi_passthrough)
        logger.info("Prepared OEO input %s using the converged HAO orbitals.", path)
        return path

    def run_subprocess_command(self, command: str, success_message: str, error_message: str):
        logger.info(f"Running command: {command}")
        proc_return = subprocess.run(command, shell=True, check=False)
        if proc_return.returncode != 0:
            logger.error(f"{error_message} with return code {proc_return.returncode}. Check error output for details.")
            raise RuntimeError(error_message)
        else:
            logger.info(f"{success_message}")

    def run_gaussian(self, input_name: str):
        gaussian_cmd = f"{self.gaussian_exe} < {input_name}.gjf 1>{input_name}.out 2>{input_name}.err"
        self.run_subprocess_command(gaussian_cmd, f"Gaussian execution completed successfully for {input_name}.gjf.", f"Gaussian execution failed for {input_name}.gjf, check {input_name}.err and {input_name}.out for details.")

    def run_formchk(self, input_name: str):
        formchk_cmd = f"{self.formchk_exe} {input_name}.chk {input_name}.fch"
        self.run_subprocess_command(formchk_cmd, f"formchk execution completed successfully for {input_name}.chk.", f"formchk execution failed for {input_name}.chk, may be Gaussian calculation failed.")

    def run_automr_gvb(self):
        automr_cmd = f"{self.automr_exe} {self.automr_gvb_name}.gjf 1>{self.automr_gvb_name}.out 2>{self.automr_gvb_name}.err"
        self.run_subprocess_command(automr_cmd, f"MOKIT automr GVB execution completed successfully for {self.automr_gvb_name}.gjf.", f"MOKIT automr GVB execution failed for {self.automr_gvb_name}.gjf, check {self.automr_gvb_name}.out and {self.automr_gvb_name}.err for details.")

    def run_xmvb(self, filename: str | None = None):
        if filename is None:
            if self.input_data.method.lower() == 'blw':
                filename = self.blw_name
            else:
                filename = self.xmi_name
        executable = shlex.quote(str(self.xmvb_exe))
        input_path = shlex.quote(f"{filename}.xmi")
        if self.input_data.vbsettings.xmitype == 'open':
            threads = shlex.quote(str(self.input_data.nproc))
            xmvb_cmd = f"OMP_NUM_THREADS={threads} {executable} {input_path}"
        else:
            threads = shlex.quote(str(self.input_data.nproc))
            xmvb_cmd = f"{executable} -n {threads} {input_path}"
        xmvb_cmd += f" 1> {shlex.quote(f'{filename}.xmo')} 2> {shlex.quote(f'{filename}.err')}"
        self.run_subprocess_command(xmvb_cmd, f"XMVB execution completed successfully for {filename}.xmi.", f"XMVB execution failed for {filename}.xmi, check {filename}.xmo for details.")

    def get_gvb_filename(self) -> Path:
        automr_out = Path(f"{self.automr_gvb_name}.out")
        line = next(line for line in automr_out.read_text(errors='ignore').splitlines() if line.strip().startswith("$$GMS"))
        gvb_stem = Path(line.split()[1]).stem
        return Path(f"{gvb_stem}_s.fch")

    def draw_xmo2svg(
        self,
        xmo_file: Path,
        projection: str,
        hide_svg_labels: bool = False,
        weight_table: str = "both",
        svgbaseline: int = 0,
    ):
        """调用 xmo2svg，按指定三维或二维排布方式生成 SVG。"""
        from .vbkit.xmo2svg import xmo2svg_file
        from .vbkit.xmo2svg import xmo2svg_report_lines

        result = xmo2svg_file(
            xmo_file,
            projection=projection,
            weight_table=weight_table,
            baseline_index=None if svgbaseline == 0 else svgbaseline,
            show_atom_labels=not hide_svg_labels,
            show_connection_labels=not hide_svg_labels,
            **({'input_file': xmo_file.with_suffix('.xmi')}
               if self.input_data.vbsettings.xmitype == '2026' else {}),
        )
        if result is not None:
            for line in xmo2svg_report_lines(result):
                logger.info(line)
        return result

    def parser_xmo(self, xmo_file: Path, method: str | None = None) -> 'XmoParsedData':
        '''
        解析XMVB输出文件，提取相关信息。
        Args:
            xmo_file (Path): XMVB输出文件的路径，通常是.xmo文件。
        Returns:
            parsed_data (XmoParsedData): 解析后的数据对象。
        '''
        from .io.xmo_output_parser import XmoParser
        logger.info(f"Parsing XMVB output file {xmo_file} to extract information...")
        external_input = xmo_file.with_suffix('.xmi') if self.input_data.vbsettings.xmitype == '2026' else None
        self.parsed_data = XmoParser(xmo_file, input_file=external_input).parse()
        method = (method or self.input_data.method).upper()

        if self.parsed_data.converged is True:
            logger.info(
                f"Successfully! {method} converged in "
                f"{self.parsed_data.steps} iterations "
                f"with ({self.parsed_data.nae},{self.parsed_data.nao}) active space."
            )
        elif self.parsed_data.converged is False:
            logger.warning(
                f"{method} failed to converge in "
                f"{self.parsed_data.steps} iterations "
                f"with ({self.parsed_data.nae},{self.parsed_data.nao}) active space."
            )
        else:
            logger.warning(
                f"Could not determine whether {method} converged "
                f"with ({self.parsed_data.nae},{self.parsed_data.nao}) active space."
            )
        self._log_xmo_energy_summary(self.parsed_data, method)
        return self.parsed_data

    def _log_xmo_energy_summary(
        self,
        parsed_data: 'XmoParsedData',
        method: str | None = None,
    ) -> None:
        '''
        记录XMVB能量摘要信息，根据不同的方法（VBPT2, LAM-DFVB等）记录不同的能量项。
        Args:
            parsed_data ('XmoParsedData'): 从.xmo文件解析得到的数据对象，包含能量信息等。
        Returns:
            None
        '''
        method = (method or self.input_data.method).upper()
        energy_labels = {
            "vbscf_energy": "VBSCF Energy",
            "total_energy": "Total Energy",
            "correlation_energy": "Correlation Energy",
            "lam_dfvb_energy": "LAM-DFVB Energy",
            "dfvb_correlation_energy": "DFVB Correlation Energy",
            "lambda_parameter": "LAMBDA Parameter",
        }
        method_energy_keys = {
            "VBPT2": (
                "vbscf_energy",
                "correlation_energy",
            ),
            "LAM-DFVB": (
                "vbscf_energy",
                "dfvb_correlation_energy",
                "lambda_parameter",
            ),
        }

        if parsed_data.energy is None:
            logger.warning(f"Cannot find {method.upper()} energy in XMVB output.")
            return

        energy_prefix = "E" if parsed_data.converged is not False else "Last reported E"
        logger.info(f"{energy_prefix}({method.upper()}) = {parsed_data.energy:.8f} a.u.")

        if method in method_energy_keys:
            for key in method_energy_keys[method]:
                if key not in parsed_data.energy_terms:
                    continue
                value = parsed_data.energy_terms[key]
                unit = "" if key == "lambda_parameter" else " a.u."
                logger.info(f"{energy_labels[key]} = {value:.8f}{unit}")

    def run_bovb_stream(self) -> Path:
        """先运行 VBSCF，再用收敛轨道生成并运行 BOVB 输入。"""
        from .vbkit.xmo2xmi import xmo2xmi_file
        from .io.writers import write_json_summary

        vbscf_xmo = Path(f"{self.xmi_name}.xmo")
        bovb_xmo = Path(f"{self.bovb_name}.xmo")

        log_subroutine("Entry XMVB VBSCF Calculation")
        self.timed_call("run_xmvb_vbscf", self.run_xmvb, self.xmi_name)
        vbscf_data = self.timed_call(
            "parser_xmo_vbscf", self.parser_xmo, vbscf_xmo, "vbscf"
        )
        if not self.input_data.vbsettings.nojson:
            self.timed_call(
                "write_vbscf_json_summary",
                write_json_summary,
                self.input_data,
                vbscf_data,
                Path(f"{self.xmi_name}.json"),
            )

        log_subroutine("Entry VBSCF to BOVB Conversion")
        self.timed_call(
            "xmo2xmi_bovb",
            xmo2xmi_file,
            Path(f"{self.xmi_name}.xmi"),
            Path(f"{self.bovb_name}.xmi"),
            "bovb",
            resolve_xmi_stage_iscf(self.input_data.vbsettings.xmitype,
                                   self.input_data.vbsettings.iscf, 2),
        )

        log_subroutine("Entry XMVB BOVB Calculation")
        self.timed_call("run_xmvb_bovb", self.run_xmvb, self.bovb_name)
        # TODO: BOVB 的 breathing-orbital 编号会改变并跨行输出结构，
        # 等 XmoParser 支持该映射后再恢复 BOVB 的能量、权重和 JSON 解析。
        logger.warning(
            f"Skipping BOVB output parsing for {bovb_xmo}; "
            "the XMVB output file is kept for manual inspection."
        )
        return bovb_xmo

    def timed_call(self, step_name: str, func, *args, **kwargs):
        step_start = datetime.datetime.now()
        logger.debug(f"Start: {step_name} @ {step_start.strftime('%Y-%m-%d %H:%M:%S')}")
        result = func(*args, **kwargs)
        step_elapsed = (datetime.datetime.now() - step_start).total_seconds()
        logger.debug(f"End:   {step_name} | elapsed = {step_elapsed:.2f} s \n")
        return result

    def main(self):
        workflow_start = datetime.datetime.now()

        if self.input_data.vbsettings.guess == 'gvb':
            if not self.automr_exe:
                raise EnvironmentError("MOKIT automr executable not found in environment. Please install MOKIT and ensure 'automr' is in your PATH.")
            if not self.gamess_exe:
                raise EnvironmentError("GAMESS executable not found in environment. Please install GAMESS and ensure 'rungms' is in your PATH or set GMS environment variable.")
            if not self.input_data.vbsettings.nogvb:
                log_subroutine("Entry MOKIT automr GVB Calculation")
                self.timed_call("generate_automr_gvb", self.generate_automr_gvb)
                self.timed_call("run_automr_gvb", self.run_automr_gvb)
            else:
                logger.info("GVB calculation is skipped due to nogvb setting.")

        # 进行 NBO 计算，生成 .fch 文件供后续提取轨道信息使用
        if self.input_data.vbsettings.nbo_file:
            self.nbo_gjf_name = self.input_data.vbsettings.nbo_file.stem
            logger.info(f"User specified the NBO file directly, skipping Gaussian NBO calculation. NBO file: {self.input_data.vbsettings.nbo_file}")
        else:
            log_subroutine("Entry Gaussian NBO Calculation")
            if not self.gaussian_exe:
                raise EnvironmentError("Gaussian executable not found in environment. Please install Gaussian and ensure it is in your PATH.")
            if not self.formchk_exe:
                raise EnvironmentError("formchk executable not found in environment. Please ensure Gaussian's formchk tool is in your PATH.")
            self.timed_call("generate_gjf_from_geo", self.generate_gjf_from_geo)
            self.timed_call("run_gaussian", self.run_gaussian, self.nbo_gjf_name)
            self.timed_call("run_formchk", self.run_formchk, self.nbo_gjf_name)

        self.wxp = self.read_nbo()
        if self.input_data.vbsettings.guess == 'blw':
            if not self.xmvb_exe:
                raise EnvironmentError("XMVB executable not found in environment. Please install XMVB and ensure 'xmvb' is in your PATH.")
            log_subroutine("Entry BLW Initial Guess Calculation")
            logger.info("guess=blw detected; running BLW before the final VB calculation.")
            self.timed_call("generate_blw_to_xmi", self.generate_blw_to_xmi)
            self.timed_call("run_xmvb_blw", self.run_xmvb, self.blw_name)
            self.blw_orbital_matrix = self.timed_call(
                "read_blw_orbitals", self.read_blw_orbitals
            )

        is_bovb = self.input_data.method.lower() == 'bovb'
        bovb_stream = self._use_bovb_stream()
        if bovb_stream:
            xmo_path = Path(f"{self.bovb_name}.xmo")
        elif self.input_data.method.lower() == 'blw':
            xmo_path = Path(f"{self.blw_name}.xmo")
        else:
            xmo_path = Path(f"{self.xmi_name}.xmo")
        # 生成 .xmi 文件
        if self.input_data.vbsettings.guess == 'gvb':
            log_subroutine("Entry GVB to XMI Conversion")
            self.timed_call("generate_gvb_to_xmi", self.generate_gvb_to_xmi)
        else:
            log_subroutine("Entry NBO to XMI Conversion")
            self.timed_call("generate_nbo_to_xmi", self.generate_nbo_to_xmi)

        # OEO 输入依赖收敛的 HAO 轨道；novb 只跳过最终计算。
        if self.input_data.vbsettings.orb == 'oeo':
            if not self.xmvb_exe:
                raise EnvironmentError("XMVB executable is required for the HAO precursor when orb=oeo, including with novb. Use orb=oeo_direct to prepare an OEO input without HAO.")
            self.run_oeo_preparation()

        if self.input_data.vbsettings.novb:
            logger.info("Final VB calculation is skipped due to novb; the input file is ready.")
        else:
            log_subroutine("Entry XMVB Calculation")
            if not self.xmvb_exe:
                raise EnvironmentError("XMVB executable not found in environment. Please install XMVB and ensure it is in your PATH.")
            if self.input_data.vbsettings.guess == 'blw':
                logger.info(
                    "Starting final %s calculation with the converged BLW initial guess.",
                    self.input_data.method.upper(),
                )
            if bovb_stream:
                xmo_path = self.run_bovb_stream()
            else:
                self.timed_call("run_xmvb", self.run_xmvb)
                if is_bovb:
                    # TODO: 恢复支持 breathing-orbital 映射后的 BOVB 输出解析。
                    logger.warning(
                        f"Skipping BOVB output parsing for {xmo_path}; "
                        "the XMVB output file is kept for manual inspection."
                    )
                else:
                    self.timed_call("parser_xmo", self.parser_xmo, xmo_path)

        if self.input_data.vbsettings.xmo2svg is not None and is_bovb:
            logger.warning("Skipping xmo2svg because BOVB output parsing is not supported yet.")
        elif (self.input_data.vbsettings.xmo2svg is not None
              and self.input_data.vbsettings.orb in ('oeo', 'oeo_direct')):
            logger.info("Skipping atom-mapped drawing for delocalized OEO orbitals.")
        elif self.input_data.vbsettings.xmo2svg is not None:
            log_subroutine("Entry xmo2svg")
            self.timed_call(
                "xmo2svg",
                self.draw_xmo2svg,
                xmo_path,
                self.input_data.vbsettings.xmo2svg,
                self.input_data.vbsettings.hide_svg_labels,
                self.input_data.vbsettings.svgweight,
                self.input_data.vbsettings.svgbaseline,
            )

        if (
            not self.input_data.vbsettings.nojson
            and not self.input_data.vbsettings.novb
            and hasattr(self, 'parsed_data')
            and not is_bovb
        ):
            from .io.writers import write_json_summary
            self.timed_call("write_json_summary", write_json_summary, self.input_data, self.parsed_data)

        workflow_elapsed = (datetime.datetime.now() - workflow_start).total_seconds()

        log_subroutine(f"autoVB workflow completed successfully!\nTotal workflow elapsed = {workflow_elapsed:.2f} s")
