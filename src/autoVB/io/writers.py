from pathlib import Path
from typing import Any, TYPE_CHECKING
from dataclasses import dataclass
import datetime
import json
import re

from ..utils.constants import SUPPORTED_METHODS, to_gaussian_basis_name
from ..utils.xmi import resolve_xmi_iscf
from ..utils.orbital_modes import orbital_definition, without_orbital_options

if TYPE_CHECKING:
    from ..models import XMIPassthrough, autoVBInputData
    from .xmo_output_parser import XmoParsedData, XmoStructureWeight
    from pyscf import gto

@dataclass
class XMIData:
    '''
    定义生成XMVB .xmi文件所需的数据结构，包含分子信息、轨道信息、VB设置等
    '''
    molecule_name: str
    method: str
    stru_type: str
    int_type: str
    iscf: int | None
    nae: int
    nao: int
    ncharge: int
    nmul: int
    basis_set: str
    sort: bool
    orb_section: str
    geo_section: str
    init_guess_section: str
    xmitype: str = "4"
    orb: str = "hao"

def write_xmi_file(filename: str, xmidata: XMIData, xmi_passthrough: 'XMIPassthrough'= None):
    '''
    将 XMIData 数据格式写入 .xmi 文件。
    '2026' 使用 CTRL 内嵌 GEO、charge 和 exact 积分名称；'4' 保留原格式。
    'open' 仅接受 iscf=7/8/9，默认 8，固定 Davidson 求解器。
    Args:
        filename (str): 输出文件名
        xmidata (XMIData): 包含轨道数据和相关信息的对象
        xmi_passthrough (XMIPassthrough): 包含透传数据的对象，可选
    '''
    iscf = resolve_xmi_iscf(xmidata.xmitype, xmidata.iscf)
    xmi_path = Path(filename).with_suffix('.xmi')
    def ctrl_key(line: str) -> str:
        s = line.strip().lower()
        if not s:
            return ""
        if "=" in s:
            return s.split("=", 1)[0].strip()
        return s.split()[0]

    if xmi_passthrough:
        extra_lines = list(xmi_passthrough.ctrl_extra_lines) if xmi_passthrough.ctrl_extra_lines else []
        extra_keys = {ctrl_key(line) for line in extra_lines if line.strip()}
    else:
        extra_lines = []
        extra_keys = set()

    if xmidata.orb != "hao":
        extra_lines = without_orbital_options(extra_lines)
        extra_keys = {ctrl_key(line) for line in extra_lines}
    natoms = sum(bool(line.split("#", 1)[0].strip()) for line in xmidata.geo_section.splitlines())
    orbtyp, orb_section = orbital_definition(xmidata.orb_section, xmidata.orb, xmidata.nao, natoms)

    if xmidata.xmitype == "open":
        # Enforce one solver and prevent passthrough settings from bypassing ISCF validation.
        for line in extra_lines:
            for value in re.findall(r"(?<!\S)iscf\s*=\s*(\S+)", line, re.IGNORECASE):
                if not re.fullmatch(r"[+-]?\d+", value):
                    raise ValueError("xmitype=open requires integer iscf=7, 8, or 9")
                extra_iscf = resolve_xmi_iscf("open", int(value))
                if extra_iscf != iscf:
                    raise ValueError("Conflicting iscf in open XMI passthrough settings")
        managed_options = re.compile(r"(?<!\S)(?:eigensolver|iscf)\s*=\s*\S+", re.IGNORECASE)
        extra_lines = [managed_options.sub("", line).strip() for line in extra_lines]
        extra_lines = [line for line in extra_lines if line]
        extra_keys = {ctrl_key(line) for line in extra_lines}

    def is_nstr() -> bool:
        if xmi_passthrough and xmi_passthrough.str_section_text is not None:
            return True
        return False

    # 如果用户提供了$str
    if is_nstr():
        str_body = xmi_passthrough.str_section_text
        length = len(str_body.splitlines())
        str_line= f"nstr={length}"
    else:
        str_line = f"str={xmidata.stru_type}"

    charge_key = "charge" if xmidata.xmitype == "2026" else "ncharge"
    int_type = xmidata.int_type
    if xmidata.xmitype == "2026" and int_type.lower() == "libcint":
        int_type = "exact"

    ctrl_lines = [
        f"{xmidata.method}",
        f"{str_line}",
        f"nao={xmidata.nao}",
        f"nae={xmidata.nae}",
        f"{charge_key}={xmidata.ncharge}",
        f"nmul={xmidata.nmul}",
        f"iscf={iscf}",
        f"int={int_type}",
        f"basis={xmidata.basis_set}",
    ]
    if xmidata.xmitype == "open":
        ctrl_lines.append("eigensolver=davidson")

    default_extra_lines = [
        "iprint=3",
        f"orbtyp={orbtyp}",
        "frgtyp=atom",
        "itmax=2000",
        "molden",
        "output=aim",
    ]
    for line in default_extra_lines:
        if ctrl_key(line) not in extra_keys:
            ctrl_lines.append(line)

    ctrl_lines.extend(extra_lines)

    if xmidata.sort and "sort" not in extra_keys:
        ctrl_lines.append('sort')
    driver_lines: list[str] = []
    if xmidata.xmitype == "2026":
        from .xmi_sections import split_vb
        ctrl_lines, driver_lines = split_vb(
            ctrl_lines, getattr(xmi_passthrough, "vb_extra_lines", ()),
        )
        ctrl_lines.extend(getattr(xmi_passthrough, "ctrl_raw_blocks", ()))
        ctrl_lines.extend(["&geo", xmidata.geo_section, "&end"])
    ctrl_text = "\n".join(ctrl_lines)
    
    xmi_text = f'''{xmidata.molecule_name} Created by autoVB {datetime.datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}
$ctrl
{ctrl_text}
$end
'''
    if driver_lines:
        xmi_text += "\n$vb\n" + "\n".join(driver_lines) + "\n"
        if orb_section:
            xmi_text += f'&orb\n{orb_section}\n&end\n'
        if is_nstr():
            xmi_text += f'&str\n{xmi_passthrough.str_section_text}\n&end\n'
        xmi_text += f'&gus\n{xmidata.init_guess_section}\n&end\n$end\n'
    else:
        if orb_section:
            xmi_text += f'\n$orb\n{orb_section}\n$end\n'
        xmi_text += f'\n$geo\n{xmidata.geo_section}\n$end\n'
        if is_nstr():
            xmi_text += f'\n$str\n{xmi_passthrough.str_section_text}\n$end\n'
        xmi_text += f'\n$gus\n{xmidata.init_guess_section}\n$end\n'
    with open(xmi_path, 'w') as f:
        f.write(xmi_text)


def write_xmi_with_orbital_guess(
    xmi_text: str,
    orb_text: str,
    output: str | Path,
    method: str | None = None,
    iscf: int | None = None,
) -> Path:
    """替换 XMI 的轨道初猜，并保留其余内容。

    Args:
        xmi_text: 原始 XMI 文件文本。
        orb_text: 新 ``.orb`` 文件文本，用于替换旧版 ``$gus`` 或新版 ``&gus``。
        output: 新 XMI 文件路径。
        method: 可选的新计算方法，替换 VB 或旧 CTRL 驱动块中的方法。
        iscf: 可选的新 ISCF 值，修改对应格式的驱动块。

    Returns:
        写出的 XMI 文件路径。
    """
    output_text = _replace_xmi_section_body(xmi_text, "gus", orb_text)
    if method is not None:
        output_text = _replace_xmi_method(output_text, method)
    if iscf is not None:
        output_text = _replace_xmi_ctrl_option(output_text, "iscf", str(iscf))

    output_path = Path(output)
    output_path.write_bytes(output_text.encode("utf-8"))
    return output_path


def _replace_xmi_section_body(text: str, section: str, body: str) -> str:
    """替换指定 XMI section 的主体，保留 section 标记和其他文本。"""
    from .xmi_sections import code
    nested = any(code(line).lower() == "$vb" for line in text.splitlines())
    prefix = "&" if nested and section in ("orb", "gus", "str") else "$"
    section_pattern = re.compile(
        rf"^(?P<header>[ \t]*{re.escape(prefix)}{re.escape(section)}[ \t]*(?:[#;][^\r\n]*)?\r?\n)"
        rf"(?P<body>.*?)"
        rf"(?P<footer>^[ \t]*{re.escape(prefix)}end[ \t]*(?:[#;][^\r\n]*)?(?=\r?$))",
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    match = section_pattern.search(text)
    if match is None:
        raise ValueError(f"Failed to find ${section} section in XMI text.")

    newline = "\r\n" if match.group("header").endswith("\r\n") else "\n"
    normalized_body = body.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    normalized_body = normalized_body.replace("\n", newline) + newline
    return (
        text[: match.start("body")]
        + normalized_body
        + text[match.end("body") :]
    )


def _replace_driver_token(text: str, pattern: str, replacement: str, label: str) -> str:
    """定位驱动块并替换控制项，保留注释和其余文本。"""
    section = "vb" if re.search(r"^\s*\$vb\b", text, re.I | re.M) else "ctrl"
    block = re.search(
        rf"^(?P<header>[ \t]*\${section}[ \t]*(?:[;#][^\r\n]*)?\r?\n)"
        r"(?P<body>.*?)"
        r"(?P<footer>^[ \t]*\$end[ \t]*(?:[;#][^\r\n]*)?(?=\r?$))",
        text, flags=re.I | re.M | re.S,
    )
    if block is None:
        raise ValueError(f"Failed to find ${section} section in XMI text.")
    changed = False
    result: list[str] = []
    raw = False
    for line in block["body"].splitlines(keepends=True):
        parts = re.split(r"([#;][^\r\n]*)", line, maxsplit=1)
        marker = parts[0].strip().lower()
        if marker.startswith("&"):
            raw = marker != "&end"
        if not changed and not raw:
            parts[0], count = re.subn(pattern, lambda _: replacement, parts[0], count=1, flags=re.I)
            changed = count > 0
        result.append("".join(parts))
    if not changed:
        if section != "vb":
            raise ValueError(f"Failed to find {label} in XMI $ctrl section.")
        newline = "\r\n" if block["header"].endswith("\r\n") else "\n"
        result.insert(0, replacement + newline)
    return text[:block.start("body")] + "".join(result) + text[block.end("body"):]


def _replace_xmi_method(text: str, method: str) -> str:
    """替换 VB 块中的计算方法，兼容旧的 CTRL 格式。"""
    from .xmi_sections import METHOD_KEYS
    names = sorted(set(SUPPORTED_METHODS) | METHOD_KEYS, key=len, reverse=True)
    pattern = (rf"(?<!\S)(?:{'|'.join(map(re.escape, names))})"
               r"(?:[ \t]*=[ \t]*[^\s;#]+)?(?=\s|$)")
    return _replace_driver_token(text, pattern, method, "method")


def _replace_xmi_ctrl_option(text: str, key: str, value: str) -> str:
    """在对应格式的驱动块中替换指定控制项。"""
    pattern = rf"(?<!\S){re.escape(key)}[ \t]*=[ \t]*[^\s;#]+"
    return _replace_driver_token(text, pattern, f"{key}={value}", key)


def write_json_summary(
    input_data: 'autoVBInputData',
    parsed_data: 'XmoParsedData',
    output: str | Path | None = None,
) -> Path:
    """将 XMVB 解析结果写成便于后续处理的 JSON 摘要。

    Args:
        input_data: autoVB 输入数据，提供分子名称、电荷和自旋多重度。
        parsed_data: ``XmoParser`` 返回的 XMVB 解析结果。
        output: JSON 输出路径；不提供时使用 ``<分子名>.json``。

    Returns:
        写出的 JSON 文件路径。
    """
    charge = int(parsed_data.ctrl_options.get("charge", parsed_data.ctrl_options.get("ncharge", input_data.charge)))
    multiplicity = int(parsed_data.ctrl_options.get("nmul", input_data.spin))

    summary = {
        "molecule": {
            "name": input_data.filename,
            "title": input_data.title,
            "charge": charge,
            "multiplicity": multiplicity,
            "geometry": [atom.to_dict() for atom in parsed_data.geo],
        },
        "orb": {
            "nae": parsed_data.nae,
            "nao": parsed_data.nao,
            "section": parsed_data.orb,
            "orbital_to_atom": parsed_data.orbital_to_atom,
        },
        "calculation": {
            "method": parsed_data.method,
            "basis": parsed_data.basis,
            "converged": parsed_data.converged,
            "steps": parsed_data.steps,
            "energy": parsed_data.energy,
            "energy_terms": parsed_data.energy_terms,
        },
        "structures": _merge_structure_weights(parsed_data),
    }

    if parsed_data.energy_source == "last_converged_iteration":
        summary['calculation']['energy_source'] = parsed_data.energy_source
    if parsed_data.input_file is not None:
        summary['source'] = {'output_file': str(parsed_data.source_file), 'input_file': str(parsed_data.input_file)}
    output_path = Path(output) if output else Path(f"{input_data.filename}.json")
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def _merge_structure_weights(parsed_data: 'XmoParsedData') -> list[dict[str, Any]]:
    """按结构序号合并 XMVB 输出中的四套结构权重。"""
    weight_tables: tuple[tuple[str, list['XmoStructureWeight']], ...] = (
        ("cc", parsed_data.cc_weights),
        ("lowdin", parsed_data.lowdin_weights),
        ("inverse", parsed_data.inverse_weights),
        ("renormalized", parsed_data.renormalized_weights),
    )
    structures: dict[int, dict[str, Any]] = {}

    for weight_name, rows in weight_tables:
        for row in rows:
            if row.index not in structures:
                structure = row.to_dict()
                structure.pop("weight")
                structure["structure"] = structure.pop("structure_name")
                structure["weights"] = {}
                structures[row.index] = structure
            structures[row.index]["weights"][weight_name] = row.weight

    return [structures[index] for index in sorted(structures)]

def write_gjf_nbo_file(mol: 'gto.Mole',filename: str, method: str='hf', mem: str='4GB', nproc: int=4):
    from ..utils.utils import pyscf_to_xyz
    geometry_text = pyscf_to_xyz(mol)
    gaussian_basis = to_gaussian_basis_name(mol.basis)
    filetext = f'''%chk={filename}.chk
%mem={mem}
%nprocshared={nproc}
#p {method}/{gaussian_basis} pop=nboread nosymm int(nobasistransform) 6D 10F scf(xqc,maxcycle=512)

{filename} generated by autoVB

{mol.charge} {mol.spin + 1}
{geometry_text}

$NBO plot file={filename} $END


'''
    with open(f'{filename}.gjf', 'w') as f:
        f.write(filetext)

def write_automr(
    mol: 'gto.Mole',
    filename: str,
    method: str = 'GVB',
    mem: str = '8GB',
    nproc: int = 4,
    mokit_keywords: str = '',
):
    '''
    写入适用于MOKIT automr的输入文件
    Args:
        mol (gto.Mole): pyscf的分子对象，包含分子结构、基组等信息
        filename (str): 输出文件名（不带扩展名）
        method (str): 计算方法，默认为GVB
        mem (str): 内存设置，默认为4GB
        nproc (int): 使用的CPU核心数，默认为4
        mokit_keywords (str): 额外的MOKIT关键词字符串，例如"GVB_prog=GAMESS"，默认为空
    '''
    from ..utils.utils import pyscf_to_xyz
    # automr要求内存至少为nproc的两倍，否则会阻止计算
    need_mem = 2 * int(nproc)
    available_gb = int(mem[:-2])
    if mem.upper().endswith("MB"):
        available_gb /= 1024
    if available_gb < need_mem:
        raise ValueError(f"GVB calculation requires at least {need_mem}GB memory(at least twice the number of processors). Please increase the memory allocation.")
    geometry_text = pyscf_to_xyz(mol)
    gaussian_basis = to_gaussian_basis_name(mol.basis)
    mokit_line = f"mokit{{{mokit_keywords}}}" if mokit_keywords else "mokit{}"
    filetext = f'''%mem={mem}
%nprocshared={nproc}
#p {method}/{gaussian_basis}

{mokit_line}

{mol.charge} {mol.spin + 1}
{geometry_text}


'''
    with open(f'{filename}.gjf', 'w') as f:
        f.write(filetext)
