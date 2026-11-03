"""将 autoVB 轨道模式转换为 XMVB 轨道展开范围。"""

import re

ORB_MODES = ("hao", "mixed", "oeo", "oeo_direct")


def orbital_definition(section: str, mode: str, nao: int, natoms: int) -> tuple[str, str]:
    """保留轨道编号，仅调整所选模式要求的轨道展开范围。"""
    if mode == "hao":
        return "hao", section
    if mode in ("oeo", "oeo_direct"):
        # OEO 自动使用全部基函数，无需逐轨道定义展开范围。
        return "oeo", ""
    rows = [line for line in section.splitlines() if line.split("#", 1)[0].strip()][1:]
    whole_system = " ".join(str(atom) for atom in range(1, natoms + 1))
    inactive_count = len(rows) - nao
    if mode == "mixed":
        active_rows = rows[inactive_count:]
        sizes = [natoms] * inactive_count + [len(row.split("#", 1)[0].split()) for row in active_rows]
        rows = [whole_system] * inactive_count + active_rows
        orbtyp = "hao"
    else:
        raise ValueError(f"Unknown orbital mode: {mode}")
    return orbtyp, "\n".join([" ".join(map(str, sizes)), *rows])


def without_orbital_options(lines: list[str]) -> list[str]:
    """仅移除由轨道模式管理的选项，保留其他透传文本。"""
    pattern = re.compile(r"(?<!\S)(?:orbtyp|frgtyp)\s*=\s*\S+", re.IGNORECASE)
    return [cleaned for line in lines if (cleaned := pattern.sub("", line).strip())]
