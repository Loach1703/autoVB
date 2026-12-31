"""XMI 分块、控制项与新版 2026 分子/VB 参数的共用解析。"""

import re
from collections.abc import Sequence

METHOD_KEYS = {"vbscf", "bovb", "vbpt2", "tbvbscf", "hc-dfvb", "lam-dfvb", "ms-dfvb",
               "vbcis", "vbcisd", "vbcids", "cuvbpt2", "mc-pdft", "sci"}
GLOBAL_KEYS = {"basis", "ecp", "charge", "ncharge", "nmul", "molden"}
VB_ALIASES = {"orbtype": "orbtyp", "frgtype": "frgtyp", "wftype": "wfntyp"}
LEGACY_ONLY = {"iprint", "output", "eigensolver"}


def code(line: str) -> str:
    """移除行尾注释。"""
    return re.split(r"[#;]", line, maxsplit=1)[0].strip()


def tokens(lines: Sequence[str] | str) -> list[str]:
    """解析参数，支持等号两侧空格，跳过内嵌原始块。"""
    if isinstance(lines, str):
        lines = lines.splitlines()
    result: list[str] = []
    raw = False
    for line in lines:
        value = code(line)
        if value.startswith("&"):
            raw = value.lower() != "&end"
            continue
        if not raw:
            result.extend(re.findall(r"[^\s=]+\s*=\s*[^\s]+|[^\s]+", value))
    return [re.sub(r"\s*=\s*", "=", value) for value in result]


def driver_key(token: str) -> str:
    """返回参数名称，并统一新版支持的别名。"""
    key = token.split("=", 1)[0].lower()
    return VB_ALIASES.get(key, key)


def section_spans(lines: Sequence[str], prefix: str = "$") -> list[tuple[str, int, int]]:
    """返回同一级分块的名称、起止行号；不包含未闭合的块。"""
    result: list[tuple[str, int, int]] = []
    opened: tuple[str, int] | None = None
    for index, line in enumerate(lines):
        match = re.fullmatch(re.escape(prefix) + r"(\w+)", code(line), re.I)
        if match is None:
            continue
        name = match[1].lower()
        if name == "end":
            if opened is None:
                raise ValueError(f"Unexpected {prefix}end")
            result.append((opened[0], opened[1], index))
            opened = None
        else:
            if opened is not None:
                raise ValueError(f"Unclosed {prefix}{opened[0]} before {prefix}{name}")
            opened = name, index
    if opened is not None:
        raise ValueError(f"Unclosed {prefix}{opened[0]}")
    return result


def split_vb(lines: Sequence[str], extra: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """仅将分子级选项留在 CTRL，其余价键参数写入 VB，合并显式覆盖。"""
    ctrl: dict[str, str] = {}
    vb: dict[str, str] = {}
    for token in [*tokens(lines), *tokens(extra)]:
        key = driver_key(token)
        if key in LEGACY_ONLY:
            continue
        if key in GLOBAL_KEYS:
            ctrl[key] = token
        else:
            canonical = "method" if key in METHOD_KEYS else "itmax" if key == "max_iter" else key
            vb[canonical] = token
    if "method" not in vb:
        vb = {"method": "vbscf", **vb}
    vb.setdefault("guess", "guess=read")
    return list(ctrl.values()), list(vb.values())
