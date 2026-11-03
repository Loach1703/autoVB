"""读取 XMI 分块并区分全局参数和 2026 价键驱动参数。"""

import re
from collections.abc import Sequence

METHOD_KEYS = {"vbscf", "bovb", "vbpt2", "tbvbscf", "hc-dfvb", "lam-dfvb", "ms-dfvb",
            "vbcis", "vbcisd", "vbcids", "cuvbpt2", "mc-pdft", "sci"}
_DRIVER = {"int", "iscf", "guess", "itmax", "max_iter"}


def code(line: str) -> str:
    """移除行尾注释。"""
    return re.split(r"[#;]", line, maxsplit=1)[0].strip()


def tokens(lines: Sequence[str] | str) -> list[str]:
    """解析控制项，保留赋值内容并忽略内嵌原始块。"""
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
    """返回不区分大小写的参数名称。"""
    return token.split("=", 1)[0].lower()


def is_driver(token: str) -> bool:
    key = driver_key(token)
    return key in METHOD_KEYS or key in _DRIVER or key.startswith("wstate(")


def split_driver(lines: Sequence[str], extra: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """为新生成的 2026 输入分离驱动参数，并合并显式透传值。"""
    ctrl: list[str] = []
    driver: dict[str, str] = {}
    for token in tokens(lines):
        if is_driver(token):
            key = driver_key(token)
            driver["method" if key in METHOD_KEYS else "itmax" if key == "max_iter" else key] = token
        else:
            ctrl.append(token)
    for token in tokens(extra):
        key = driver_key(token)
        driver["method" if key in METHOD_KEYS else "itmax" if key == "max_iter" else key] = token
    if "method" not in driver:
        driver = {"method": "vbscf", **driver}
    driver.setdefault("guess", "guess=read")
    return ctrl, list(driver.values())
