"""互转 XMVB 4 和 2026 输入格式，不重新生成轨道数据。"""

import re

from .xmi_sections import code as strip_comment, tokens, is_driver, driver_key, METHOD_KEYS


def _code(line: str) -> str:
    return re.split(r"[#;]", line, maxsplit=1)[0].strip().lower()


def _marker(line: str, value: str) -> str:
    return re.sub(r"[$&](?:geo|end)\b", lambda _: value, line, count=1, flags=re.I)


def _options(line: str, target: str) -> str:
    # 保留注释，以及电荷和积分关键字以外的所有选项。
    parts = re.split(r"([#;].*)", line, maxsplit=1)
    old, new = ("ncharge", "charge") if target == "2026" else ("charge", "ncharge")
    parts[0] = re.sub(rf"(?<!\S){old}(?=\s*=)", new, parts[0], flags=re.I)
    old_int, new_int = ("libcint", "exact") if target == "2026" else ("exact", "libcint")
    parts[0] = re.sub(
        rf"(?<!\S)(int\s*=\s*){old_int}(?=\s|$)",
        lambda m: m[1] + new_int, parts[0], flags=re.I,
    )
    return "".join(parts)


def _set_iscf(lines: list[str], iscf: int | None, newline: str) -> list[str]:
    if iscf is None:
        return lines
    result = []
    count = 0
    for line in lines:
        parts = re.split(r"([#;].*)", line, maxsplit=1)
        parts[0], matches = re.subn(
            r"(?<!\S)iscf\s*=\s*[^\s]+", f"iscf={iscf}", parts[0], flags=re.I,
        )
        count += matches
        result.append("".join(parts))
    if not count:
        result.append(f"iscf={iscf}{newline}")
    return result


def _partition_driver(lines: list[str], newline: str) -> tuple[list[str], list[str]]:
    """移动驱动参数，其他原始块和行尾注释保持可读。"""
    ctrl: list[str] = []
    driver: list[str] = []
    raw = False
    for line in lines:
        value = strip_comment(line)
        if value.startswith("&"):
            raw = value.lower() != "&end"
            ctrl.append(line)
            continue
        if raw:
            ctrl.append(line)
            continue
        items = tokens([line])
        moved = [item for item in items if is_driver(item)]
        if not moved:
            ctrl.append(line)
            continue
        kept = [item for item in items if not is_driver(item)]
        comment = re.search(r"[#;][^\r\n]*", line)
        suffix = (" " + comment[0]) if comment else ""
        if kept:
            ctrl.append(" ".join(kept) + suffix + newline)
        driver.append(" ".join(moved) + (suffix if not kept else "") + newline)
    return ctrl, driver


def convert_xmi_text(text: str, *, iscf: int | None = None) -> tuple[str, str]:
    """根据坐标块位置识别格式，返回转换后的文本和目标格式。"""
    if iscf is not None and (type(iscf) is not int or iscf not in (2, 5, 6, 7, 8, 9)):
        raise ValueError("iscf must be one of 2, 5, 6, 7, 8, 9")
    lines = text.splitlines(keepends=True)
    sections = []
    opened = None
    for i, line in enumerate(lines):
        code = _code(line)
        match = re.fullmatch(r"\$(\w+)", code)
        if not match:
            continue
        name = match[1]
        if name == "end":
            if opened is None:
                raise ValueError("Unexpected $end in XMI input")
            sections.append((opened[0], opened[1], i))
            opened = None
        else:
            if opened is not None:
                raise ValueError("Unclosed XMI section before " + code)
            opened = (name, i)
    if opened is not None:
        raise ValueError("Unclosed XMI section: $" + opened[0])
    controls = [s for s in sections if s[0] == "ctrl"]
    if len(controls) != 1:
        raise ValueError("Expected exactly one $ctrl section")
    _, start, end = controls[0]
    external = [s for s in sections if s[0] == "geo"]
    drivers = [s for s in sections if s[0] == "vbscf"]
    if len(drivers) > 1:
        raise ValueError("Expected at most one $vbscf section")
    embedded = []
    geo_start = None
    for i in range(start + 1, end):
        code = _code(lines[i])
        if code == "&geo":
            if geo_start is not None:
                raise ValueError("Unclosed &geo section")
            geo_start = i
        elif code == "&end" and geo_start is not None:
            embedded.append((geo_start, i))
            geo_start = None
    if geo_start is not None:
        raise ValueError("Unclosed &geo section")
    if len(external) + len(embedded) != 1:
        raise ValueError("Expected exactly one geometry block: external $geo or embedded &geo")

    newline = "\r\n" if "\r\n" in text else "\n"
    if external:
        target = "2026"
        _, gs, ge = external[0]
        geometry = lines[gs:ge + 1]
        geometry[0] = _marker(geometry[0], "&geo")
        geometry[-1] = _marker(geometry[-1], "&end")
        if not geometry[-1].endswith(("\n", "\r")):
            geometry[-1] += newline
        body = [_options(line, target) for line in lines[start + 1:end]]
        gus = next((s for s in sections if s[0] == "gus"), None)
        gus_lines = [strip_comment(line) for line in lines[gus[1] + 1:gus[2]] if strip_comment(line)] if gus else []
        default_guess = "mo" if gus_lines and all(re.fullmatch(r"\d+\s+\d+", line) for line in gus_lines) else "read"
        body, driver = _partition_driver(body, newline)
        if drivers:
            _, ds, de = drivers[0]
            driver = lines[ds + 1:de] + driver
        if not any(driver_key(item) in METHOD_KEYS for item in tokens(driver)):
            driver.insert(0, "vbscf" + newline)
        if not any(driver_key(item) == "guess" for item in tokens(driver)):
            driver.append(f"guess={default_guess}" + newline)
        driver = _set_iscf(driver, iscf, newline)
        control = [lines[start]] + body + geometry + [lines[end]]
        if not control[-1].endswith(("\n", "\r")):
            control[-1] += newline
        control += [newline, "$vbscf" + newline, *driver, "$end" + newline]
        edits = [(start, end + 1, control), (gs, ge + 1, [])]
        if drivers:
            edits.append((ds, de + 1, []))
    else:
        target = "4"
        gs, ge = embedded[0]
        geometry = lines[gs:ge + 1]
        geometry[0] = _marker(geometry[0], "$geo")
        geometry[-1] = _marker(geometry[-1], "$end")
        body = lines[start + 1:gs] + lines[ge + 1:end]
        footer = lines[end]
        if not footer.endswith(("\n", "\r")):
            footer += newline
        if drivers:
            _, ds, de = drivers[0]
            body += lines[ds + 1:de]
            if not any(driver_key(item) in METHOD_KEYS for item in tokens(body)):
                body.append("vbscf" + newline)
        body = [_options(line, target) for line in body]
        control = [lines[start]] + _set_iscf(body, iscf, newline) + [footer]
        edits = [(start, end + 1, control + geometry)]
        if drivers:
            edits.append((ds, de + 1, []))
    for first, last, replacement in sorted(edits, reverse=True):
        lines[first:last] = replacement
    return "".join(lines), target
