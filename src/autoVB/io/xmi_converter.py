"""保留轨道系数原文，互转 XMVB 4 与新版 2026 输入格式。"""

import re

from .xmi_sections import (
    GLOBAL_KEYS, LEGACY_ONLY, METHOD_KEYS, code, driver_key, section_spans, tokens,
)


def _marker(line: str, value: str) -> str:
    return re.sub(r"[$&]\w+", lambda _: value, line, count=1)


def _options(line: str, target: str) -> str:
    """仅转换电荷和已确认等价的积分名称，保留注释。"""
    parts = re.split(r"([#;].*)", line, maxsplit=1)
    old, new = ("ncharge", "charge") if target == "2026" else ("charge", "ncharge")
    parts[0] = re.sub(rf"(?<!\S){old}(?=\s*=)", new, parts[0], flags=re.I)
    old_int, new_int = ("libcint", "exact") if target == "2026" else ("exact", "libcint")
    parts[0] = re.sub(rf"(?<!\S)(int\s*=\s*){old_int}(?=\s|$)",
                      lambda m: m[1] + new_int, parts[0], flags=re.I)
    return "".join(parts)


def _set_iscf(lines: list[str], iscf: int | None, newline: str) -> list[str]:
    if iscf is None:
        return lines
    result: list[str] = []
    count = 0
    raw = False
    for line in lines:
        marker = code(line).lower()
        if marker.startswith("&"):
            raw = marker != "&end"
        parts = re.split(r"([#;].*)", line, maxsplit=1)
        if not raw:
            parts[0], matches = re.subn(r"(?<!\S)iscf\s*=\s*[^\s]+", f"iscf={iscf}", parts[0], flags=re.I)
            count += matches
        result.append("".join(parts))
    if not count:
        result.append(f"iscf={iscf}{newline}")
    return result


def _partition(lines: list[str], newline: str) -> tuple[list[str], list[str]]:
    """保留原始分子数据，移动价键参数，不携带旧版专用输出选项。"""
    ctrl: list[str] = []
    vb: list[str] = []
    raw = False
    for line in lines:
        value = code(line)
        if value.startswith("&"):
            raw = value.lower() != "&end"
            ctrl.append(line)
            continue
        if raw:
            ctrl.append(line)
            continue
        items = tokens([line])
        kept = [t for t in items if driver_key(t) in GLOBAL_KEYS]
        moved = [t for t in items if driver_key(t) not in GLOBAL_KEYS | LEGACY_ONLY]
        if not items:
            ctrl.append(line)
            continue
        comment = re.search(r"[#;][^\r\n]*", line)
        suffix = " " + comment[0] if comment else ""
        if kept:
            ctrl.append(" ".join(kept) + suffix + newline)
        if moved:
            vb.append(" ".join(moved) + (suffix if not kept else "") + newline)
        if not kept and not moved and comment:
            ctrl.append(comment[0] + newline)
    return ctrl, vb


def _block(lines: list[str], prefix: str, name: str, newline: str) -> list[str]:
    result = list(lines)
    result[0] = _marker(result[0], prefix + name)
    result[-1] = _marker(result[-1], prefix + "end")
    if not result[-1].endswith(("\n", "\r")):
        result[-1] += newline
    return result


def convert_xmi_text(text: str, *, iscf: int | None = None) -> tuple[str, str]:
    """根据坐标块位置自动互转 4/2026，2026 使用 VB 内嵌轨道块。"""
    if iscf is not None and (type(iscf) is not int or iscf not in (2, 5, 6, 7, 8, 9)):
        raise ValueError("iscf must be one of 2, 5, 6, 7, 8, 9")
    lines = text.splitlines(keepends=True)
    sections = section_spans(lines)
    controls = [s for s in sections if s[0] == "ctrl"]
    if len(controls) != 1:
        raise ValueError("Expected exactly one $ctrl section")
    _, start, end = controls[0]
    body = lines[start + 1:end]
    raw_blocks = section_spans(body, "&")
    geo = [s for s in raw_blocks if s[0] == "geo"]
    external = [s for s in sections if s[0] == "geo"]
    if len(geo) + len(external) != 1:
        raise ValueError("Expected exactly one geometry block: external $geo or embedded &geo")
    vb_blocks = [s for s in sections if s[0] in ("vb", "vbscf")]
    if len(vb_blocks) > 1:
        raise ValueError("Expected at most one VB section")
    newline = "\r\n" if "\r\n" in text else "\n"
    edits: list[tuple[int, int, list[str]]] = []
    if external:
        target = "2026"
        if any(s[0] == "vb" for s in vb_blocks):
            raise ValueError("Ambiguous input: $VB with external $geo")
        _, gs, ge = external[0]
        molecular, vb = _partition([_options(line, target) for line in body], newline)
        if vb_blocks:
            _, vs, ve = vb_blocks[0]
            vb.extend(lines[vs + 1:ve])
            edits.append((vs, ve + 1, []))
        orbital_blocks: list[str] = []
        guess_lines: list[str] = []
        for name, bs, be in sections:
            if name in ("orb", "str", "gus", "frag", "actorb"):
                orbital_blocks.extend(_block(lines[bs:be + 1], "&", name, newline))
                edits.append((bs, be + 1, []))
                if name == "gus":
                    guess_lines = [code(line) for line in lines[bs + 1:be] if code(line)]
        if not any(driver_key(t) in METHOD_KEYS for t in tokens(vb)):
            vb.insert(0, "vbscf" + newline)
        if not any(driver_key(t) == "guess" for t in tokens(vb)):
            guess = "mo" if guess_lines and all(re.fullmatch(r"\d+\s+\d+", t) for t in guess_lines) else "read"
            vb.append(f"guess={guess}{newline}")
        vb = _set_iscf(vb, iscf, newline)
        molecular.extend(_block(lines[gs:ge + 1], "&", "geo", newline))
        footer = lines[end].rstrip("\r\n") + newline
        control = [lines[start], *molecular, footer, newline, "$vb" + newline,
                   *vb, *orbital_blocks, "$end" + newline]
        edits += [(start, end + 1, control), (gs, ge + 1, [])]
    else:
        target = "4"
        _, gs, ge = geo[0]
        geometry = _block(body[gs:ge + 1], "$", "geo", newline)
        molecular = body[:gs] + body[ge + 1:]
        vb: list[str] = []
        orbital_blocks = []
        if vb_blocks:
            _, vs, ve = vb_blocks[0]
            vb_body = lines[vs + 1:ve]
            nested = section_spans(vb_body, "&")
            covered = {i for _, a, b in nested for i in range(a, b + 1)}
            vb = [line for i, line in enumerate(vb_body) if i not in covered]
            for name, bs, be in nested:
                orbital_blocks.extend(_block(vb_body[bs:be + 1], "$", name, newline))
            if not any(driver_key(t) in METHOD_KEYS for t in tokens(vb)):
                vb.insert(0, "vbscf" + newline)
            edits.append((vs, ve + 1, []))
        control_body = [_options(line, target) for line in molecular + vb]
        control_body = _set_iscf(control_body, iscf, newline)
        footer = lines[end].rstrip("\r\n") + newline
        edits.append((start, end + 1, [lines[start], *control_body, footer, *geometry, *orbital_blocks]))
    for first, last, replacement in sorted(edits, reverse=True):
        lines[first:last] = replacement
    return "".join(lines), target
