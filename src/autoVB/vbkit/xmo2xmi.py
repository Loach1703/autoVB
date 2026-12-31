"""独立使用 ORB 文件更新 XMI 初猜和计算设置。"""

from pathlib import Path

from ..io.readers import read_xmi_and_orb
from ..io.writers import write_xmi_with_orbital_guess


def xmo2xmi_file(
    xmi_file: str | Path,
    output: str | Path | None = None,
    method: str | None = None,
    iscf: int | None = None,
) -> Path:
    """用同名 ORB 文件替换 XMI 中的轨道初猜。"""
    xmi_path = Path(xmi_file)
    xmi_text, orb_text = read_xmi_and_orb(xmi_path)
    output_path = (
        Path(output)
        if output is not None
        else xmi_path.with_name(f"{xmi_path.stem}_new.xmi")
    )
    return write_xmi_with_orbital_guess(
        xmi_text,
        orb_text,
        output_path,
        method=method,
        iscf=iscf,
    )
