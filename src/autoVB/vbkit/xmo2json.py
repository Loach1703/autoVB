"""独立将 XMVB 计算输出导出为 JSON 摘要。"""

from pathlib import Path

from types import SimpleNamespace

from ..io.writers import write_json_summary
from ..io.xmo_output_parser import XmoParser


def xmo2json_file(xmo_file: str | Path, output: str | Path | None = None,
                  *, input_file: str | Path | None = None) -> Path:
    """将指定的 XMVB 输出文件转换为 JSON 摘要。"""
    xmo_path = Path(xmo_file)
    parsed_data = XmoParser(xmo_path, input_file=input_file).parse()
    input_data = SimpleNamespace(
        filename=xmo_path.stem,
        title=xmo_path.stem,
        charge=int(parsed_data.ctrl_options.get("charge", parsed_data.ctrl_options.get("ncharge", 0))),
        spin=int(parsed_data.ctrl_options.get("nmul", 1)),
    )
    output_path = Path(output) if output else xmo_path.with_suffix(".json")
    return write_json_summary(input_data, parsed_data, output_path)
