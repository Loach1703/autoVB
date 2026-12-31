"""独立完成 XMI 格式转换和文件写入。"""

from pathlib import Path

from ..io.xmi_converter import convert_xmi_text


def xmi2xmi_file(
    xmi_file: str | Path, output: str | Path | None = None, *, iscf: int | None = None,
) -> Path:
    source = Path(xmi_file)
    with source.open(encoding="utf-8", newline="") as stream:
        converted, target = convert_xmi_text(stream.read(), iscf=iscf)
    destination = Path(output) if output is not None else source.with_name(f"{source.stem}_{target}.xmi")
    if destination.resolve() == source.resolve():
        raise ValueError("Output must differ from the input file")
    with destination.open("w", encoding="utf-8", newline="") as stream:
        stream.write(converted)
    return destination
