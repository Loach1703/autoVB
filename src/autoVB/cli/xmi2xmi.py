"""自动识别并互转 XMVB 4 和 2026 输入格式。"""

import argparse
from pathlib import Path

from ..vbkit.xmi2xmi import xmi2xmi_file


def xmi2xmi(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Detect XMVB 4/2026 input syntax and convert to the other format.")
    parser.add_argument("xmi_file", type=Path, help="input .xmi/.inp file")
    parser.add_argument("-o", "--output", type=Path, help="output path (default: <stem>_<target>.xmi)")
    parser.add_argument("--iscf", type=int, choices=(2, 5, 6, 7, 8, 9),
                        help="set iscf in the target driver section (default: preserve the original value)")
    args = parser.parse_args(argv)
    try:
        output = xmi2xmi_file(args.xmi_file, args.output, iscf=args.iscf)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"XMI written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(xmi2xmi())
