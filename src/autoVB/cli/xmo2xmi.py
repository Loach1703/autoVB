import argparse
from pathlib import Path

from ..utils.constants import SUPPORTED_METHODS
from ..vbkit.xmo2xmi import xmo2xmi_file


def xmo2xmi(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="xmo2xmi",
        description="Replace an XMVB .xmi initial guess with its matching .orb file.",
    )
    parser.add_argument("xmi_file", type=Path, help="input .xmi file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output path, default: <xmi_file>_new.xmi",
    )
    parser.add_argument(
        "--method",
        choices=SUPPORTED_METHODS,
        default=None,
        help="replace the method in $vb or legacy $ctrl, for example vbpt2 or bovb",
    )
    parser.add_argument(
        "--iscf",
        type=int,
        choices=(2, 5, 6, 7, 8, 9),
        default=None,
        help="replace iscf in $vb or legacy $ctrl",
    )
    args = parser.parse_args(argv)

    output_path = xmo2xmi_file(
        args.xmi_file,
        args.output,
        args.method,
        args.iscf,
    )
    print(f"XMI written to: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(xmo2xmi())
