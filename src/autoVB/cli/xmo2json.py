import argparse
from pathlib import Path

from ..vbkit.xmo2json import xmo2json_file


def xmo2json(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="xmo2json",
        description="Convert an XMVB .xmo output file to a JSON summary.",
    )
    parser.add_argument("xmo_file", type=Path, help="XMVB .xmo output or xmvb2026 .log")
    parser.add_argument("--input-file", type=Path, help="override automatic matching of the output's .xmi/.inp input")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output JSON path, default: <xmo_file>.json",
    )
    args = parser.parse_args(argv)

    output_path = xmo2json_file(args.xmo_file, args.output, input_file=args.input_file)
    print(f"JSON summary written to: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(xmo2json())
