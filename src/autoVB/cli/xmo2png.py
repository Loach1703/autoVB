"""Compatibility entry point: xmoview with PNG as the default format."""

def xmo2png_file(*args, **kwargs):
    """仅在实际绘图时加载可选依赖，保留命令行模块的原导入路径。"""
    from ..vbkit.xmo2png import xmo2png_file as draw
    return draw(*args, **kwargs)


def xmo2png(argv=None) -> int:
    from .xmoview import xmoview
    return xmoview(argv, default_format="png", prog="xmo2png")


if __name__ == "__main__":
    raise SystemExit(xmo2png())
