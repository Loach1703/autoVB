"""autoVB 公共接口；独立工具无需加载主工作流。"""

from typing import TYPE_CHECKING

from .active_space import ActiveSpaceResult, NBOData, NBOOrbital, select_active_space
from .utils.constants import VERSION
from .models import MolecularData, OrbitalData, VBSettings, XMIPassthrough, autoVBInputData

from .vbkit.nbo2xmi import generate_xmi

__version__ = VERSION

if TYPE_CHECKING:
    from .main import autoVBMain
    from .nbo.nbo import XMVBNBO

__all__ = [
    "ActiveSpaceResult", "NBOData", "NBOOrbital", "select_active_space", "generate_xmi",
    "VERSION", "__version__", "MolecularData", "OrbitalData", "VBSettings", "XMIPassthrough",
    "XMVBNBO", "autoVBInputData", "autoVBMain",
]


def __getattr__(name: str) -> type[object]:
    """首次访问时加载计算对象，兼容原有包级导入路径。"""
    if name == "autoVBMain":
        from .main import autoVBMain
        globals()[name] = autoVBMain
        return autoVBMain
    if name == "XMVBNBO":
        from .nbo.nbo import XMVBNBO
        globals()[name] = XMVBNBO
        return XMVBNBO
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
