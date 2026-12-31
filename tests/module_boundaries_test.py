"""检查小工具依赖方向，以及重构后的公共导入兼容性。"""

import os
from pathlib import Path
import subprocess
import sys


def test_tools_can_be_imported_without_workflow_or_cli():
    source = Path(__file__).resolve().parents[1] / "src"
    script = """
import sys
from autoVB.vbkit.xmi2xmi import xmi2xmi_file
from autoVB.vbkit.xmo2xmi import xmo2xmi_file
from autoVB.vbkit.xmo2json import xmo2json_file
from autoVB.vbkit.fch2vb import fch2vb_impl
assert 'autoVB.main' not in sys.modules
assert 'autoVB.nbo.nbo' not in sys.modules
assert not any(name.startswith('autoVB.cli') for name in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(source))
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)


def test_model_exports_remain_compatible():
    import autoVB
    from autoVB import main, models
    from autoVB.nbo.nbo import XMVBNBO
    for name in ("VBSettings", "XMIPassthrough", "autoVBInputData", "OrbitalData"):
        assert getattr(autoVB, name) is getattr(models, name)
        assert getattr(main, name) is getattr(models, name)
    assert autoVB.autoVBMain is main.autoVBMain
    assert autoVB.XMVBNBO is XMVBNBO


def test_cli_reexports_tool_functions_for_existing_callers():
    from autoVB.cli import xmi2xmi as xmi_cli, xmo2xmi as orb_cli, xmo2json as json_cli
    from autoVB.vbkit.xmi2xmi import xmi2xmi_file
    from autoVB.vbkit.xmo2xmi import xmo2xmi_file
    from autoVB.vbkit.xmo2json import xmo2json_file
    assert xmi_cli.xmi2xmi_file is xmi2xmi_file
    assert orb_cli.xmo2xmi_file is xmo2xmi_file
    assert json_cli.xmo2json_file is xmo2json_file
