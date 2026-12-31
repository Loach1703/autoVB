"""源码、包级接口和命令行共用项目版本。"""

from pathlib import Path
import tomllib

import autoVB
from autoVB.cli import autovb


def test_version_matches_project_metadata():
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    assert autoVB.__version__ == autoVB.VERSION == autovb.VERSION == expected
