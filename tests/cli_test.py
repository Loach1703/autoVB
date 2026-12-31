import pytest
import sys
import subprocess
import shutil
import os
import logging
from pathlib import Path
from autoVB.cli import autovb, nbo, xmi, xmo2json

def test_autovb_nbo_help_exits_0():
    with pytest.raises(SystemExit) as exc:
        nbo.autovb_nbo(["--help"])
    assert exc.value.code == 0

def test_autovb_xmi_help_exits_0():
    with pytest.raises(SystemExit) as exc:
        xmi.autovb_xmi(["--help"])
    assert exc.value.code == 0

def test_xmo2json_help_exits_0():
    with pytest.raises(SystemExit) as exc:
        xmo2json.xmo2json(["--help"])
    assert exc.value.code == 0

def test_autovb_main_logs_usage_for_missing_input(caplog):
    caplog.set_level(logging.INFO)

    assert autovb.autovb_main([]) == 2

    assert "Welcome to autoVB!" in caplog.text
    assert "Usage: autovb <input-file>" in caplog.text

@pytest.mark.parametrize("mem,expected", [("8G", "8GB"), ("512M", "512MB"), ("4000", "4000MB")])
def test_autovb_main_parses_mem_nproc(tmp_path, monkeypatch, caplog, mem, expected):
    input_file = tmp_path / "job.autovb"
    input_file.write_text("", encoding="utf-8")
    captured = {}

    class FakeInputParser:
        def __init__(self, path):
            captured["path"] = path
            self.input_data = type("InputData", (), {"mem": "2GB", "nproc": "2", "debug": False})()

    class FakeMain:
        def __init__(self, input_data):
            captured["input_data"] = input_data

        def main(self):
            captured["ran"] = True

    monkeypatch.setattr(autovb, "autoVBInputParser", FakeInputParser)
    monkeypatch.setattr(autovb, "autoVBMain", FakeMain)
    caplog.set_level(logging.INFO)

    assert autovb.autovb_main([str(input_file), "--mem", mem, "--nproc", "4"]) == 0

    assert captured["path"] == input_file
    assert captured["input_data"].mem == expected
    assert captured["input_data"].nproc == "4"
    assert captured["ran"] is True
    assert f"Using memory: {expected}, nproc: 4" in caplog.text

@pytest.mark.parametrize("mem,expected", [
    ("8G", "8GB"), ("8g", "8GB"), ("512M", "512MB"), ("512m", "512MB"),
    ("1M", "1MB"), ("1025M", "1025MB"), ("4000", "4000MB"),
    ("4000MB", "4000MB"), ("4GB", "4GB"),
])
def test_normalize_memory(mem, expected):
    assert autovb.normalize_memory(mem) == expected

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "C4H6"

# 只在 examples/C4H6 下运行的特定测试用例：
# (name, module_name, function_name, argv_list, required_files, expected_returncode)
CASES = [
    ("nbo_C4H6", "nbo", "autovb_nbo", ["C4H6.xyz", "cc-pvdz"], ["C4H6.autovb"], 0),
    ("xmi_C4H6_t", "xmi", "autovb_xmi", ["C4H6", "cc-pvdz", "-t", "1.95"], ["C4H6.fch"], 0),
    ("xmi_C4H6_nae_nao", "xmi", "autovb_xmi", ["C4H6", "cc-pvdz", "-nae", "4", "-nao", "4"], ["C4H6.fch"], 0),
    ("xmi_C4H6_aoa", "xmi", "autovb_xmi", ["C4H6", "cc-pvdz", "-aoa", "1", "4", "6", "8"], ["C4H6.fch"], 0),
    ("xmi_C4H6_aoa_nae_nao", "xmi", "autovb_xmi", ["C4H6", "cc-pvdz", "-aoa", "1", "4", "6", "8", "-nae", "4", "-nao", "4"], ["C4H6.fch"], 0),
]

@pytest.mark.parametrize("case_name, module_name, func, argv, required_files, expected", CASES)
def test_examples_cli(case_name, module_name, func, argv, required_files, expected, tmp_path):
    if not EXAMPLES.exists():
        pytest.skip(f"examples/C4H6 目录不存在: {EXAMPLES}")

    # 若示例所需文件不存在则跳过该项
    for f in required_files:
        if not (EXAMPLES / f).exists():
            pytest.skip(f"示例文件缺失，跳过: {(EXAMPLES / f)}")

        shutil.copyfile(EXAMPLES / f, tmp_path / f)

    pytest.importorskip("pyscf")
    if module_name == "nbo":
        # 从已有示例的电荷和多重度行之后提取坐标。
        coords = (tmp_path / "C4H6.autovb").read_text().split("\n0 1\n", 1)[1].strip()
        (tmp_path / "C4H6.xyz").write_text(f"{len(coords.splitlines())}\nC4H6\n{coords}\n")
    if module_name == "xmi":
        pytest.importorskip("mokit")
        # 仅保留与示例 .37 对应的轨道头行，避免误读同名的 autoVB 运行日志。
        shutil.copyfile(EXAMPLES / "C4H6.37", tmp_path / "C4H6.37")
        shutil.copyfile(ROOT / "tests/data/nbo_C4H6.txt", tmp_path / "C4H6.out")

    # 每个测试独立运行，避免覆盖示例输入和输出。
    pycmd = (
        "import sys; "
        f"from autoVB.cli import {module_name} as command_module; "
        f"sys.exit(command_module.{func}({argv!r}))"
    )
    proc = subprocess.run([sys.executable, "-c", pycmd],
                          cwd=tmp_path,
                          env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                          capture_output=True,
                          text=True,
                          timeout=120)
    if proc.stdout:
        print("=== SUBPROCESS STDOUT ===")
        print(proc.stdout)
    if proc.stderr:
        print("=== SUBPROCESS STDERR ===")
        print(proc.stderr)

    assert proc.returncode == expected, (
        f"{case_name} failed: rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    if module_name == "nbo":
        assert "pop=nboread" in (tmp_path / "C4H6.gjf").read_text().lower()
    if module_name == "xmi":
        assert "$gus" in (tmp_path / "C4H6.xmi").read_text().lower()
