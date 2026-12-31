"""验证 2026 的驱动分块、往返转换和读写衔接。"""

import pytest

from autoVB.io.readers import autoVBInputParser
from autoVB.io.writers import write_xmi_file, write_xmi_with_orbital_guess
from autoVB.io.xmi_converter import convert_xmi_text
from autoVB.io.xmo_output_parser import XmoParser
from autoVB.io.xmi_sections import tokens
from autoVB.main import XMIPassthrough
from xmitype_test import xmi_data


MODERN = """# 文件开头注释
H2 anion
$CTRL ; 全局设置
BASIS = sto-3g CHARGE = -1 NMUL = 2
ECP=example
&GEO
H 0 0 0
H 0 0 0.74
&END
$END
$VB # 驱动块
NAO=2 NAE=1 STR=FULL ORBTYP=OEO
BOVB INT = EXACT GUESS=READ ISCF = 8 ; iscf=999
MAX_ITER=300
&GUS
2 2
0.7 1 0.3 2
0.3 1 0.7 2
&END
$END ; 块尾注释
"""


def test_reader_and_output_parser_use_vbscf_block(tmp_path):
    path = tmp_path / "modern.inp"
    path.write_text(MODERN)
    data = autoVBInputParser(path).input_data
    assert (data.method, data.charge, data.spin) == ("bovb", -1, 2)
    assert data.vbsettings.xmitype == "2026"
    assert data.vbsettings.iscf == 8
    assert data.vbsettings.guess == "nbo"
    assert "H 0 0 0.74" in data.geometry
    assert "GUESS=READ" in data.xmi_passthrough.vb_extra_lines
    parsed = XmoParser(path).parse()
    assert parsed.method == "bovb"
    assert parsed.ctrl_options["iscf"] == "8"
    assert parsed.ctrl_options["charge"] == "-1"
    assert len(parsed.geo) == 2


def test_writer_routes_driver_passthrough_without_duplicates(tmp_path):
    output = tmp_path / "writer.xmi"
    extra = XMIPassthrough(
        ctrl_extra_lines=["ECP=lanl2dz ISCF = 8 INT = RIJK ITMAX=45 custom=keep"],
        vb_extra_lines=["GUESS=READ WSTATE(1)=0.5,0.5 MAX_ITER=123"],
    )
    write_xmi_file(output, xmi_data(xmitype="2026"), extra)
    text = output.read_text()
    ctrl = text.split("$ctrl\n")[1].split("$end")[0]
    driver = text.split("$vb\n")[1].split("$end")[0]
    assert "ECP=lanl2dz" in ctrl and "custom=keep" in driver
    items = tokens(driver)
    assert {"ISCF=8", "INT=RIJK", "MAX_ITER=123", "WSTATE(1)=0.5,0.5"} <= set(items)
    assert sum(t.lower().startswith("iscf=") for t in items) == 1
    assert "ITMAX=45" not in items and "itmax=2000" not in items
    assert not any(t.lower().startswith(("iscf=", "int=", "itmax=")) for t in tokens(ctrl))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_method_and_iscf_replacement_on_same_line_preserves_comments(tmp_path, newline):
    output = tmp_path / "bovb.xmi"
    original = MODERN.replace("\n", newline)
    write_xmi_with_orbital_guess(original, "2 2\n0.8 1\n0.8 2\n", output, method="vbscf", iscf=9)
    result = output.read_bytes().decode()
    assert f"vbscf INT = EXACT GUESS=READ iscf=9 ; iscf=999{newline}" in result
    assert "ECP=example" in result
    assert "$END ; 块尾注释" in result
    if newline == "\r\n":
        assert "\n" not in result.replace("\r\n", "")


def test_modern_defaults_and_roundtrip_driver_parameters(tmp_path):
    source = MODERN.replace("BOVB INT = EXACT GUESS=READ ISCF = 8", "INT = EXACT")
    path = tmp_path / "defaults.xmi"
    path.write_text(source)
    assert autoVBInputParser(path).input_data.method == "vbscf"
    assert XmoParser(path).parse().method == "vbscf"
    legacy, target = convert_xmi_text(source, iscf=6)
    assert target == "4" and "$VB" not in legacy
    # 缺省方法应在反向转换时补齐，确保旧版输入也能执行。
    assert "vbscf" in legacy.lower()
    converted, target = convert_xmi_text(legacy, iscf=8)
    assert target == "2026"
    assert "iscf=8" in converted.split("$vb", 1)[1]
    assert "MAX_ITER=300" in converted


def test_conversion_detects_mo_guess_form():
    from xmi2xmi_test import LEGACY
    source = LEGACY[:LEGACY.index("$gus")] + "$gus\n1 1\n2 2\n$end\n"
    result, _ = convert_xmi_text(source)
    assert "guess=mo" in result


@pytest.mark.parametrize("method", ["HC-DFVB=B3LYP", "MS-DFVB=BLYP", "LAM-DFVB=PBE"])
def test_valued_method_is_read_from_driver(tmp_path, method):
    path = tmp_path / "functional.inp"
    path.write_text(MODERN.replace("BOVB INT", method + " INT"))
    assert autoVBInputParser(path).input_data.method.lower() == method.lower()
    assert XmoParser(path).parse().method.lower() == method.lower()


def test_reader_writer_roundtrip_retains_driver_options(tmp_path):
    source = tmp_path / "source.xmi"
    source.write_text(MODERN)
    data = autoVBInputParser(source).input_data
    target = tmp_path / "target.xmi"
    model = xmi_data(xmitype="2026")
    model.method = data.method
    model.ncharge = data.charge
    model.nmul = data.spin
    model.iscf = data.vbsettings.iscf
    write_xmi_file(target, model, data.xmi_passthrough)
    driver = target.read_text().split("$vb\n")[1].split("$end")[0]
    assert "bovb" in driver and "GUESS=READ" in driver and "MAX_ITER=300" in driver
    assert driver.lower().count("iscf=") == 1


def test_writer_uses_only_new_global_keywords_and_nested_vb_blocks(tmp_path):
    path = tmp_path / "strict.xmi"
    extra = XMIPassthrough(str_section_text="1:1 2:2")
    write_xmi_file(path, xmi_data(xmitype="2026"), extra)
    text = path.read_text()
    ctrl = text.split("$ctrl\n", 1)[1].split("$end", 1)[0]
    vb = text.split("$vb\n", 1)[1].split("$end", 1)[0]
    allowed = {"basis", "ecp", "charge", "nmul", "molden"}
    assert {token.split("=", 1)[0].lower() for token in tokens(ctrl)} <= allowed
    assert {"nae=2", "nao=2", "orbtyp=hao", "nstr=1"} <= set(tokens(vb))
    assert "&orb\n" in vb and "&str\n1:1 2:2\n&end" in vb and "&gus\n" in vb
    for obsolete in ["$vbscf", "$orb", "$str", "$gus", "iprint=", "output=aim"]:
        assert obsolete not in text


def test_custom_basis_ecp_raw_blocks_and_aliases_are_preserved(tmp_path):
    blocks = ["&BAS\nH 0\nS 1 1.0\n1.0 1.0\n****\n&END",
              "&ECP\nH 0\nH-ECP 0 0\n&END"]
    source = MODERN.replace("BASIS = sto-3g", "BASIS = DEF").replace("ECP=example", "ECP=DEF\n" + "\n".join(blocks))
    source = source.replace("ORBTYP=OEO", "ORBTYPE=OEO FRGTYPE=ATOM WFTYPE=STR")
    path = tmp_path / "custom.inp"
    path.write_text(source)
    data = autoVBInputParser(path).input_data
    assert data.xmi_passthrough.ctrl_raw_blocks == blocks
    parsed = XmoParser(path).parse()
    assert parsed.ctrl_options["orbtyp"].lower() == "oeo"
    assert parsed.ctrl_options["wfntyp"].lower() == "str"
    target = tmp_path / "rewritten.xmi"
    write_xmi_file(target, xmi_data(xmitype="2026"), data.xmi_passthrough)
    for block in blocks:
        assert block in target.read_text()
    legacy, _ = convert_xmi_text(source)
    modern, _ = convert_xmi_text(legacy)
    for block in blocks:
        assert block in modern
    assert "&GUS" in modern or "&gus" in modern


def test_orbital_guess_replacement_with_plain_crlf_vb_header(tmp_path):
    source = MODERN.replace("$VB # 驱动块", "$VB").replace("\n", "\r\n")
    path = tmp_path / "replace.xmi"
    write_xmi_with_orbital_guess(source, "2 2\n0.9 1\n0.9 2\n", path, method="vbscf", iscf=5)
    text = path.read_bytes().decode()
    assert "0.9 1\r\n0.9 2\r\n&END" in text
    assert "\n" not in text.replace("\r\n", "")


def test_implicit_method_and_iscf_are_inserted_before_subsections(tmp_path):
    source = MODERN.replace("BOVB INT = EXACT GUESS=READ ISCF = 8 ; iscf=999", "INT=EXACT")
    path = tmp_path / "implicit.xmi"
    write_xmi_with_orbital_guess(source, "2 2\n0.9 1\n0.9 2\n", path, method="vbscf", iscf=8)
    text = path.read_text()
    assert text.index("iscf=8") < text.index("&GUS")
    assert text.index("vbscf") < text.index("&GUS")
