import pytest

from autoVB.cli.xmi2xmi import xmi2xmi, xmi2xmi_file
from autoVB.io.xmi_converter import convert_xmi_text
from autoVB.io.xmo_output_parser import XmoParser


LEGACY = """molecule
$CTRL # controls
vbscf
nae=1 nao=2
ncharge=-1 nmul=2 iscf=9
int=libcint custom=keep ; ncharge=999 int=exact
$END
$orb
1*2
1
2
$end
$geo ; coordinates
H 0 0 0
H 0 0 0.74
$end # geometry end
$gus
2 2
  0.123456789012345 1
  1.0 2
$end
$custom
untouched text
$end
"""


def body(text, name):
    from autoVB.io.xmi_sections import section_spans
    lines = text.splitlines(keepends=True)
    top = section_spans(lines)
    for key, start, end in top:
        if key == name:
            return "".join(lines[start + 1:end])
        if key == "vb":
            nested = lines[start + 1:end]
            for sub, first, last in section_spans(nested, "&"):
                if sub == name:
                    return "".join(nested[first + 1:last])
    raise AssertionError(f"Missing {name}")


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_convert_both_directions_preserves_data_and_metadata(tmp_path, newline):
    original = LEGACY.replace("\n", newline)
    modern, target = convert_xmi_text(original)
    assert target == "2026"
    assert "charge=-1 nmul=2" in modern
    assert "iscf=9" in modern.split("$vb", 1)[1]
    assert "int=exact" in modern.split("$vb", 1)[1]
    assert "custom=keep ; ncharge=999 int=exact" in modern
    assert "&geo ; coordinates" in modern
    ctrl = modern.lower().split("$end", 1)[0]
    assert "&geo" in ctrl and "&end" in ctrl
    assert "$geo" not in modern.lower()
    assert body(modern, "gus") == body(original, "gus")
    assert body(modern, "orb") == body(original, "orb")
    if newline == "\r\n":
        assert "\n" not in modern.replace("\r\n", "")
    legacy, target = convert_xmi_text(modern)
    assert target == "4"
    assert "&geo" not in legacy
    assert "ncharge=-1 nmul=2" in legacy
    assert "iscf=9" in legacy
    assert "$vb" not in legacy
    assert "int=libcint" in legacy and "custom=keep" in legacy
    assert body(legacy, "gus") == body(original, "gus")
    for name, text in [("original", original), ("modern", modern), ("legacy", legacy)]:
        path = tmp_path / f"{name}.xmo"
        path.write_bytes(text.encode())
        parsed = XmoParser(path).parse()
        assert len(parsed.geo) == 2
        assert parsed.ctrl_options.get("charge", parsed.ctrl_options.get("ncharge")) == "-1"


@pytest.mark.parametrize("integral", ["ri", "lr", "cosx", "other"])
def test_unknown_integral_and_comment_markers_are_preserved(integral):
    text = LEGACY.replace("int=libcint", f"int={integral}")
    text = text.replace("vbscf\n", "vbscf\n# &geo\n; $geo\n")
    modern, _ = convert_xmi_text(text)
    assert f"int={integral}" in modern
    assert "# &geo\n; $geo\n" in modern


def test_uppercase_embedded_markers_and_external_geometry_before_ctrl():
    modern, _ = convert_xmi_text(LEGACY)
    modern = modern.replace("&geo", "&GEO").replace("&end", "&END")
    assert convert_xmi_text(modern)[1] == "4"
    start, end = LEGACY.index("$geo"), LEGACY.index("$gus")
    reordered = LEGACY[start:end] + LEGACY[:start] + LEGACY[end:]
    result, _ = convert_xmi_text(reordered)
    assert "&geo" in result.lower()
    assert result.count("H 0 0 0.74") == 1


@pytest.mark.parametrize("text", [
    LEGACY[:LEGACY.index("$geo")] + LEGACY[LEGACY.index("$gus"):],
    LEGACY + "$geo\nH 0 0 0\n$end\n",
    LEGACY.replace("vbscf\n", "vbscf\n&geo\nH 0 0 0\n&end\n"),
    LEGACY.replace("vbscf\n", "vbscf\n&geo\n"),
    LEGACY.replace("$CTRL", "$other"),
    LEGACY + "$ctrl\n$end\n",
    LEGACY + "$geo\nH 0 0 0\n",
])
def test_invalid_or_ambiguous_geometry_raises(text):
    with pytest.raises(ValueError):
        convert_xmi_text(text)


def test_cli_default_names_and_explicit_output(tmp_path):
    source = tmp_path / "molecule.inp"
    source.write_text(LEGACY)
    assert xmi2xmi([str(source)]) == 0
    modern = tmp_path / "molecule_2026.xmi"
    assert modern.exists()
    result = xmi2xmi_file(modern)
    assert result.name == "molecule_2026_4.xmi"
    explicit = tmp_path / "converted.inp"
    assert xmi2xmi([str(modern), "-o", str(explicit)]) == 0
    assert "$geo" in explicit.read_text()
    assert source.read_text() == LEGACY
    with pytest.raises(ValueError, match="differ"):
        xmi2xmi_file(source, source)


def test_invalid_file_does_not_overwrite_destination(tmp_path):
    source, output = tmp_path / "invalid.xmi", tmp_path / "keep.xmi"
    source.write_text("no geometry")
    output.write_text("keep")
    with pytest.raises(SystemExit) as exc:
        xmi2xmi([str(source), "-o", str(output)])
    assert exc.value.code == 2
    assert output.read_text() == "keep"


@pytest.mark.parametrize("iscf", [2, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("source_format", ["4", "2026"])
def test_set_iscf_in_both_directions(tmp_path, iscf, source_format):
    text = LEGACY.replace("iscf=9", "ISCF = 9").replace("custom=keep", "custom=keep # iscf=123")
    if source_format == "2026":
        text, _ = convert_xmi_text(text)
    source = tmp_path / "input.xmi"
    source.write_text(text)
    assert xmi2xmi([str(source), "--iscf", str(iscf)]) == 0
    target = "2026" if source_format == "4" else "4"
    result = (tmp_path / f"input_{target}.xmi").read_text()
    assert "nmul=2" in result
    assert f"iscf={iscf}" in result
    if target == "2026":
        assert f"iscf={iscf}" in result.split("$vb", 1)[1]
    assert "# iscf=123" in result
    assert body(result, "gus") == body(text, "gus")


def test_insert_missing_iscf_preserves_crlf():
    text = LEGACY.replace(" iscf=9", "").replace("\n", "\r\n")
    modern, _ = convert_xmi_text(text, iscf=8)
    assert "iscf=8\r\n" in modern.split("$vb", 1)[1]
    assert "\n" not in modern.replace("\r\n", "")
    legacy, _ = convert_xmi_text(modern, iscf=7)
    assert "iscf=7\r\n" in legacy
    assert "iscf=8" not in legacy


@pytest.mark.parametrize("iscf", [0, 3, 10, 8.5, True, "8"])
def test_invalid_iscf_is_rejected(iscf):
    with pytest.raises(ValueError, match="iscf"):
        convert_xmi_text(LEGACY, iscf=iscf)
