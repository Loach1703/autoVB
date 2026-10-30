import json

import pytest

from autoVB.cli.xmo2json import xmo2json_file
from autoVB.cli.xmoview import xmoview
from autoVB.io.xmo_output_parser import XmoParser
from autoVB.vbkit.xmo2svg import xmo2svg_file


def files(tmp_path, suffix=".xmi", *, charge=0):
    source = tmp_path / ("molecule" + suffix)
    source.write_text(f"""H2
$CTRL
VBSCF
NAE={2 if charge == 0 else 1} NAO=2 CHARGE={charge} NMUL={1 if charge == 0 else 2}
BASIS=sto-3g ; 2026 inline comment
ORBTYP=HAO
&GEO ; embedded geometry
H 0 0 0
H 0 0 0.74
&END ; geometry end
$END
$ORB
1*2
1
2
$END
""")
    output = tmp_path / "calculation.log"
    return source, output


def calculation(energy=-1.1, *, weight=0.6, pair="1-2", converged=True):
    status = "converged" if converged else "Failed to converge"
    return f"""
VBSCF iscf=5 int=cint jk=exact nstr=1 nao=2
===================================
Iter Energy Delta_Energy GNORM Time
===================================
0 -1.0 -1.0 0.5 1.0
-----------------------------------
1 {energy} -0.1 0.01 0.5
-----------------------------------
VBSCF {status} in 1 iterations.
VBSCF ITERATION time: 1.5s
****** WEIGHTS OF STRUCTURES ******
1 {weight} ****** {pair}

Lowdin Weights
1 {weight} ****** {pair}

Inverse Weights
1 {weight} ****** {pair}

Renormalized Weights
1 {weight} ****** {pair}
"""


@pytest.mark.parametrize("suffix", [".xmi", ".inp"])
def test_external_input_geometry_and_all_weight_tables(tmp_path, suffix):
    source, output = files(tmp_path, suffix)
    output.write_text(calculation())
    parsed = XmoParser(output, input_file=source).parse()
    assert parsed.converged is True  # No legacy normal-end marker is required.
    assert parsed.steps == 1
    assert parsed.energy == -1.1
    assert parsed.energy_source == "last_converged_iteration"
    assert parsed.basis == "sto-3g"
    assert len(parsed.geo) == 2
    assert parsed.convergence_process == [
        {"iter": 0, "energy": -1.0, "de": -1.0, "gnorm": .5, "time": 1.0},
        {"iter": 1, "energy": -1.1, "de": -.1, "gnorm": .01, "time": .5},
    ]
    for name in ("cc", "lowdin", "inverse", "renormalized"):
        row, = getattr(parsed, name + "_weights")
        assert row.weight == .6
        assert row.atom_connections == [(1, 2)]


def test_missing_input_is_reported_without_guessing_metadata(tmp_path):
    source, output = files(tmp_path)
    source.unlink()
    output.write_text(calculation())
    with pytest.raises(ValueError, match="--input-file"):
        XmoParser(output).parse()


def test_detected_2026_log_uses_unique_input_without_an_option(tmp_path):
    source, output = files(tmp_path, '.inp')
    output.write_text(calculation())
    (tmp_path / 'gaussian.inp').write_text('#p hf/sto-3g\n\nH2\n')
    parsed = XmoParser(output).parse()
    assert parsed.input_file == source
    assert parsed.energy == -1.1
    assert parsed.cc_weights[0].atom_connections == [(1, 2)]


def test_same_name_input_wins_before_other_candidates(tmp_path):
    source, output = files(tmp_path)
    output.write_text(calculation())
    named = tmp_path / 'calculation.XMI'
    named.write_text(source.read_text().replace('sto-3g', 'cc-pVDZ'))
    parsed = XmoParser(output).parse()
    assert parsed.input_file == named
    assert parsed.basis == 'cc-pVDZ'


def test_ambiguous_inputs_require_an_explicit_choice(tmp_path):
    source, output = files(tmp_path)
    output.write_text(calculation())
    other = tmp_path / 'other.inp'
    other.write_text(source.read_text())
    with pytest.raises(ValueError, match='Multiple possible input files'):
        XmoParser(output).parse()
    assert XmoParser(output, source).parse().input_file == source


def test_output_with_input_echo_does_not_search_for_external_input(tmp_path):
    source, output = files(tmp_path)
    output.write_text(source.read_text() + calculation())
    (tmp_path / 'calculation.inp').write_text('unrelated input')
    parsed = XmoParser(output).parse()
    assert parsed.input_file is None
    assert parsed.energy == -1.1


def test_last_completed_result_keeps_its_energy_and_weights_together(tmp_path):
    source, output = files(tmp_path)
    output.write_text(calculation(-1.1, weight=.2) + calculation(-1.3, weight=.8) +
                      "\nIter Energy Delta_Energy GNORM Time\n0 -99 -99 1 1\n")
    parsed = XmoParser(output, source).parse()
    assert parsed.energy == -1.3
    assert parsed.cc_weights[0].weight == .8
    assert len(parsed.convergence_process) == 2


def test_unconverged_iterations_do_not_become_converged_energy(tmp_path):
    source, output = files(tmp_path)
    output.write_text(calculation(-1.1) + calculation(-1.3, converged=False))
    parsed = XmoParser(output, source).parse()
    assert parsed.converged is False
    assert parsed.energy is None
    assert parsed.energy_source is None


def test_json_keeps_external_input_charge_and_energy_provenance(tmp_path):
    source, output = files(tmp_path, charge=1)
    output.write_text(calculation(pair="1"))
    result = xmo2json_file(output, input_file=source)
    data = json.loads(result.read_text())
    assert data['molecule']['charge'] == 1
    assert data['molecule']['multiplicity'] == 2
    assert data['calculation']['energy'] == -1.1
    assert data['calculation']['energy_source'] == 'last_converged_iteration'
    assert data['source']['input_file'] == str(source)


def test_svg_renders_log_using_matching_input(tmp_path):
    source, output = files(tmp_path)
    output.write_text(calculation())
    result = xmo2svg_file(output, input_file=source, max_structures=1)
    assert result.parsed_data.energy == -1.1
    assert all(path.is_file() for path in result.written_files)


@pytest.mark.parametrize("format", ["svg", "png", "html"])
def test_view_command_forwards_external_input_to_each_backend(tmp_path, monkeypatch, format):
    source, output = files(tmp_path)
    output.write_text(calculation())
    calls = []
    def render(*args, **kwargs):
        calls.append(kwargs)
        if format != 'svg':
            from types import SimpleNamespace
            return SimpleNamespace(output_file=tmp_path / ('view.' + format), structure_count=1,
                                   displayed_atom_count=2, weight_table='both')
    from autoVB.cli import xmo2png as png, xmo2svg as svg
    monkeypatch.setattr(png, 'xmo2png_file', render)
    monkeypatch.setattr(svg, 'xmo2svg_file', render)
    xmoview([str(output), '--input-file', str(source), '-f', format])
    assert calls[0]['input_file'] == source
