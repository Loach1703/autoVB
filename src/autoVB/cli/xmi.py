import argparse
from pathlib import Path

from ..io.molecular_data import as_molecular_data, load_mol_from_fch
from ..models import MolecularData, VBSettings, autoVBInputData
from ..nbo.nbo import XMVBNBO
from ..utils.utils import generate_fch_from_chk


def autovb_xmi_impl(name: str, mol: MolecularData, input_data: autoVBInputData) -> int:
    from ..io.writers import write_xmi_file
    wxp = XMVBNBO(name, mol, input_data)

    _, _, aoi = wxp.get_aoi(auto_set=True)
    wxp.split_inactive_active_orbitals(aoi)
    xmidata = wxp.get_xmidata()
    write_xmi_file(name, xmidata, input_data.xmi_passthrough)
    return 0


def autovb_xmi(argv=None):
    parser = argparse.ArgumentParser(prog="nbo2xmi", description="Generate XMVB .xmi from .fch/.chk or basename")
    parser.add_argument("file", type=Path, help="NBO output .fch/.chk file or basename (without extension)")
    parser.add_argument("basis", help="basis set override for xmi header")
    parser.add_argument("--threshold", "-t", type=float, default=1.96, help="NBO occupation threshold, default 1.96")
    parser.add_argument("--active_electron", "-nae", type=int, default=0, help="number of active electrons, default 0")
    parser.add_argument("--active_orbital", "-nao", type=int, default=0, help="number of active orbitals, default 0")
    parser.add_argument("--active_orbital_atom", "-aoa", "-aat", nargs='*', type=int, default=[], help="list of active orbital atoms, default empty")
    args = parser.parse_args(argv)

    p: Path = args.file
    fchname = p.with_suffix(".fch")
    if p.suffix == ".chk" or (not p.suffix and not fchname.exists()):
        generate_fch_from_chk(p.with_suffix(".chk"), fchname)

    mol = as_molecular_data(load_mol_from_fch(fchname))
    atvb_input = autoVBInputData(
        title=p.stem,
        filepath=p,
        filename=p.stem,
        method="vbscf",
        basis=args.basis,
        geometry=mol.to_xyz(),
        charge=mol.charge,
        spin=mol.spin + 1,
        vbsettings=VBSettings(
            nae=args.active_electron,
            nao=args.active_orbital,
            aoa=args.active_orbital_atom,
            threshold=args.threshold,
        ),
    )
    return autovb_xmi_impl(str(p.with_suffix("")), mol, atvb_input)
